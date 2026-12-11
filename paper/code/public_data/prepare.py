"""Rebuild the datasets analysed in the paper from their public sources and attach the paper's per-cell
metadata (inferred phases, latent coordinates, annotations).

Usage (from paper/code):
    python -m public_data.prepare vasa aorta          # selected datasets
    python -m public_data.prepare all
    python -m public_data.prepare aorta --notebook-inputs   # also write the files the notebooks read

Outputs, in $COPHASER_DATA_DIR (default: <repo>/data/public_h5ad):
    <dataset>_counts.h5ad   counts as distributed by the original authors (cached)
    <dataset>.h5ad          cells analysed in the paper, with the paper metadata in .obs

The metadata tables are those deposited on Zenodo with the paper (metadata.zip at ZENODO_FILES_URL); set
$COPHASER_METADATA_DIR to use a local copy instead.
"""
import argparse
import os
import zipfile

import anndata

from . import aml, aorta, battich, breast_cancer, endometrium, rpe_lederer, somite_qiu, vasa
from ._common import OUT_DIR, ROOT, add_metadata, fetch, write

ZENODO_FILES_URL = "https://zenodo.org/records/25081278/files"  # doi:10.5281/zenodo.25081278
METADATA_DIR = os.environ.get("COPHASER_METADATA_DIR", os.path.join(ROOT, "data", "zenodo_metadata"))


def _breast():
    parts = []
    for subtype, label in (("TNBC", "TN"), ("HER2", "HER2"), ("ERTotal", "ER")):
        a = breast_cancer.build(subtype)
        a.obs["subtype"] = label
        parts.append(a)
    return anndata.concat(parts, join="outer", fill_value=0)


# dataset -> (builder, metadata tables)
DATASETS = {
    "battich": (lambda: battich.build(genes_csv=metadata_path("RPE1_Battich_genes")), ["RPE1_Battich"]),
    "rpe_lederer": (rpe_lederer.build, ["RPE1_Lederer"]),
    "vasa": (vasa.build, ["vasa_mouse_embryo"]),
    "breast_cancer": (_breast, ["breast_cancer"]),
    "pediatric_aml": (aml.build, ["pediatric_AML"]),
    "endometrium": (endometrium.build, ["endometrium_menstrual_cycle_stromal", "endometrium_cell_cycle"]),
    "aorta": (aorta.build, ["mouse_aorta_circadian"]),
    "somite_psm": (somite_qiu.build, ["mouse_PSM_somite_clock"]),
}

# files read by the figure notebooks (relative to <repo>/data), rebuilt from the counts
NOTEBOOK_INPUTS = {
    "battich": {"battich/Battich_RPE1_labeled.loom":  # an .h5ad file, despite the extension
                lambda: battich.build(genes_csv=metadata_path("RPE1_Battich_genes"))},
    "rpe_lederer": {"cellcycle_maxine/RPE_37C_Rep1_full.h5ad": lambda: rpe_lederer.build_replicate("RPE_37C_Rep1"),
                    "cellcycle_maxine/RPE_37C_Rep2_full.h5ad": lambda: rpe_lederer.build_replicate("RPE_37C_Rep2")},
    "vasa": {"cellcycle_maxine/different_cell_types/phase_VASA.h5ad":
             lambda: vasa.build(genes_csv=metadata_path("vasa_mouse_embryo_genes"))},
    "breast_cancer": {f"breast_cancer_2021/processed_data/{s}.h5ad": (lambda s=s: breast_cancer.build(s))
                      for s in ("TNBC", "HER2", "ERTotal")},
    "pediatric_aml": {"pediatric_cancer/GSE235063/all_patients_processed.h5ad": aml.build},
    "endometrium": {"menstrual_cycle/endometriumAtlasV2_nuclei.h5ad": lambda: endometrium.build(recover_counts=False)},
    "aorta": {"aorta_circadian/adata_concatenated.h5ad": aorta.build},
    "somite_psm": {"somite/mesodermal_progenitors_Tbx6p.h5ad": somite_qiu.build},
}


def metadata_path(table):
    local = os.path.join(METADATA_DIR, f"{table}.csv.gz")
    if os.path.exists(local) or ZENODO_FILES_URL is None:
        return local
    archive = fetch(f"{ZENODO_FILES_URL}/metadata.zip", os.path.join(os.path.dirname(METADATA_DIR), "metadata.zip"))
    with zipfile.ZipFile(archive) as z:
        z.extractall(METADATA_DIR)
    return local


def counts(name, out_dir=OUT_DIR):
    path = os.path.join(out_dir, f"{name}_counts.h5ad")
    if os.path.exists(path):
        return anndata.read_h5ad(path)
    adata = DATASETS[name][0]()
    write(adata, f"{name}_counts.h5ad", out_dir)
    return adata


def prepare(name, out_dir=OUT_DIR):
    """Counts of the cells analysed in the paper, with the paper metadata; one file per metadata table."""
    adata = counts(name, out_dir)
    paths = []
    for table in DATASETS[name][1]:
        paths.append(write(add_metadata(adata, metadata_path(table)), f"{table}.h5ad", out_dir))
    return paths


def notebook_inputs(name, data_dir=os.path.join(ROOT, "data")):
    """Write the input files of the figure notebooks at the paths they read, unless already present."""
    for rel, fn in NOTEBOOK_INPUTS.get(name, {}).items():
        path = os.path.join(data_dir, rel)
        if os.path.exists(path):
            print("exists, skipped:", path)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fn().write_h5ad(path)
        print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help=f"'all' or any of: {', '.join(DATASETS)}")
    ap.add_argument("--notebook-inputs", action="store_true", help="also write the files the figure notebooks read")
    args = ap.parse_args()
    names = list(DATASETS) if args.datasets == ["all"] else args.datasets
    for n in names:
        prepare(n)
        if args.notebook_inputs:
            notebook_inputs(n)


if __name__ == "__main__":
    main()
