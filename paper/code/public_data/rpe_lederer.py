"""RPE1 cells, 10x Genomics (Lederer et al. 2024), spliced/unspliced counts (Cell Ranger + velocyto).

Default source: the AnnData objects deposited on Zenodo by the authors (record 12517650, also used in
tutorials/0_generate_rp1_dataset.ipynb). Their counts are identical to those analysed in the paper, but
the deposited objects were pre-filtered by the authors: 1,342 of the 15,237 cells analysed in the paper
(654 in Rep1, 688 in Rep2) are absent. Set ``FULL_URLS`` to unfiltered objects to recover every cell.
(The looms on GEO GSE250148 come from a shallower sequencing run and are not used.)"""
import gzip
import os
import shutil

import anndata

from ._common import RAW_DIR, fetch

ZENODO = "https://zenodo.org/records/12517650/files/{name}?download=1"
FULL_URLS = {"RPE_37C_Rep1": None, "RPE_37C_Rep2": None}  # optional: unfiltered objects (paper deposit)


def build_replicate(rep, raw_dir=os.path.join(RAW_DIR, "lederer")):
    if FULL_URLS[rep]:
        path = fetch(FULL_URLS[rep], os.path.join(raw_dir, os.path.basename(FULL_URLS[rep]).split("?")[0]))
    else:
        name = rep.replace("RPE_37C_", "RPE_37C_ctrl_") + ".h5ad.gz"
        gz = fetch(ZENODO.format(name=name), os.path.join(raw_dir, name))
        path = gz[:-3]
        if not os.path.exists(path):
            with gzip.open(gz, "rb") as fi, open(path, "wb") as fo:
                shutil.copyfileobj(fi, fo, length=1 << 20)
    a = anndata.read_h5ad(path)
    a.obs_names = a.obs_names.str.replace(r"-\d+$", "", regex=True)  # drop the concatenation suffix
    a.obs = a.obs[[]]
    a.obs["batch"] = rep
    return a


def build(raw_dir=os.path.join(RAW_DIR, "lederer")):
    adata = anndata.concat([build_replicate(r, raw_dir) for r in ("RPE_37C_Rep1", "RPE_37C_Rep2")])
    adata.obs_names_make_unique()
    return adata
