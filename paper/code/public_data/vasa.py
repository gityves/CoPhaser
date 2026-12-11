"""Mouse embryo VASA-seq (Salmen et al. 2022, GSE176588): spliced/unspliced UFI counts per library."""
import glob
import os
import re
import tarfile

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._common import RAW_DIR, geo_series_file

GSE = "GSE176588"


def _read_tsv(path):
    df = pd.read_csv(path, sep="\t", index_col=0)
    idx = df.index.astype(str)
    # keep single protein-coding genes (drop multi-gene ambiguous aggregates and the empty row)
    df = df[idx.str.match(r"^ENSMUSG\d+_.+_ProteinCoding$") & ~idx.str.contains("-ENSMUSG")]
    return df.index.astype(str), df.columns.astype(str), sp.csr_matrix(df.values.T, dtype=np.float32)


def _align(M, cells, genes, all_cells, all_genes):
    """Place a cells x genes matrix into the (all_cells x all_genes) frame, zero-filled."""
    M = M.tocoo()
    r = all_cells.get_indexer(cells)[M.row]
    c = all_genes.get_indexer(genes)[M.col]
    return sp.csr_matrix((M.data, (r, c)), shape=(len(all_cells), len(all_genes)))


def build(raw_dir=os.path.join(RAW_DIR, "vasa"), genes_csv=None):
    """All protein-coding genes; with ``genes_csv`` (published with the paper metadata), restricted to the
    16,494 genes of the object analysed in the paper, in its order."""
    tar = geo_series_file(GSE, f"{GSE}_RAW.tar", raw_dir)
    xdir = os.path.join(raw_dir, "x")
    if not os.path.isdir(xdir):
        with tarfile.open(tar) as t:
            t.extractall(xdir)
    libs = sorted({re.sub(r"^GSM\d+_(.*)_uniaggGenes_.*", r"\1", os.path.basename(f))
                   for f in glob.glob(os.path.join(xdir, "*_uniaggGenes_*.UFICounts.tsv.gz"))})
    parts = []
    for lib in libs:
        layers = {}
        for kind in ("spliced", "unspliced"):
            f = glob.glob(os.path.join(xdir, f"*_{lib}_uniaggGenes_{kind}.UFICounts.tsv.gz"))
            if not f:
                print(f"warning: no {kind} file on GEO for library {lib}")
                continue
            layers[kind] = _read_tsv(f[0])
        if len(layers) < 2:
            continue
        cells = layers["spliced"][1].union(layers["unspliced"][1])
        genes = layers["spliced"][0].union(layers["unspliced"][0])
        mats = {k: _align(M, c, g, cells, genes) for k, (g, c, M) in layers.items()}
        a = anndata.AnnData(X=mats["spliced"].copy(), layers=mats,
                            obs=pd.DataFrame({"Dataset": lib, "Stage": lib.split("-")[0]}, index=[f"{c}_{lib}" for c in cells]),
                            var=pd.DataFrame(index=genes))
        parts.append(a)
    adata = anndata.concat(parts, join="outer", fill_value=0)
    gid = adata.var_names.str.split("_", n=2)
    adata.var["gene_id"] = gid.str[0]
    adata.var["Type"] = gid.str[2]
    adata.var_names = gid.str[1]
    adata.var_names_make_unique()
    adata.obs["Cell_ID"] = adata.obs_names
    if genes_csv is not None:
        genes = pd.read_csv(genes_csv)  # columns: gene (symbol), gene_id
        adata = adata[:, pd.Index(adata.var["gene_id"]).get_indexer(genes["gene_id"])].copy()
        adata.var_names = genes["gene"].values  # 14 symbols are shared by two genes, as in the paper object
    return adata
