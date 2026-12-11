"""Mouse embryo snRNA-seq time series (Qiu et al. 2024, JAX atlas): Tbx6+ mesodermal progenitors of the
somitogenesis embryos 1-31 (sequencing runs 4, 15 and 17), on the gene set of the authors' AnnData
objects (df_gene.csv). Counts are read from the per-run Matrix Market files, streamed in chunks so only
the selected nuclei are kept in memory."""
import gzip
import os

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._common import RAW_DIR, fetch

BASE = "https://shendure-web.gs.washington.edu/content/members/cxqiu/public/backup/jax/download"
RUNS = ["4", "15", "17_sub1", "17_sub2"]
CELLTYPE = "Mesodermal progenitors (Tbx6+)"
EMBRYOS = [f"embryo_{i}" for i in range(1, 32)]


def _read_mtx_subset(path, keep_cols, keep_rows, chunksize=50_000_000):
    """Read a genes x cells Matrix Market file, keeping only some cells (columns) and genes (rows).
    keep_cols / keep_rows: arrays mapping 0-based file index -> output index (-1 = drop)."""
    with gzip.open(path, "rt") as f:
        header = 0
        for line in f:
            header += 1
            if not line.startswith("%"):
                break
    rows, cols, vals = [], [], []
    for chunk in pd.read_csv(path, sep=" ", skiprows=header, header=None, names=["r", "c", "v"],
                             dtype={"r": np.int32, "c": np.int32, "v": np.float32}, chunksize=chunksize):
        c = keep_cols[chunk["c"].values - 1]
        r = keep_rows[chunk["r"].values - 1]
        m = (c >= 0) & (r >= 0)
        rows.append(r[m]); cols.append(c[m]); vals.append(chunk["v"].values[m])
    return np.concatenate(cols), np.concatenate(rows), np.concatenate(vals)


def build(raw_dir=os.path.join(RAW_DIR, "qiu")):
    get = lambda rel: fetch(f"{BASE}/{rel}", os.path.join(raw_dir, os.path.basename(rel)))
    cells = pd.read_csv(get("adata/df_cell.csv"), index_col=0,
                        usecols=["Unnamed: 0", "cell_id", "day", "embryo_id", "experimental_batch", "celltype_update"])
    cells = cells[(cells["celltype_update"] == CELLTYPE) & cells["embryo_id"].isin(EMBRYOS)]
    genes = pd.read_csv(get("adata/df_gene.csv"), index_col=0)
    all_genes = pd.read_csv(get("mtx/gene_annotation.csv.gz"))["gene_ID"]
    keep_rows = pd.Index(genes.index).get_indexer(all_genes).astype(np.int64)
    parts = []
    for run in RUNS:
        ann = pd.read_csv(get(f"mtx/cell_annotation.run_{run}.csv.gz"))
        sel = cells[cells["cell_id"].isin(ann["cell_id"])]
        if not len(sel):
            continue
        keep_cols = pd.Index(sel["cell_id"]).get_indexer(ann["cell_id"]).astype(np.int64)
        r, c, v = _read_mtx_subset(get(f"mtx/gene_count.run_{run}.mtx.gz"), keep_cols, keep_rows)
        X = sp.csr_matrix((v, (r, c)), shape=(len(sel), len(genes)))
        obs = sel[["cell_id", "day", "embryo_id", "experimental_batch"]].copy()
        obs.index = sel.index.str.replace(r"-0$", "", regex=True).values  # names of the authors' AnnData objects
        obs.index.name = None
        parts.append(anndata.AnnData(X=X, obs=obs, var=genes.copy()))
    adata = anndata.concat(parts, merge="same")
    adata.obs["keep"] = "yes"
    return adata
