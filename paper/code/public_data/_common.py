"""Shared helpers for rebuilding the analysed datasets from their public sources.

Every dataset module exposes ``build(raw_dir) -> AnnData`` that downloads (if needed) the public
files into ``raw_dir`` and returns the AnnData object the figure notebooks start from (raw counts).
"""
import gzip
import os
import shutil
import urllib.request

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RAW_DIR = os.environ.get("COPHASER_RAW_DIR", os.path.join(ROOT, "data", "public_raw"))
OUT_DIR = os.environ.get("COPHASER_DATA_DIR", os.path.join(ROOT, "data", "public_h5ad"))
GEO = "https://ftp.ncbi.nlm.nih.gov/geo"


def fetch(url, dest):
    """Download ``url`` to ``dest`` unless it already exists. Returns ``dest``."""
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    print("downloading", url)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    os.replace(tmp, dest)
    return dest


def geo_sample_file(gsm, fname, raw_dir):
    """Download a supplementary file of a GEO sample (GSMxxxxxxx)."""
    stub = gsm[:-3] + "nnn"
    return fetch(f"{GEO}/samples/{stub}/{gsm}/suppl/{fname}", os.path.join(raw_dir, fname))


def geo_series_file(gse, fname, raw_dir):
    stub = gse[:-3] + "nnn"
    return fetch(f"{GEO}/series/{stub}/{gse}/suppl/{fname}", os.path.join(raw_dir, fname))


def gunzip(path):
    out = path[:-3]
    if not os.path.exists(out):
        with gzip.open(path, "rb") as fi, open(out + ".part", "wb") as fo:
            shutil.copyfileobj(fi, fo, length=1 << 20)
        os.replace(out + ".part", out)
    return out


def read_loom(path, obs_names="CellID", var_names="Gene"):
    """Minimal loom reader (h5py only), equivalent to ``scanpy.read_loom``: cells x genes,
    with the main matrix in X and in layers['matrix'], and every loom layer as a layer."""
    with h5py.File(path, "r") as h:
        def mat(ds):
            return sp.csr_matrix(ds[...].T)
        X = mat(h["matrix"])
        layers = {"matrix": X.copy()}
        for k in h["layers"]:
            if k != "":
                layers[k] = mat(h["layers"][k])
        def attrs(g):
            d = {}
            for k in g:
                v = g[k][...]
                if v.ndim == 1:
                    d[k] = v.astype(str) if v.dtype.kind in "SO" else v
            return pd.DataFrame(d)
        obs = attrs(h["col_attrs"])
        var = attrs(h["row_attrs"])
    obs.index = obs.pop(obs_names).values
    var.index = var.pop(var_names).values
    return anndata.AnnData(X=X, obs=obs, var=var, layers=layers)


def counts_from_lognorm(X, library_size, target_sum=1e4):
    """Invert log1p(normalize_total(target_sum)) given the per-cell library size."""
    X = sp.csr_matrix(X, dtype=np.float64)
    X.data = np.expm1(X.data)
    X = sp.diags(np.asarray(library_size, dtype=np.float64) / target_sum) @ X
    X.data = np.rint(X.data)
    X.eliminate_zeros()
    return X.astype(np.float32)


def add_metadata(adata, csv):
    """Left-join a per-cell metadata table (index = barcode) published with the paper onto adata.obs,
    keeping only the cells present in the table."""
    meta = pd.read_csv(csv, index_col=0)
    missing = meta.index.difference(adata.obs_names)
    if len(missing):
        print(f"warning: {len(missing)} metadata barcodes not found in the data")
    adata = adata[meta.index.intersection(adata.obs_names)].copy()
    for c in meta.columns:
        adata.obs[c] = meta.loc[adata.obs_names, c].values
    return adata


def write(adata, name, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    adata.write_h5ad(path, compression="gzip")
    print("wrote", path, adata.shape)
    return path
