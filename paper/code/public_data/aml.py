"""Pediatric AML longitudinal scRNA-seq (Lambo et al. 2023, GSE235063): the authors' processed counts
and cell metadata of all 75 samples, concatenated in GEO sample order. Barcodes repeated across samples
are made unique (``-1``, ``-2``, ... suffixes, in that order), as in the figure notebook."""
import os
import urllib.request

import anndata
import pandas as pd
import scipy.io

from ._common import GEO, RAW_DIR, geo_sample_file

GSE = "GSE235063"


def sample_names(raw_dir):
    path = os.path.join(raw_dir, "filelist.txt")
    if not os.path.exists(path):
        os.makedirs(raw_dir, exist_ok=True)
        urllib.request.urlretrieve(f"{GEO}/series/GSE235nnn/{GSE}/suppl/filelist.txt", path)
    files = pd.read_csv(path, sep="\t")["Name"]
    return sorted({f.rsplit("_processed_", 1)[0] for f in files if "_processed_" in f})


def read_sample(sample, raw_dir):
    gsm = sample.split("_")[0]
    f = lambda k: geo_sample_file(gsm, f"{sample}_processed_{k}", raw_dir)
    X = scipy.io.mmread(f("matrix.mtx.gz")).T.tocsr().astype("float32")
    genes = pd.read_csv(f("genes.tsv.gz"), header=None)[0].astype(str).values
    bc = pd.read_csv(f("barcodes.tsv.gz"), header=None)[0].astype(str).values
    meta = pd.read_csv(f("metadata.tsv.gz"), sep="\t", index_col=0).reindex(bc)
    meta["sample_id"] = sample
    meta["batch"] = sample
    return anndata.AnnData(X=X, obs=meta, var=pd.DataFrame(index=genes))


def build(raw_dir=os.path.join(RAW_DIR, "aml")):
    adata = anndata.concat([read_sample(s, raw_dir) for s in sample_names(raw_dir)], join="outer", fill_value=0)
    adata.obs_names_make_unique()
    return adata
