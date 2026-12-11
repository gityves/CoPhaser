"""Human breast cancer atlas (Pal et al. 2021, GSE161529): raw 10x counts of the TNBC, HER2+ and ER+
tumour samples, merged per subtype as in the original analysis. The authors' Seurat clusters (used to
select tumour epithelial cells) are provided in the paper metadata."""
import os
import re
import tarfile

import anndata
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp

from ._common import RAW_DIR, geo_series_file

GSE = "GSE161529"
SAMPLES = {
    "TNBC": ["GSM4909281_TN-MH0126", "GSM4909282_TN-MH0135", "GSM4909283_TN-SH0106", "GSM4909284_TN-MH0114-T2",
             "GSM4909285_TN-B1-MH4031", "GSM4909286_TN-B1-MH0131", "GSM4909287_TN-B1-Tum0554", "GSM4909288_TN-B1-MH0177"],
    "HER2": ["GSM4909289_HER2-AH0308", "GSM4909290_HER2-PM0337", "GSM4909291_HER2-MH0031", "GSM4909292_HER2-MH0069",
             "GSM4909293_HER2-MH0161", "GSM4909294_HER2-MH0176"],
    "ERTotal": ["GSM4909295_ER-AH0319", "GSM4909296_ER-MH0001", "GSM4909297_ER-MH0125", "GSM4909298_ER-PM0360",
                "GSM4909299_ER-MH0114-T3", "GSM4909300_ER-MH0032", "GSM4909301_ER-MH0042", "GSM4909302_ER-MH0025",
                "GSM4909303_ER-MH0151", "GSM4909304_ER-MH0163", "GSM4909307_ER-MH0040", "GSM4909309_ER-MH0043-T",
                "GSM4909315_ER-MH0167-T"],
}


def group_name(sample):
    """GSM4909287_TN-B1-Tum0554 -> TN_B1_0554 (sample names used in the authors' Seurat objects)."""
    name = sample.split("_", 1)[1]
    if name == "ER-MH0040":  # named ER_0040_T by the authors (GEO name lacks the -T suffix)
        name = "ER-MH0040-T"
    return re.sub(r"(MH|PM|SH|AH|Tum)(\d+)", r"\2", name).replace("-", "_")


def read_sample(sample, xdir, features):
    X = scipy.io.mmread(os.path.join(xdir, f"{sample}-matrix.mtx.gz")).T.tocsr().astype("float32")
    bc = pd.read_csv(os.path.join(xdir, f"{sample}-barcodes.tsv.gz"), header=None)[0].astype(str)
    a = anndata.AnnData(X=X, obs=pd.DataFrame(index=bc.values),
                        var=pd.DataFrame({"gene_ids": features[0].values, "feature_types": features[2].values},
                                         index=features[1].values))
    a.var_names_make_unique()
    a.obs["orig_file"] = sample
    a.obs["group"] = group_name(sample)
    return a


def build(subtype, raw_dir=os.path.join(RAW_DIR, "breast")):
    """Merged counts of one subtype ('TNBC', 'HER2' or 'ERTotal'), with the original per-sample filtering."""
    tar = geo_series_file(GSE, f"{GSE}_RAW.tar", raw_dir)
    feat = pd.read_csv(geo_series_file(GSE, f"{GSE}_features.tsv.gz", raw_dir), sep="\t", header=None)
    xdir = os.path.join(raw_dir, "x")
    if not os.path.isdir(xdir):
        with tarfile.open(tar) as t:
            t.extractall(xdir)
    parts = []
    for s in SAMPLES[subtype]:
        a = read_sample(s, xdir, feat)
        sc.pp.filter_cells(a, min_counts=300)
        sc.pp.filter_genes(a, min_cells=3)
        a.obs.index = a.obs["group"].astype(str) + "_" + a.obs.index
        parts.append(a)
    return anndata.concat(parts, join="outer")
