"""RPE1 FUCCI cells, scEU-seq (Battich et al. 2020, GSE128365). As in the paper, the EU-labeled
(newly synthesised) spliced and unspliced UMI counts are used; cell metadata (FUCCI, plate, condition)
come from the GEO metadata table. GEO lists Ensembl gene IDs only: gene symbols are taken from the
gene table published with the paper metadata (``genes_csv``) when given."""
import os

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._common import RAW_DIR, geo_series_file

GSE = "GSE128365"


def build(raw_dir=os.path.join(RAW_DIR, "battich"), genes_csv=None):
    f = lambda k: geo_series_file(GSE, f"{GSE}_SupplementaryData_RPE1_{k}.csv.gz", raw_dir)
    s = pd.read_csv(f("labeled_splicedUMI"), index_col=0)
    u = pd.read_csv(f("labeled_unsplicedUMI"), index_col=0).reindex(index=s.index, columns=s.columns)
    meta = pd.read_csv(f("metadata"), index_col=0).T
    for c in meta.columns:
        try:
            meta[c] = pd.to_numeric(meta[c])
        except ValueError:
            pass
    S = sp.csr_matrix(s.values.T.astype(np.float32))
    adata = anndata.AnnData(X=S.copy(), obs=meta.loc[s.columns], var=pd.DataFrame({"Gene_Id": s.index}, index=s.index),
                            layers={"matrix": S.copy(), "spliced": S, "unspliced": sp.csr_matrix(u.values.T.astype(np.float32))})
    if genes_csv is not None:
        genes = pd.read_csv(genes_csv)  # columns: Gene_Id, Symbol, Name
        adata = adata[:, genes["Gene_Id"].values].copy()
        adata.var = genes.set_index(pd.RangeIndex(len(genes)).astype(str))
        adata.var_names = adata.var["Symbol"].astype(str).values
    return adata
