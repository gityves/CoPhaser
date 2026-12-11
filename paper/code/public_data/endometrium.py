"""Human endometrium snRNA-seq atlas (Marečková et al. 2024, E-MTAB-14039; Reproductive Cell Atlas
object). The published object stores log1p(counts / n_counts * 1e4); raw counts are recovered from the
per-nucleus library size ``n_counts``, as in the figure notebooks."""
import os

import anndata
import numpy as np

from ._common import RAW_DIR, counts_from_lognorm, fetch

URL = "https://cellgeni.cog.sanger.ac.uk/vento/reproductivecellatlas/endometriumAtlasV2_nuclei.h5ad"


def build(raw_dir=os.path.join(RAW_DIR, "endometrium"), recover_counts=True):
    path = fetch(URL, os.path.join(raw_dir, os.path.basename(URL)))
    adata = anndata.read_h5ad(path)
    if recover_counts:
        adata.layers["total"] = counts_from_lognorm(adata.X, adata.obs["n_counts"].to_numpy())
    return adata
