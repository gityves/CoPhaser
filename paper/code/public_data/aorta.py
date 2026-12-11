"""Mouse aorta circadian scRNA-seq (Auerbach et al. 2022, Tempo paper data on Dropbox): the per-cell-type
AnnData objects of the authors are concatenated, with a ``celltype`` column."""
import os
import zipfile

import anndata

from ._common import RAW_DIR, fetch

URL = ("https://www.dropbox.com/scl/fo/w2tgpbms9vzv9tza0hr9m/ACt3PooArnfwAl2AZMKz0WE"
       "?rlkey=kxq8jj4v4yvhl08vanxtclrnt&dl=1")
CELLTYPES = ["endothelial", "fibroblast", "macrophage", "smc"]


def build(raw_dir=os.path.join(RAW_DIR, "aorta")):
    z = fetch(URL, os.path.join(raw_dir, "tempo_paper_aorta_data.zip"))
    parts = []
    for ct in CELLTYPES:
        f = os.path.join(raw_dir, ct, "adata.h5ad")
        if not os.path.exists(f):
            with zipfile.ZipFile(z) as zf:
                zf.extract(f"{ct}/adata.h5ad", raw_dir)
        a = anndata.read_h5ad(f)
        a.obs["celltype"] = ct
        parts.append(a)
    return anndata.concat(parts)
