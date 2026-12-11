"""Unpack auxiliary.zip of the paper's Zenodo record into paper/code (files already present are kept).

    python -m public_data.install_auxiliary [path/to/auxiliary.zip]
"""
import os
import shutil
import sys
import zipfile

from ._common import ROOT, fetch
from .prepare import METADATA_DIR, ZENODO_FILES_URL

CODE = os.path.join(ROOT, "paper", "code")
# files the notebooks read outside paper/code
ALSO = {"figure_2/vasa/umap_LeidenSphaseCelltype_vasa.tsv":
        os.path.join(ROOT, "data", "cellcycle_maxine", "different_cell_types", "umap_LeidenSphaseCelltype_vasa.tsv")}


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = os.path.join(os.path.dirname(METADATA_DIR), "auxiliary.zip")
        if not os.path.exists(path) and ZENODO_FILES_URL:
            path = fetch(f"{ZENODO_FILES_URL}/auxiliary.zip", path)
    with zipfile.ZipFile(path) as z:
        for rel in z.namelist():
            for dest in [os.path.join(CODE, rel)] + ([ALSO[rel]] if rel in ALSO else []):
                if os.path.exists(dest):
                    print("exists, kept:", dest)
                    continue
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(rel) as fi, open(dest, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                print("wrote", dest)


if __name__ == "__main__":
    main()
