# Public data

All datasets analysed in the paper are public. This folder rebuilds, from the original
deposits, the count matrices the figure notebooks start from, and attaches the per-cell
metadata published with the paper (inferred phases, latent coordinates, annotations;
Zenodo, see `prepare.py`).

```bash
cd paper/code
python -m public_data.prepare all                    # -> data/public_h5ad/<table>.h5ad
python -m public_data.prepare aorta --notebook-inputs  # also write the files the notebooks read
python figure_5/get_data.py                          # same, for the datasets of one figure
```

Raw downloads go to `data/public_raw` (`$COPHASER_RAW_DIR`), outputs to `data/public_h5ad`
(`$COPHASER_DATA_DIR`). No R installation is needed.

| Dataset | Module | Source | Download | Notes |
|---|---|---|---|---|
| RPE1 FUCCI, scEU-seq (Battich 2020) | `battich` | GEO GSE128365 | 40 MB | EU-labeled spliced/unspliced counts; gene symbols from the paper gene table |
| RPE1, 10x (Lederer 2024) | `rpe_lederer` | Zenodo 12517650 (authors' objects) | 0.4 GB | identical counts, but 1,342 of the 15,237 analysed cells were filtered out by the authors (GEO looms are from a shallower run) |
| Mouse embryo VASA-seq (Salmen 2022) | `vasa` | GEO GSE176588 | 0.8 GB | single protein-coding genes; gene list of the paper object from the metadata |
| Breast cancer (Pal 2021) | `breast_cancer` | GEO GSE161529 | 2.2 GB | authors' Seurat clusters in the metadata |
| Pediatric AML (Lambo 2023) | `aml` | GEO GSE235063 (processed files) | ~4 GB | |
| Endometrium (Marečková 2024) | `endometrium` | Reproductive Cell Atlas object (E-MTAB-14039) | 8.7 GB | counts recovered from log-normalised values and `n_counts` |
| Mouse aorta, circadian (Auerbach 2022) | `aorta` | Tempo authors' Dropbox | 1.35 GB | |
| Mouse embryo PSM (Qiu 2024) | `somite_qiu` | JAX atlas (per-run MTX + `df_cell.csv`) | ~14 GB | Tbx6+ mesodermal progenitors, embryos 1-31 |
| Ovarian cancer Xenium (10x Genomics; Ren 2025) | — | to be added | | |
