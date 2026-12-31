# Beyond the noisy ground truth

Code and manuscript for

> J.-P. Vert. *Beyond the noisy ground truth: when do in silico predictions outperform spatial transcriptomics observations?* bioRxiv, December 2026. https://doi.org/10.64898/2026.12.11.773232

The paper shows that, when the errors of a prediction P and of an experimental measurement O are independent given the true expression T, Corr(P,O) = Corr(P,T) · Corr(O,T). The prediction is therefore more accurate than the measurement exactly when Corr(P,O) > Corr(O,T)². The paper gives estimators of Corr(O,T) for count, proportion and log-count data, a bootstrap test, and a held-out validation by count splitting. It applies them to Visium slides with a predictor built on H&E foundation-model embeddings.

## Repository layout

```
paper/                  manuscript (main.tex, bibli.bib, main.pdf) and figures
analysis.py             estimators of Corr(O,T) (Poisson, spotnorm, exact-Poisson log-count)
rerun_pearson_log1p.py  data readers (h5ad, zarr v3) used by the other scripts
prep_hest_prad.py       download the HEST-Benchmark PRAD task (23 slides) and its splits
prep_10x_breast.py      download and format the 10x Visium breast cancer slide (BRCA10X)
fix_upsample_mpp.py     resample patient-1 PRAD images to 0.5 um/px
deploy_endpoint.py      create an M-Optimus SageMaker endpoint (AWS Marketplace subscription needed)
delete_endpoint.py      delete it when done (endpoints are billed while running)
run_slides_spotcenter.py  M-Optimus embeddings of the H&E tile centred on each spot
hest_cv_predict.py      cross-patient ridge predictor (Section 6.1)
fast_tests.py           bootstrap tests, both scales (Sections 6.1 and 6.3)
csplit_tests.py         count-splitting validation (Section 6.2)
cv_ridge_predict.py     within-slide block cross-validation predictor (Section 6.3)
run_par.sh, run_groups.sh  run a script over slides in parallel workers
make_paper_figures.py   Figures 3-6
paper_numbers.py        numbers quoted in Section 6 and Table 2
simulation.py           simulation study and its figure (Section 5)
regime_plot.py          Figure 1
slides.yaml, slides_prad.yaml  slide lists (slides.yaml also lists Xenium slides not used in the paper)
outputs/results_*_all/  per-gene test results behind every number in Section 6
```

## Reproducing the paper

### Without any data or model access

The per-gene results of every test reported in the paper are included in `outputs/`. From them you can reproduce the numbers and three of the four real-data figures:

```bash
pip install numpy pandas scipy matplotlib
python paper_numbers.py          # numbers of Section 6 and Table 2
python simulation.py             # Section 5 and its figure
python regime_plot.py            # Figure 1
```

`make_paper_figures.py` redraws Figures 3, 5 and 6 from these tables. Figure 4 also needs the H&E image, counts and predictions of slide MEND151, so it requires the full pipeline below.

### Full pipeline

The full pipeline downloads about 50 GB of public data. It also needs access to the M-Optimus foundation model (Bioptimus), here through an AWS SageMaker endpoint. See `reproduce.sh` for the exact commands, in order:

1. **Data.** `prep_hest_prad.py` downloads the 23 PRAD slides of HEST-1k and the official HEST-Benchmark patient splits, and writes `slides_prad.yaml`. The rectal slide ZEN36 is downloaded from HEST-1k in the same way. `prep_10x_breast.py` downloads the 10x Genomics breast cancer slide. `fix_upsample_mpp.py slides_prad.yaml` resamples the patient-1 images.
2. **Embeddings.** `run_slides_spotcenter.py` computes the M-Optimus embedding of the H&E tile centred on each spot (`--embed-only`) and the model's own output (`--predict-only`). The downstream scripts read its spot mask and gene list. The paper's predictors use only the embeddings.
3. **Cross-patient predictor and tests** (Sections 6.1-6.2): `hest_cv_predict.py`, `fast_tests.py`, `csplit_tests.py`.
4. **Within-slide predictor and tests** (Section 6.3): `cv_ridge_predict.py`, `fast_tests.py` with `PRED=block`.
5. **Figures and numbers:** `make_paper_figures.py`, `paper_numbers.py`.

All analyses in the paper use every gene with a mean count of at least 0.5 per spot after the spot-depth filter. This is the `GENESET=all` setting of the scripts. Without it, the scripts restrict genes to the M-Optimus output panel, a setting not used in the paper.

Bootstrap tests use 1,000 resamples per gene and can take several hours. The scripts checkpoint their progress (`BUDGET_S` stops a run after that many seconds; rerunning resumes). On a machine with little memory, run fewer slides in parallel (`run_groups.sh`).

### Setup

Python 3.10-3.12. See `requirements.txt`; the full pipeline also needs `libvips` (`brew install libvips`). Data download needs a Hugging Face account with access to the gated HEST-1k dataset.

## Data

- HEST-1k and HEST-Benchmark: https://huggingface.co/datasets/MahmoodLab/hest and https://huggingface.co/datasets/MahmoodLab/hest-bench (see the dataset cards for their licence and terms of use).
- 10x Genomics, *Human Breast Cancer: Visium Fresh Frozen, Whole Transcriptome* (downloaded by `prep_10x_breast.py`).

No data are redistributed in this repository, except per-gene summary statistics in `outputs/`.

## License.
Our code is released under the Apache License 2.0. See [LICENSE](./LICENSE.md) for additional details. The datasets used by the scripts are not covered by this license; see their own terms above.

## Citation.

If you find this repository useful, please consider giving a star ⭐ and citation:
```
@article{vert2026beyond,
  author = {Vert, Jean-Philippe},
  title = {Beyond the noisy ground truth: when do in silico predictions outperform spatial transcriptomics observations?},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.12.11.773232},
}
```

## Acknowledgements

The code was written and run with the help of Claude (Anthropic).
