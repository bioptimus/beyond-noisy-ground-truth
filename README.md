# Beyond the noisy ground truth (v2)

Code, results and manuscript for

> J.-P. Vert. *Beyond the noisy ground truth: when do in silico predictions outperform spatial transcriptomics
> observations?* bioRxiv, 2026 (version 2). https://doi.org/10.64898/2026.12.11.773232

When the errors of a prediction P and of an experimental measurement O are independent given the true expression
T, Corr(P,O) = Corr(P,T) · Corr(O,T), so the prediction is more accurate than the measurement exactly when
Corr(P,O) > Corr(O,T)². The paper estimates the precision Corr(O,T) of spatial transcriptomics counts, tests the
inequality gene by gene, estimates the fraction of genes on which a predictor wins, and applies this to M-Optimus,
an H&E foundation model, on 33 Visium and Xenium slides.

> This is research code accompanying a paper. It is not an officially supported Bioptimus product, and it is
> not part of Bioptimus's commercial offering (models, `bioptimus-sdk`).
> M-Optimus predictions are for research use only and are not a medical device.

**To evaluate your own predictor, use the [`noisyground`](https://github.com/bioptimus/noisyground) package**, which holds the estimators,
the test, the π̂₁ estimate, count splitting and the regime plot. This repository only reproduces the paper, and
all its statistics go through `noisyground`.

## What reproduces what

| Paper | Script | Needs |
|---|---|---|
| Figure 1 (regimes) | `figures/fig1_regime_plot.py` | nothing |
| Section 5, Figure 2, Table 2 (spotnorm) | `analysis/simulation_section5.py` | nothing |
| Table 1 (π̂₁ in simulation) | `analysis/simulation_pi1.py` (`--summary-only`: from the bundled simulations) | nothing |
| Table 4, Figure 3 (π̂₁ by setting) | `analysis/pi1_and_genes.py`, then `figures/make_figures.py` | bundled results |
| Figure 4 (cross-patient regime plots) | `figures/make_figures.py` | bundled results |
| Figures 5 and 6 (π̂₁ by expression, by precision) | `analysis/pi1_and_genes.py`, `figures/make_figures.py` | bundled results |
| Section 6.4, Table 5 (gene-level combination) | `analysis/pi1_and_genes.py` (`outputs/recomputed/reorg/genes_*.csv`) | bundled results |
| Figure 8 (count splitting) | `figures/make_figures.py` | bundled results |
| Figures 9-12 (appendix) | `figures/make_figures.py` | bundled results |
| Counts quoted in Section 6 | `analysis/paper_numbers.py` | bundled results |
| Section 6.3, spot depth | `analysis/depth_check.py` | raw data |
| Figure 7 (MEND151) | `figures/fig_spatial_mend151.py` | raw data |
| Per-gene results (`outputs/results_*`) | `pipeline/run_tests.py`, `pipeline/run_count_splitting.py` | raw data, predictions |
| Predictions | `pipeline/run_slides_spotcenter.py`, `pipeline/hest_cv_predict.py`, `pipeline/cv_ridge_predict.py` | raw data, M-Optimus |

## Reproducing the paper

```bash
pip install git+https://github.com/bioptimus/noisyground   # or, once on PyPI: pip install noisyground
pip install -r requirements.txt     # the first block suffices without raw data
```

`reproduce.sh` runs one route or stage at a time, from the repository root; `./reproduce.sh` alone lists them:

| Command | What it does | Needs | Time |
|---|---|---|---|
| `./reproduce.sh quick` | Section 6 counts, Section 5 and Table 1 simulations, Figures 1-6 and 8-12 from the paper's tables | nothing | minutes |
| `./reproduce.sh no-data` | the same, plus every π̂₁ table and gene list recomputed and checked against the paper's (route A) | nothing | ~1.6 h |
| `./reproduce.sh data` | route B, stage 1: download and prepare the slides | Hugging Face access to HEST-1k, ~50 GB | hours |
| `./reproduce.sh m-optimus ENDPOINT` | stage 2: M-Optimus embeddings and outputs for every slide, then deletes the endpoint | an M-Optimus endpoint | hours |
| `./reproduce.sh predictions` | stage 3: cross-patient and within-slide ridge predictors | stage 2 | hours |
| `./reproduce.sh tests` | stage 4: per-gene tests and count splitting, rewriting `outputs/results_*` | stage 3 | a day |
| `./reproduce.sh raw-analyses` | stage 5: spot-depth check, Figure 7, package check on four slides | stage 2 | minutes |

Route B is stages 1 to 5 in this order, then `./reproduce.sh no-data` on the new results. Before stage 2, create
the endpoint with `python pipeline/deploy_endpoint.py`, which prints its name.

### Without any data or model access

`outputs/` holds the per-gene results of every test in the paper (one CSV per slide, scale and predictor), and the
paper's own analysis tables. From them, `./reproduce.sh no-data` (route A) recomputes every π̂₁ estimate, the
gene-level lists, the counts of Section 6 and all figures except Figure 7, into `outputs/recomputed/`, and
`verify/compare_tables.py` checks the recomputed tables against the paper's. The checks we ran:

* every recomputed π̂₁ point estimate, percentage of significant pairs and gene list equals the paper's to 1e-13;
* the 95% intervals of π̂₁ also match to the digit for dataset B, the expression bins, single slides and the
  per-slide estimates. They resample slides in the order recorded in `config/slide_order.json`, which is needed
  for that; any order gives the same point estimates. For the nine dataset-A rows of `pi1_estimates.csv`, the
  paper's run was resumed across sessions with a generator shared by the settings, so its intervals cannot be
  replayed exactly; the recomputed bounds differ from the paper's by at most 2.1 percentage points, which is
  Monte Carlo error of the 100 slide resamples (`compare_tables.py` checks them to within 3 points);
* the counts of `analysis/paper_numbers.py` equal `outputs/paper_numbers_v2.txt`;
* the figures of `figures/make_figures.py` and `figures/fig_spatial_mend151.py` match those of the manuscript in
  `paper/figures/`: eight pixel for pixel, two (Figures 4 and 10) to within 3 grey levels on under 1% of pixels,
  where overlapping points are drawn in a different order.

### Full pipeline

Route B (stages `data` to `raw-analyses` of `reproduce.sh`) downloads about 50 GB of public data and needs access to
the M-Optimus foundation model (Bioptimus), here through an AWS SageMaker endpoint from the
[AWS Marketplace](https://aws.amazon.com/marketplace/pp/prodview-vuclgz3jkjh7e); the paper used bioptimus-sdk v1.5.
Endpoints are billed while they run: delete them with `pipeline/delete_endpoint.py`.

* **Data.** HEST-1k and HEST-Benchmark from Hugging Face (dataset A: the 23 prostate Visium slides of the PRAD task;
  dataset B: ZEN36 and eight Xenium slides), and the 10x Genomics breast cancer slide (BRCA10X).
* **Predictions.** M-Optimus v1.5 gives the zero-shot predictor (its own output) and embeddings of the H&E tile
  centered on each spot; ridge regression on PCA(256) of the embeddings gives the cross-patient predictor (trained on
  the other patient, HEST-Benchmark folds) and the within-slide predictor (spatial blocks).
* **Tests.** `pipeline/run_tests.py` runs `noisyground.compare` on every slide of a setting (genes with mean count
  ≥ 0.5 after removing spots with N < 0.1 × median N; 1,000 bootstrap resamples; BH at 5% per slide), and
  `pipeline/run_count_splitting.py` the count-splitting check. They rewrite the CSVs of `outputs/results_*`
  exactly: on TENX95, `run_tests.py datasetB` reproduces the stored tables bit for bit, and
  `verify/check_package_against_paper.py` checks point estimates, intervals and p-values on MEND139, BRCA10X,
  TENX111 and count splitting on MEND150.

The M-Optimus and ridge scripts in `pipeline/` (with their helpers `analysis.py` and `rerun_pearson_log1p.py`) are
the ones that produced the paper's predictions, with the v2 settings as defaults; they do not use `noisyground`.

## Code style

The code follows the [Google Python style guide](https://google.github.io/styleguide/pyguide.html), with imports
ordered by `isort`, single-name imports allowed and 88-character lines: `isort . && black .` formats it, and
`pylint --rcfile=.pylintrc paperlib pipeline/run_tests.py ...` checks it. The scripts that were run as they are for
the paper (the M-Optimus run, ridge predictors, data preparation and their helpers in `pipeline/`, and the two
scripts copied from version 1, `analysis/simulation_section5.py` and `figures/fig1_regime_plot.py`) are only
formatted with `black`, which does not change what they do: rewriting them further could not be checked without
rerunning M-Optimus and the ridge fits. `pyproject.toml` lists them.

## Layout

```
paper/        the v2 manuscript (main.tex, bibli.bib, main.pdf) and its figures
noisyground   (separate package) estimators, tests, pi1, count splitting, plots
paperlib/     paths, slide lists, readers (h5ad, zarr v3), loaders of counts and predictions, figure style
pipeline/     data download, M-Optimus run, ridge predictors, per-gene tests, count splitting
analysis/     pi1 and gene lists, counts of Section 6, simulations, spot-depth check
figures/      every figure of the paper
verify/       checks against the paper's stored results
config/       slide lists, symbol-to-Ensembl map for the Xenium panels, slide order of the stored tables
data/hest_bench/PRAD/   HEST-Benchmark PRAD splits and sample table
outputs/      per-gene results (results_*), the paper's analysis tables (pi1_*, reorg/), simulation outputs
```

Folder names in `outputs/` keep those of the original run: `results_hest_prad_all_v15` (cross-patient ridge, all
genes), `results_hest_prad_v15` (panel genes, zero-shot and ridge), `results_other_v15` (dataset B, zero-shot),
`results_within_all_v15` (within-slide), `results_csplit_all_v15` and `results_csplit_v15_zeroshot` (count splitting).
Column names: `rho_PO_pearson_tilde` / `rho_OT_spotnorm` on the proportion scale, `rho_PO_pearson_log1p` /
`rho_OT_log1p_exact` on the log-count scale.

## Data

- HEST-1k and HEST-Benchmark: https://huggingface.co/datasets/MahmoodLab/hest and
  https://huggingface.co/datasets/MahmoodLab/hest-bench (see the dataset cards for their license and terms of use).
- 10x Genomics, *Human Breast Cancer: Visium Fresh Frozen, Whole Transcriptome*.

No data are redistributed here, except per-gene summary statistics in `outputs/` and the HEST-Benchmark PRAD split
files in `data/hest_bench/`.

## Version 1

The code of version 1 of the paper is tagged `v1` in this repository.

## License

Apache License 2.0; see [LICENSE](./LICENSE). The datasets are not covered by this license; see their own terms.
This is not an officially supported Bioptimus product.

## Citation

```bibtex
@article{vert2026beyond,
  author  = {Vert, Jean-Philippe},
  title   = {Beyond the noisy ground truth: when do in silico predictions outperform spatial transcriptomics observations?},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.11.773232},
}
```

## Acknowledgements

The code was written and run with the help of Claude (Anthropic).
