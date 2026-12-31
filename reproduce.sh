#!/bin/bash
# Reproduce "Beyond the noisy ground truth" (v2). Run from the repository root:
#
#   ./reproduce.sh quick                 Route A without the pi1 tables (minutes)
#   ./reproduce.sh no-data               Route A: everything from the bundled per-gene results (~1.6 h)
#
#   Route B, the full pipeline, stage by stage (needs ~50 GB of data, a Hugging Face account
#   with HEST-1k access and an M-Optimus endpoint; days in all):
#   ./reproduce.sh data                  1. download and prepare the slides
#   python pipeline/deploy_endpoint.py   (prints the endpoint name; billed while it runs)
#   ./reproduce.sh m-optimus ENDPOINT    2. M-Optimus embeddings and outputs, then deletes the endpoint
#   ./reproduce.sh predictions           3. ridge predictors on the embeddings
#   ./reproduce.sh tests                 4. per-gene tests and count splitting (rewrites outputs/results_*)
#   ./reproduce.sh raw-analyses          5. spot-depth check, Figure 7, package check on four slides
#   ./reproduce.sh no-data               6. then route A on the new results
set -euo pipefail

DATASET_B=(ZEN36 BRCA10X TENX111 TENX116 TENX118 TENX141 TENX95 TENX157 TENX143 TENX158)

quick() {
  python analysis/paper_numbers.py                 # counts quoted in Section 6 (compare with outputs/paper_numbers_v2.txt)
  python analysis/simulation_pi1.py --summary-only # Table 1 (pi1 simulation), from the bundled per-gene simulations
  python analysis/simulation_section5.py           # Section 5, Table 2 and Figure 2 (~3 min)
  python figures/fig1_regime_plot.py               # Figure 1
  python figures/make_figures.py                   # Figures 3-6 and 8-12, from the paper's tables
}

no_data() {
  quick
  python analysis/pi1_and_genes.py                 # Table 4, Figures 3, 5, 6, gene lists (-> outputs/recomputed/; ~1.5 h)
  python verify/compare_tables.py                  # checks them against the paper's tables in outputs/
  python figures/make_figures.py --tables outputs/recomputed   # Figures 3-6 and 8-12, from the recomputed tables
}

data() {
  python pipeline/prep_hest_prad.py                # 23 PRAD slides + HEST-Benchmark splits -> config/slides_prad.yaml
  python -c "from huggingface_hub import snapshot_download as s; ids=['ZEN36','TENX111','TENX116','TENX118','TENX141','TENX95','TENX157','TENX143','TENX158']; s('MahmoodLab/hest', repo_type='dataset', local_dir='data/hest', allow_patterns=[p for i in ids for p in (f'wsis/{i}.tif', f'st/{i}.h5ad', f'metadata/{i}.json')])"
  python pipeline/prep_10x_breast.py               # BRCA10X (10x Genomics)
  python pipeline/fix_upsample_mpp.py              # patient-1 PRAD images to 0.5 um/px
  python pipeline/fix_xenium5k_mpp.py              # Xenium 5K images with correct pixel size
}

m_optimus() {
  local endpoint="$1"
  python pipeline/run_slides_spotcenter.py --config config/slides_prad.yaml --endpoint "$endpoint" --embed-only
  python pipeline/run_slides_spotcenter.py --config config/slides_prad.yaml --endpoint "$endpoint" --predict-only
  python pipeline/run_slides_spotcenter.py --endpoint "$endpoint" --embed-only --samples "${DATASET_B[@]}"
  python pipeline/run_slides_spotcenter.py --endpoint "$endpoint" --predict-only --samples "${DATASET_B[@]}"
  python pipeline/delete_endpoint.py               # deletes every m-optimus-paper-* endpoint
}

predictions() {
  python pipeline/hest_cv_predict.py               # cross-patient (both HEST-Benchmark folds)
  SCHEMES=block python pipeline/cv_ridge_predict.py ZEN36 MEND139 BRCA10X   # within-slide spatial blocks
}

tests() {
  python pipeline/run_tests.py crosspatient --redo
  python pipeline/run_tests.py panel --redo
  python pipeline/run_tests.py datasetB --redo
  python pipeline/run_tests.py within --redo
  python pipeline/run_count_splitting.py --predictor finetuned --redo
  python pipeline/run_count_splitting.py --predictor zeroshot --redo
}

raw_analyses() {
  python analysis/depth_check.py                   # Section 6.3, spot depth
  python figures/fig_spatial_mend151.py            # Figure 7
  python verify/check_package_against_paper.py     # noisyground against the stored results on four slides
}

usage() {
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
}

case "${1:-}" in
  quick) quick ;;
  no-data) no_data ;;
  data) data ;;
  m-optimus) [ $# -eq 2 ] || usage; m_optimus "$2" ;;
  predictions) predictions ;;
  tests) tests ;;
  raw-analyses) raw_analyses ;;
  *) usage ;;
esac
