#!/bin/bash
# Full pipeline for "Beyond the noisy ground truth", in the order it was run.
# Steps 1-2 need ~50 GB of disk, a Hugging Face login with HEST-1k access, and an
# M-Optimus SageMaker endpoint (AWS Marketplace). Steps 3-5 take several hours.
# Run each step by hand rather than as a whole script.
set -e

## 1. Data
python prep_hest_prad.py                      # 23 PRAD slides + HEST-Benchmark splits -> slides_prad.yaml
python -c "from huggingface_hub import snapshot_download; snapshot_download('MahmoodLab/hest', repo_type='dataset', local_dir='data/hest', allow_patterns=['wsis/ZEN36.tif', 'st/ZEN36.h5ad', 'metadata/ZEN36.json'])"
python prep_10x_breast.py                     # BRCA10X
python fix_upsample_mpp.py slides_prad.yaml   # patient-1 images to 0.5 um/px

## 2. M-Optimus embeddings (and model outputs, whose spot mask and gene list later steps read)
python deploy_endpoint.py                     # prints the endpoint name
EP=<endpoint-name>
python run_slides_spotcenter.py --config slides_prad.yaml --endpoint $EP --embed-only
python run_slides_spotcenter.py --config slides_prad.yaml --endpoint $EP --predict-only
python run_slides_spotcenter.py --config slides.yaml --samples ZEN36 BRCA10X --endpoint $EP --embed-only
python run_slides_spotcenter.py --config slides.yaml --samples ZEN36 BRCA10X --endpoint $EP --predict-only
python delete_endpoint.py                     # deletes all m-optimus-paper-* endpoints (optional arg: AWS region); they are billed while running

## 3. Cross-patient predictor and tests (Sections 6.1-6.2)
export GENESET=all
python hest_cv_predict.py 0 1
ONLY_FINETUNED=1 ./run_par.sh fast_tests.py
./run_par.sh csplit_tests.py

## 4. Within-slide predictor and tests (Section 6.3)
SCHEMES=block python cv_ridge_predict.py ZEN36 MEND139 BRCA10X
PRED=block ONLY_FINETUNED=1 python fast_tests.py ZEN36 MEND139 BRCA10X

## 5. Figures and numbers
python make_paper_figures.py
python paper_numbers.py
python simulation.py
python regime_plot.py
