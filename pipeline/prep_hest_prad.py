# Copyright 2026 Bioptimus
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare the HEST-Benchmark PRAD task (Visium prostate, MEND1xx samples).

1. Downloads the official patient-stratified splits from MahmoodLab/hest-bench
   (PRAD/splits/train_k.csv, test_k.csv) into data/hest_bench/PRAD/.
2. Downloads the HEST metadata table and every PRAD sample's WSI + h5ad from
   MahmoodLab/hest into data/hest/ (skips files already present).
3. Checks each WSI's MPP as read by the Bioptimus reader against HEST's
   pixel_size_um_estimated, and reports spot counts and patient IDs.
4. Writes slides_prad.yaml for run_slides_spotcenter.py.
"""

import os, time, json
from pathlib import Path
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

PROJECT = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
HEST_DIR = PROJECT / "data" / "hest"
BENCH = PROJECT / "data" / "hest_bench" / "PRAD"
BENCH.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
api = HfApi()

# 1. splits
files = [
    f
    for f in api.list_repo_files("MahmoodLab/hest-bench", repo_type="dataset")
    if f.startswith("PRAD/")
]
split_files = sorted(f for f in files if f.startswith("PRAD/splits/"))
extra = [f for f in files if f.endswith(".json") and "/" not in f[len("PRAD/") :]]
for f in split_files + extra:
    p = hf_hub_download(
        "MahmoodLab/hest-bench",
        f,
        repo_type="dataset",
        local_dir=BENCH.parent.parent / "hest_bench_raw",
    )
    dst = BENCH / Path(f).name
    dst.write_bytes(Path(p).read_bytes())
print(
    "split files:",
    [Path(f).name for f in split_files],
    "| extra:",
    [Path(f).name for f in extra],
)
folds = {}
for f in split_files:
    name = Path(f).stem  # train_0 / test_0
    folds[name] = pd.read_csv(BENCH / Path(f).name).sample_id.tolist()
for k in sorted(folds):
    print(f"  {k}: {len(folds[k])} samples: {', '.join(folds[k])}")
samples = sorted(set(s for v in folds.values() for s in v))
print(f"PRAD samples: {len(samples)}")

# 2. metadata + downloads
meta_name = sorted(
    f
    for f in api.list_repo_files("MahmoodLab/hest", repo_type="dataset")
    if f.startswith("HEST_v") and f.endswith(".csv")
)[-1]
meta = pd.read_csv(
    hf_hub_download("MahmoodLab/hest", meta_name, repo_type="dataset")
).set_index("id")
print("metadata:", meta_name)
for i, sid in enumerate(samples, 1):
    have = (
        list((HEST_DIR / "wsis").glob(f"{sid}.*"))
        and (HEST_DIR / "st" / f"{sid}.h5ad").exists()
    )
    if have:
        print(f"[{i}/{len(samples)}] {sid}: already present")
        continue
    for attempt in range(1, 5):
        try:
            snapshot_download(
                "MahmoodLab/hest",
                repo_type="dataset",
                local_dir=HEST_DIR,
                max_workers=4,
                allow_patterns=[
                    f"wsis/{sid}.tif",
                    f"wsis/{sid}.tiff",
                    f"st/{sid}.h5ad",
                    f"metadata/{sid}.json",
                ],
            )
            break
        except Exception as e:
            if attempt == 4:
                raise
            print(
                f"  {sid}: download failed ({type(e).__name__}); retry in {30*attempt}s"
            )
            time.sleep(30 * attempt)
    w = next((HEST_DIR / "wsis").glob(f"{sid}.*"))
    print(f"[{i}/{len(samples)}] {sid}: {w.stat().st_size/1e9:.2f} GB")

# 3. checks
from bioptimus.io.wsi.factory import WSI
import h5py

rows = []
cols = [
    c
    for c in (
        "patient",
        "st_technology",
        "organ",
        "oncotree_code",
        "disease_state",
        "pixel_size_um_estimated",
        "pixel_size_um_embedded",
        "spots_under_tissue",
        "nb_genes",
    )
    if c in meta.columns
]
for sid in samples:
    w = next((HEST_DIR / "wsis").glob(f"{sid}.*"))
    mpp = WSI(str(w)).mpp
    with h5py.File(HEST_DIR / "st" / f"{sid}.h5ad", "r") as f:
        n_spots = f["obsm/spatial"].shape[0]
    r = {
        "sample_id": sid,
        "reader_mpp": mpp,
        "n_spots_h5ad": n_spots,
        "fold_test": ",".join(
            k for k, v in folds.items() if k.startswith("test") and sid in v
        ),
    }
    r.update({c: meta.loc[sid, c] for c in cols})
    est = r.get("pixel_size_um_estimated")
    r["mpp_ok"] = (mpp is not None) and (
        est is None or pd.isna(est) or abs(mpp / est - 1) < 0.1
    )
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(BENCH / "prad_samples.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
bad = df[~df.mpp_ok]
print("MPP problems:", "none" if bad.empty else bad.sample_id.tolist())

# 4. slides_prad.yaml
with open(PROJECT / "config" / "slides_prad.yaml", "w") as fh:
    fh.write("# HEST-Benchmark PRAD task (generated by prep_hest_prad.py)\nsamples:\n")
    for r in rows:
        fh.write(
            f"  - id: {r['sample_id']}\n    tissue: PRAD\n    technology: Visium\n"
            f"    note: \"patient {r.get('patient', '?')}, test fold {r['fold_test']}\"\n"
        )
print("wrote slides_prad.yaml; DONE")
