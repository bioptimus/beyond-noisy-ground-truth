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

"""Rewrite the three broken Xenium 5K TIFFs with correct MPP metadata.

The HEST wsis/ TIFFs for TENX157, TENX143, TENX158 have an XResolution tag
that OpenSlide reads as ~0.027 µm/px, which is 10× off from the true value
(0.274 µm/px per HEST's metadata CSV). Bioptimus then downsamples the slides
by ~18× to reach its 0.5 µm/px working grid, leaving only 24-52 tiles per
slide.

We re-save each TIFF as a pyramidal tiled TIFF with xres/yres set from
HEST's pixel_size_um_estimated. The output files go in data/hest/wsis_fixed/.
Then rerun M-Optimus on those with:

    python run_slides.py --samples TENX157 TENX143 TENX158 --redo TENX157 TENX143 TENX158

(the batch script will pick up the corrected WSIs if we swap the symlinks
below)
"""

import os
from pathlib import Path
import pyvips
import pandas as pd
from huggingface_hub import hf_hub_download

PROJECT = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
WSI_DIR = PROJECT / "data" / "hest" / "wsis"
FIXED_DIR = PROJECT / "data" / "hest" / "wsis_fixed"
FIXED_DIR.mkdir(parents=True, exist_ok=True)

BROKEN = ["TENX157", "TENX143", "TENX158"]

# Pull the metadata CSV to get the true MPP per sample
meta_csv = hf_hub_download(
    repo_id="MahmoodLab/hest", repo_type="dataset", filename="HEST_v1_3_0.csv"
)
meta = pd.read_csv(meta_csv).set_index("id")

for sid in BROKEN:
    mpp_um = float(meta.loc[sid, "pixel_size_um_estimated"])
    xres_ppm = 1000.0 / mpp_um  # pyvips wants px/mm
    src = next(WSI_DIR.glob(f"{sid}.*"))
    dst = FIXED_DIR / f"{sid}.tiff"
    print(
        f"\n[{sid}] native mpp = {mpp_um:.4f} µm/px  →  " f"xres = {xres_ppm:.1f} px/mm"
    )
    print(f"  src: {src}  ({src.stat().st_size/1e9:.2f} GB)")
    if dst.exists():
        print(f"  dst already exists ({dst.stat().st_size/1e9:.2f} GB) — skipping")
        continue
    print(f"  dst: {dst}  (converting with pyvips...)")
    img = pyvips.Image.new_from_file(str(src), access="sequential")
    img.tiffsave(
        str(dst),
        tile=True,
        tile_width=256,
        tile_height=256,
        pyramid=True,
        compression="jpeg",
        Q=90,
        bigtiff=True,
        xres=xres_ppm,
        yres=xres_ppm,
    )
    print(f"  wrote {dst.stat().st_size/1e9:.2f} GB")

# Point Bioptimus at the fixed files by replacing symlinks in data/wsi/{sid}/
WSI_LINK_ROOT = PROJECT / "data" / "wsi"
for sid in BROKEN:
    dsub = WSI_LINK_ROOT / sid
    dsub.mkdir(parents=True, exist_ok=True)
    for old in dsub.glob(f"{sid}.*"):
        print(f"removing old symlink: {old}")
        old.unlink()
    link = dsub / f"{sid}.tiff"
    link.symlink_to((FIXED_DIR / f"{sid}.tiff").resolve())
    print(f"symlink: {link} -> {FIXED_DIR / f'{sid}.tiff'}")

# Verify via Bioptimus' own reader that MPP now looks right.
from bioptimus.io.wsi.factory import WSI

for sid in BROKEN:
    link = WSI_LINK_ROOT / sid / f"{sid}.tiff"
    r = WSI(str(link))
    print(
        f"\n[{sid}] reader: levels={r.level_count}, mpp={r.mpp}, dims={r.props.DIMENSIONS}"
    )
