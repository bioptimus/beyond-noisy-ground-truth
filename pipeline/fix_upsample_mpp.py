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

"""Upsample slides whose native resolution is coarser than M-Optimus's 0.5 um/px.

The Bioptimus tile extractor only downsamples, so slides scanned at > 0.5 um/px
(HEST PRAD patient 1: 0.57 and 0.69 um/px) are refused. For each such slide in
the config, write data/hest/wsis_fixed/{sid}.tiff resampled (Lanczos) to exactly
0.5 um/px, plus {sid}_coord_scale.json with the factor that maps the h5ad spot
coordinates (original pixels) onto the new image.

Usage: python fix_upsample_mpp.py slides_prad.yaml
"""

import sys, json
import os
from pathlib import Path
import yaml, pyvips
from bioptimus.io.wsi.factory import WSI

PROJECT = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
HEST = PROJECT / "data" / "hest"
FIXED = HEST / "wsis_fixed"
FIXED.mkdir(parents=True, exist_ok=True)
TARGET = 0.5
cfg = yaml.safe_load(
    open(sys.argv[1] if len(sys.argv) > 1 else PROJECT / "config" / "slides_prad.yaml")
)
for s in cfg["samples"]:
    sid = s["id"]
    src = next((HEST / "wsis").glob(f"{sid}.*"))
    mpp = float(WSI(str(src)).mpp)
    if mpp <= TARGET:
        continue
    dst = FIXED / f"{sid}.tiff"
    meta = FIXED / f"{sid}_coord_scale.json"
    scale = mpp / TARGET
    if not (dst.exists() and meta.exists()):
        img = pyvips.Image.new_from_file(str(src))
        if img.bands > 3:
            img = img[0:3]
        out = img.resize(scale, kernel="lanczos3")
        print(
            f"[{sid}] {mpp:.4f} um/px -> {TARGET} (x{scale:.4f}): {img.width}x{img.height} -> {out.width}x{out.height}"
        )
        out.tiffsave(
            str(dst),
            tile=True,
            tile_width=256,
            tile_height=256,
            pyramid=True,
            compression="jpeg",
            Q=90,
            bigtiff=True,
            xres=1000.0 / TARGET,
            yres=1000.0 / TARGET,
        )
        meta.write_text(
            json.dumps({"coord_scale": scale, "native_mpp": mpp, "target_mpp": TARGET})
        )
    r = WSI(str(dst))
    print(
        f"[{sid}] check: reader mpp={float(r.mpp):.4f}, dims={r.props.DIMENSIONS}, coord_scale={scale:.4f}"
    )
print("DONE")
