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

"""Prepare the 10x 'Human Breast Cancer: Visium Fresh Frozen, Whole Transcriptome'
slide (Space Ranger 1.3.0, 4,898 spots) in the same layout as the HEST samples,
so run_slides_spotcenter.py / rerun_pearson_log1p.py can process it as BRCA10X.

Writes:
  data/10x_breast/                      raw downloads
  data/hest/st/BRCA10X.h5ad             counts (in-tissue spots), var['gene_ids'], obsm['spatial'] (full-res px, x/y)
  data/hest/wsis_fixed/BRCA10X.tiff     pyramidal TIFF with MPP derived from the spot grid (100 um pitch)
and appends BRCA10X to slides.yaml.
"""

import os
from pathlib import Path
import shutil, tarfile, urllib.request
import numpy as np, pandas as pd

try:
    pd.options.future.infer_string = False
except Exception:
    pass

PROJECT = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
SID = "BRCA10X"
BASE = "https://cf.10xgenomics.com/samples/spatial-exp/1.3.0/Visium_Human_Breast_Cancer/Visium_Human_Breast_Cancer_"
RAW = PROJECT / "data" / "10x_breast"
RAW.mkdir(parents=True, exist_ok=True)
FILES = ["filtered_feature_bc_matrix.h5", "spatial.tar.gz", "image.tif"]
for f in FILES:
    dst = RAW / f
    if dst.exists() and dst.stat().st_size > 0:
        print(f"have {f} ({dst.stat().st_size/1e6:.0f} MB)")
        continue
    print(f"downloading {f} ...")
    # 10x's CDN refuses Python's default User-Agent (HTTP 403); send a generic one.
    req = urllib.request.Request(
        BASE + f, headers={"User-Agent": "Mozilla/5.0 (data download script)"}
    )
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(dst)
    print(f"  {dst.stat().st_size/1e6:.0f} MB")
if not (RAW / "spatial").exists():
    with tarfile.open(RAW / "spatial.tar.gz") as t:
        t.extractall(RAW)

import scanpy as sc

adata = sc.read_10x_h5(RAW / "filtered_feature_bc_matrix.h5")
adata.var_names_make_unique()
pos_file = next(
    p
    for p in [
        RAW / "spatial" / "tissue_positions_list.csv",
        RAW / "spatial" / "tissue_positions.csv",
    ]
    if p.exists()
)
hdr = 0 if pos_file.name == "tissue_positions.csv" else None
pos = pd.read_csv(pos_file, header=hdr)
pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
pos = pos.set_index("barcode").loc[adata.obs_names]
assert (pos.in_tissue == 1).all(), "filtered matrix should only hold in-tissue spots"
adata.obsm["spatial"] = pos[["pxl_col", "pxl_row"]].to_numpy(
    dtype=float
)  # (x, y) full-res px
adata.obs[["array_row", "array_col"]] = pos[["array_row", "array_col"]].to_numpy()

# MPP from the spot lattice: nearest-neighbour centre distance = 100 um
from scipy.spatial import cKDTree

d, _ = cKDTree(adata.obsm["spatial"]).query(adata.obsm["spatial"], k=2)
pitch_px = float(np.median(d[:, 1]))
mpp = 100.0 / pitch_px
print(
    f"spots: {adata.n_obs:,}  genes: {adata.n_vars:,}  median UMI/spot: {np.median(np.asarray(adata.X.sum(1)).ravel()):.0f}"
)
print(f"spot pitch = {pitch_px:.1f} px  ->  mpp = {mpp:.4f} um/px")

out_h5ad = PROJECT / "data" / "hest" / "st" / f"{SID}.h5ad"


# Old anndata cannot write pandas Arrow-backed strings: force plain object dtype.
def _plain(df):
    df.index = pd.Index(np.asarray(df.index).astype(object), dtype=object)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(
            df[c]
        ):
            df[c] = pd.Series(
                np.asarray(df[c]).astype(object), index=df.index, dtype=object
            )


_plain(adata.obs)
_plain(adata.var)
adata.write_h5ad(out_h5ad)
print("wrote", out_h5ad)

import pyvips

fixed = PROJECT / "data" / "hest" / "wsis_fixed"
fixed.mkdir(parents=True, exist_ok=True)
dst = fixed / f"{SID}.tiff"
if not dst.exists():
    img = pyvips.Image.new_from_file(str(RAW / "image.tif"), access="sequential")
    if img.bands > 3:
        img = img[0:3]
    print(
        f"image: {img.width} x {img.height}, bands={img.bands}; writing pyramidal TIFF ..."
    )
    img.tiffsave(
        str(dst),
        tile=True,
        tile_width=256,
        tile_height=256,
        pyramid=True,
        compression="jpeg",
        Q=90,
        bigtiff=True,
        xres=1000.0 / mpp,
        yres=1000.0 / mpp,
    )
link_dir = PROJECT / "data" / "wsi" / SID
link_dir.mkdir(parents=True, exist_ok=True)
link = link_dir / f"{SID}.tiff"
if not link.exists():
    link.symlink_to(dst.resolve())

from bioptimus.io.wsi.factory import WSI

r = WSI(str(dst))
print(
    f"reader check: mpp={r.mpp}, dims={r.props.DIMENSIONS}  (expected mpp ~ {mpp:.4f})"
)
xy = adata.obsm["spatial"]
print(
    f"spot x range {xy[:,0].min():.0f}-{xy[:,0].max():.0f}, y range {xy[:,1].min():.0f}-{xy[:,1].max():.0f}"
)

y = PROJECT / "config" / "slides.yaml"
if SID not in y.read_text():
    with open(y, "a") as fh:
        fh.write(
            f'\n  - id: {SID}\n    tissue: IDC\n    technology: Visium\n    note: "10x public demo, Visium fresh frozen breast cancer (not from HEST)"\n'
        )
    print("appended to slides.yaml")
print("DONE")
