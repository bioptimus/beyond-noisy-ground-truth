"""Upsample slides whose native resolution is coarser than M-Optimus's 0.5 um/px.

The Bioptimus tile extractor only downsamples, so slides scanned at > 0.5 um/px
(HEST PRAD patient 1: 0.57 and 0.69 um/px) are refused. For each such slide in
the config, write data/hest/wsis_fixed/{sid}.tiff resampled (Lanczos) to exactly
0.5 um/px, plus {sid}_coord_scale.json with the factor that maps the h5ad spot
coordinates (original pixels) onto the new image.

Usage: python fix_upsample_mpp.py slides_prad.yaml
"""
import sys, json
from pathlib import Path
import yaml, pyvips
from bioptimus.io.wsi.factory import WSI

PROJECT = Path(__file__).resolve().parent
HEST = PROJECT / "data" / "hest"; FIXED = HEST / "wsis_fixed"; FIXED.mkdir(parents=True, exist_ok=True)
TARGET = 0.5
cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else PROJECT / "slides_prad.yaml"))
for s in cfg["samples"]:
    sid = s["id"]
    src = next((HEST / "wsis").glob(f"{sid}.*"))
    mpp = float(WSI(str(src)).mpp)
    if mpp <= TARGET:
        continue
    dst = FIXED / f"{sid}.tiff"; meta = FIXED / f"{sid}_coord_scale.json"
    scale = mpp / TARGET
    if not (dst.exists() and meta.exists()):
        img = pyvips.Image.new_from_file(str(src))
        if img.bands > 3:
            img = img[0:3]
        out = img.resize(scale, kernel="lanczos3")
        print(f"[{sid}] {mpp:.4f} um/px -> {TARGET} (x{scale:.4f}): {img.width}x{img.height} -> {out.width}x{out.height}")
        out.tiffsave(str(dst), tile=True, tile_width=256, tile_height=256, pyramid=True,
                     compression="jpeg", Q=90, bigtiff=True, xres=1000.0 / TARGET, yres=1000.0 / TARGET)
        meta.write_text(json.dumps({"coord_scale": scale, "native_mpp": mpp, "target_mpp": TARGET}))
    r = WSI(str(dst))
    print(f"[{sid}] check: reader mpp={float(r.mpp):.4f}, dims={r.props.DIMENSIONS}, coord_scale={scale:.4f}")
print("DONE")
