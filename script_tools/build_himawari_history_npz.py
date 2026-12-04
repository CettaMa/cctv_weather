"""Build a compact compressed NPZ archive of historical Bandung Himawari-9 tbb_13 frames."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from weather.himawari import service


def main() -> None:
    _, files = service._discover_netcdf_files()
    if not files:
        raise SystemExit("No NetCDF files found.")

    frames = []
    origin_keys = []
    lats_out = lons_out = None

    for idx, nc_path in enumerate(files):
        lats, lons, arr = service._read_single_nc_tbb13(nc_path)
        if lats_out is None:
            lats_out = lats
            lons_out = lons
        frames.append(arr.astype(np.float16))
        origin_keys.append(service._extract_origin_key(nc_path) or nc_path.stem)
        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1}/{len(files)} files...")

    out_path = service.DATA_DIR / "historical_bandung_tbb13.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        tbb_13=np.stack(frames, axis=0),
        origin_keys=np.asarray(origin_keys),
        lats=lats_out,
        lons=lons_out,
    )
    print(f"Saved {len(frames)} frames to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
