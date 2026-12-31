"""Generate isolated blind OOD test sample (50 cells, 3x3 subgrid) in Marmarosy/Chyvchyny.

Writes strictly inside data/qgis/south25/ — NEVER modifies any top-level data/qgis/* Chornohora file.
Enforces >= 150 m (5 px) buffer south of Chornohora (row >= 838) and >= 150 m spacing between cells.
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Point, box

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from pipeline.core.geo import CHORNOHORA_GRID, SOUTH25_GRID
from pipeline.core.paths import SOUTH25_PATHS

NORTH_ROWS = CHORNOHORA_GRID.height  # 833
BUFFER_PX = 5  # 150 m buffer south of Chornohora & min cell-to-cell distance
OOD_START_ROW = NORTH_ROWS + BUFFER_PX  # 838
BLOCK_SIZE_PX = 67  # ~2010 m (2x2 km)
BLOCK_ID_OFFSET = 1000
SEED = 42


def main() -> None:
    out_dir = SOUTH25_PATHS.ood_qgis_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    with rasterio.open(SOUTH25_PATHS.dem_tif) as src:
        dem = src.read(1).astype(np.float32)
        transform = src.transform
        crs = src.crs
        rows, cols = dem.shape

    assert (rows, cols) == SOUTH25_GRID.shape
    with rasterio.open(SOUTH25_PATHS.esa_tif) as src:
        es_desc = list(src.descriptions)
        esa_tree = src.read(es_desc.index("esa_frac_10") + 1).astype(np.float32)

    with np.load(SOUTH25_PATHS.fabdem_npz, allow_pickle=False) as derivs:
        aspect_cos = derivs["aspect_cos"].astype(np.float32)

    subalpine = dem >= SOUTH25_GRID.subalpine_min_m
    ood_domain_mask = np.zeros((rows, cols), dtype=bool)
    ood_domain_mask[OOD_START_ROW:, :] = True
    ood_subalpine = subalpine & ood_domain_mask

    # 1. Build 2x2 km spatial OOD blocks strictly starting at row >= 838 (block_id >= 1000)
    blocks = []
    block_id = BLOCK_ID_OFFSET
    ood_blocks_mask = np.zeros((rows, cols), dtype=bool)
    for r0 in range(OOD_START_ROW, rows, BLOCK_SIZE_PX):
        for c0 in range(0, cols, BLOCK_SIZE_PX):
            r1 = min(r0 + BLOCK_SIZE_PX, rows)
            c1 = min(c0 + BLOCK_SIZE_PX, cols)
            sub_mask = subalpine[r0:r1, c0:c1]
            if sub_mask.mean() < 0.15:
                continue

            x_left, y_top = transform * (c0, r0)
            x_right, y_bottom = transform * (c1, r1)
            mean_elev = float(dem[r0:r1, c0:c1][sub_mask].mean())
            mean_northness = float(aspect_cos[r0:r1, c0:c1][sub_mask].mean())
            blocks.append(
                {
                    "block_id": block_id,
                    "r0": r0,
                    "r1": r1,
                    "c0": c0,
                    "c1": c1,
                    "mean_elev": mean_elev,
                    "macroslope": "north" if mean_northness >= 0 else "south",
                    "split": "ood_test",
                    "geometry": box(x_left, y_bottom, x_right, y_top),
                }
            )
            ood_blocks_mask[r0:r1, c0:c1] = True
            block_id += 1

    blocks_gdf = gpd.GeoDataFrame(blocks, crs=crs)
    blocks_path = out_dir / "ood_spatial_blocks_2km.gpkg"
    blocks_gdf.to_file(blocks_path, driver="GPKG")

    # 2. Stratified random sampling of 50 blind OOD cells (identical 3 strata, no S2 leakage)
    safe_ood_mask = ood_blocks_mask & ood_subalpine
    strata_defs = [
        ("high_tree_1500", (dem >= 1500.0) & (esa_tree >= 0.3), 25),
        ("high_open_1500", (dem >= 1500.0) & (esa_tree < 0.3), 15),
        ("lower_subalpine", dem < 1500.0, 10),
    ]
    assert sum((safe_ood_mask & cond).sum() for _, cond, _ in strata_defs) == safe_ood_mask.sum()

    min_dist_sq = BUFFER_PX ** 2
    chosen_coords: list[tuple[int, int]] = []
    records = []

    print("=== BUILDING MARMAROSY/CHYVCHYNY OOD BLIND TEST SAMPLE (50 cells, row >= 838) ===")
    for st_name, cond, target_n in strata_defs:
        st_safe = safe_ood_mask & cond
        n_safe = int(st_safe.sum())
        n_dom = int((ood_subalpine & cond).sum())

        rr, cc = np.where(st_safe)
        order = rng.permutation(n_safe)

        selected = []
        for idx in order:
            r, c = int(rr[idx]), int(cc[idx])
            if all((r - pr) ** 2 + (c - pc) ** 2 >= min_dist_sq for pr, pc in chosen_coords):
                selected.append((r, c))
                chosen_coords.append((r, c))
                if len(selected) == target_n:
                    break

        assert len(selected) == target_n, f"Stratum {st_name}: selected {len(selected)} < {target_n}"
        w_dom = n_dom / len(selected)
        w_safe = n_safe / len(selected)
        print(
            f"  Stratum {st_name:16s}: safe_ood={n_safe:6d}, ood_subalpine={n_dom:6d}, "
            f"selected={len(selected):2d}, olofsson_weight={w_dom:.1f}"
        )
        for r, c in selected:
            records.append((r, c, st_name, n_safe, n_dom, float(w_dom), float(w_safe)))

    perm = rng.permutation(len(records))
    blind_cells, key_rows, sub_pts = [], [], []
    for new_pt_id, rec_idx in enumerate(perm):
        r, c, st_name, n_safe, n_dom, w_dom, w_safe = records[rec_idx]
        xl, yt = transform * (c, r)
        xr, yb = transform * (c + 1, r + 1)

        blind_cells.append(
            {
                "pt_id": int(new_pt_id),
                "zherep_hits_0_to_9": -1,
                "subtype_note": "",
                "imagery_source": "",
                "geometry": box(xl, yb, xr, yt),
            }
        )
        key_rows.append(
            {
                "pt_id": int(new_pt_id),
                "row": r,
                "col": c,
                "stratum": st_name,
                "safe_ood_px": n_safe,
                "ood_subalpine_total_px": n_dom,
                "stratum_weight": w_dom,
                "stratum_weight_ood": w_safe,
            }
        )
        for dx in (5.0, 15.0, 25.0):
            for dy in (5.0, 15.0, 25.0):
                sub_pts.append({"pt_id": int(new_pt_id), "geometry": Point(xl + dx, yt - dy)})

    gpd.GeoDataFrame(blind_cells, crs=crs).to_file(out_dir / "ood_cells_blind_50.gpkg", driver="GPKG")
    gpd.GeoDataFrame(sub_pts, crs=crs).to_file(out_dir / "ood_subgrid_3x3.gpkg", driver="GPKG")
    pd.DataFrame(key_rows).to_csv(out_dir / "ood_cells_strata_key.csv", index=False)

    print(
        f"[OK] Saved {len(blocks_gdf)} OOD blocks -> {blocks_path.name} and "
        f"{len(blind_cells)} blind cells -> {out_dir}"
    )


if __name__ == "__main__":
    main()
