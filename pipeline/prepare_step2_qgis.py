from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import geopandas as gpd
from scipy.ndimage import binary_dilation
from shapely.geometry import box, Point

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR.mkdir(parents=True, exist_ok=True)
QGIS_DIR.mkdir(parents=True, exist_ok=True)

# Crop empty western strip (E < 300000, UTM zone 34N)
# [RU] Отрезаем пустую западную полосу (E < 300000, зона UTM 34N)
COL_OFFSET = 200
# 5 * 30 m = 150 m buffer around train blocks and min spacing between test points
# [RU] 5 * 30 м = 150 м буфер вокруг train-блоков и мин. шаг между тест-точками
BUFFER_PX = 5

RAW_FILES = {
    "s2": RAW_DIR / "chornohora_s2_30m.tif",
    "dem": RAW_DIR / "chornohora_fabdem_30m.tif",
    "esa": RAW_DIR / "chornohora_esa_frac_30m.tif",
}
CLEAN_FILES = {k: PROC_DIR / p.name for k, p in RAW_FILES.items()}


def cleanup_legacy_files() -> None:
    legacy = [
        RAW_DIR / "fabdem_derivatives.npz",
        QGIS_DIR / "grid_30m_subalpine.gpkg",
        QGIS_DIR / "test_cells_150.gpkg",
    ]
    for path in legacy:
        if path.exists():
            path.unlink()
            print(f"[CLEANUP] Removed legacy file: {path.name}")


def crop_and_validate() -> None:
    profiles = {}
    for key, src_path in RAW_FILES.items():
        if not src_path.exists():
            raise FileNotFoundError(f"File not found: {src_path}")
        dst_path = CLEAN_FILES[key]

        with rasterio.open(src_path) as src:
            win = Window(col_off=COL_OFFSET, row_off=0, width=src.width - COL_OFFSET, height=src.height)
            data = src.read(window=win)
            transform = src.window_transform(win)
            profile = src.profile.copy()
            profile.update(width=win.width, height=win.height, transform=transform, compress="deflate")

            with rasterio.open(dst_path, "w", **profile) as dst:
                dst.write(data)
                for i, desc in enumerate(src.descriptions, 1):
                    if desc:
                        dst.set_band_description(i, desc)

            nan_pct = np.isnan(data).mean() * 100
            profiles[key] = (src.crs.to_string(), win.width, win.height, transform)
            print(
                f"[{key.upper()}] {dst_path.name}: shape={data.shape}, "
                f"X_MIN={transform.c:.0f}, Y_MAX={transform.f:.0f}, NaN={nan_pct:.4f}%"
            )
            assert nan_pct == 0.0, f"NaN values detected in {key} after cropping!"

    assert profiles["s2"] == profiles["dem"] == profiles["esa"], "Cropped raster grids do not match!"
    print("[OK] All 3 rasters are perfectly aligned (1133x833, EPSG:32635, 0% NaN).")


def compute_terrain_derivatives(dem: np.ndarray, cellsize: float = 30.0) -> dict[str, np.ndarray]:
    """Compute FABDEM derivatives: Horn slope magnitude, compass aspect (sin/cos), cos(i), and slope_max.

    [RU] Производные FABDEM: модуль уклона, компасный азимут (sin/cos), cos(i) и slope_max по Хорну.
    """
    p = np.pad(dem, 1, mode="edge")
    z1, z2, z3 = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    z4, z5, z6 = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    z7, z8, z9 = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]

    # dz_dx > 0 when elevation rises eastward; dz_dy > 0 when rising southward (row increases downward)
    # [RU] dz_dx > 0 при росте на восток; dz_dy > 0 при росте на юг (row растёт вниз)
    dz_dx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8.0 * cellsize)
    dz_dy = ((z7 + 2 * z8 + z9) - (z1 + 2 * z2 + z3)) / (8.0 * cellsize)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)

    # Downslope compass aspect (0=N, pi/2=E, pi=S, -pi/2=W)
    # [RU] Компасный азимут падения склона (0=С, pi/2=В, pi=Ю, -pi/2=З)
    aspect_rad = np.arctan2(-dz_dx, dz_dy)
    aspect_sin = np.sin(aspect_rad)
    aspect_cos = np.cos(aspect_rad)

    # Slope illumination for summer Sentinel-2 overpass (azimuth ~150°, zenith ~28°)
    # [RU] Освещённость склона на летнее прохождение Sentinel-2 (азимут ~150°, зенит ~28°)
    zenith = np.radians(28.0)
    azimuth = np.radians(150.0)
    cos_i = np.clip(
        np.cos(zenith) * np.cos(slope_rad)
        + np.sin(zenith) * np.sin(slope_rad) * np.cos(azimuth - aspect_rad),
        0.0,
        1.0,
    )

    # Unsmoothed maximum local slope to 8 neighbors (barrier mask > 35° for router)
    # [RU] Несглаженный максимальный уклон к 8 соседям (маска барьеров > 35° для роутера)
    dists = [
        cellsize * np.sqrt(2), cellsize, cellsize * np.sqrt(2),
        cellsize, cellsize,
        cellsize * np.sqrt(2), cellsize, cellsize * np.sqrt(2),
    ]
    neighbors = [z1, z2, z3, z4, z6, z7, z8, z9]
    max_grad = np.zeros_like(dem, dtype=np.float32)
    for nb, d in zip(neighbors, dists):
        max_grad = np.maximum(max_grad, np.abs(nb - z5) / d)
    slope_max_deg = np.degrees(np.arctan(max_grad))

    return {
        "slope_deg": slope_deg.astype(np.float32),
        "aspect_sin": aspect_sin.astype(np.float32),
        "aspect_cos": aspect_cos.astype(np.float32),
        "cos_i": cos_i.astype(np.float32),
        "slope_max_deg": slope_max_deg.astype(np.float32),
    }


def run_diagnostics() -> None:
    """Check Sentinel-2 autumn phenology and protected.gpkg polygon integrity.

    [RU] Проверка осенней фенологии Sentinel-2 и целостности полигонов protected.gpkg.
    """
    with rasterio.open(CLEAN_FILES["s2"]) as s2, \
         rasterio.open(CLEAN_FILES["dem"]) as dm, \
         rasterio.open(CLEAN_FILES["esa"]) as es:
        s2_desc = list(s2.descriptions)
        es_desc = list(es.descriptions)
        ndvi_sum = s2.read(s2_desc.index("NDVI_sum_mean") + 1)
        ndvi_aut = s2.read(s2_desc.index("NDVI_aut_mean") + 1)
        dem = dm.read(1)
        esa_tree = es.read(es_desc.index("esa_frac_10") + 1)
        esa_grass = es.read(es_desc.index("esa_frac_30") + 1)

    high_grass = (dem >= 1500.0) & (esa_grass >= 0.8)
    high_tree = (dem >= 1500.0) & (esa_tree >= 0.8)
    print("\n=== AUTUMN DELTA DIAGNOSTICS (NDVI_aut - NDVI_sum) AT h >= 1500 m ===")
    print(
        f"  Subalpine meadows (ESA Grass >= 0.8): summer p50={np.median(ndvi_sum[high_grass]):.3f}, "
        f"autumn p50={np.median(ndvi_aut[high_grass]):.3f}, "
        f"delta={np.median((ndvi_aut - ndvi_sum)[high_grass]):+.3f}"
    )
    print(
        f"  Forest/dwarf pine (ESA Tree >= 0.8): summer p50={np.median(ndvi_sum[high_tree]):.3f}, "
        f"autumn p50={np.median(ndvi_aut[high_tree]):.3f}, "
        f"delta={np.median((ndvi_aut - ndvi_sum)[high_tree]):+.3f}"
    )
    print(f"  Share of pixels with NDVI_aut == 1.0: {(ndvi_aut >= 0.9999).mean() * 100:.4f}%")

    prot_path = RAW_DIR / "osm" / "protected.gpkg"
    if prot_path.exists():
        prot = gpd.read_file(prot_path)
        polys = prot[prot.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        print(f"=== PROTECTED.GPKG DIAGNOSTICS: polygons={len(polys)}, area={polys.area.sum() / 1e6:.1f} km² ===\n")


def build_qgis_layers(derivs: dict[str, np.ndarray], seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    with rasterio.open(CLEAN_FILES["dem"]) as src:
        dem = src.read(1)
        transform = src.transform
        crs = src.crs
        rows, cols = dem.shape

    with rasterio.open(CLEAN_FILES["esa"]) as src:
        es_desc = list(src.descriptions)
        esa_tree = src.read(es_desc.index("esa_frac_10") + 1)

    subalpine = dem >= 1200.0
    block_size_px = 67  # ~2010 m (2x2 km block) | [RU] ~2010 м (блок 2x2 км)

    blocks = []
    block_id = 0
    for r0 in range(0, rows, block_size_px):
        for c0 in range(0, cols, block_size_px):
            r1 = min(r0 + block_size_px, rows)
            c1 = min(c0 + block_size_px, cols)
            sub_mask = subalpine[r0:r1, c0:c1]
            if sub_mask.mean() < 0.15:
                continue

            x_left, y_top = transform * (c0, r0)
            x_right, y_bottom = transform * (c1, r1)
            mean_elev = float(dem[r0:r1, c0:c1][sub_mask].mean())
            mean_northness = float(derivs["aspect_cos"][r0:r1, c0:c1][sub_mask].mean())
            blocks.append({
                "block_id": block_id,
                "r0": r0, "r1": r1, "c0": c0, "c1": c1,
                "mean_elev": mean_elev,
                "macroslope": "north" if mean_northness >= 0 else "south",
                "geometry": box(x_left, y_bottom, x_right, y_top),
            })
            block_id += 1

    # Stratified split of blocks by macroslope and elevation into Train (75%) and Test (25%)
    # [RU] Стратифицированное деление блоков по макросклону и высоте на Train (75%) и Test (25%)
    blocks_gdf = gpd.GeoDataFrame(blocks, crs=crs)
    blocks_gdf = blocks_gdf.sort_values(["macroslope", "mean_elev"]).reset_index(drop=True)
    splits = np.array(["train"] * len(blocks_gdf), dtype=object)
    for _, grp in blocks_gdf.groupby("macroslope"):
        idxs = grp.index.to_numpy()
        for i in range(0, len(idxs), 4):
            chunk = idxs[i:min(i + 4, len(idxs))]
            test_idx = rng.choice(chunk, size=1, replace=False)
            splits[test_idx] = "test"
    blocks_gdf["split"] = splits
    blocks_gdf.to_file(QGIS_DIR / "spatial_blocks_2km.gpkg", driver="GPKG")

    # Train and test block masks
    # [RU] Маски train-блоков и test-блоков
    train_blocks_mask = np.zeros_like(subalpine, dtype=bool)
    test_blocks_mask = np.zeros_like(subalpine, dtype=bool)
    for _, b in blocks_gdf.iterrows():
        if b["split"] == "train":
            train_blocks_mask[int(b.r0):int(b.r1), int(b.c0):int(b.c1)] = True
        else:
            test_blocks_mask[int(b.r0):int(b.r1), int(b.c0):int(b.c1)] = True

    train_subalpine = train_blocks_mask & subalpine

    # 30x30 m grid strictly inside train blocks (to check polygon sizes in QGIS)
    # [RU] Сетка 30x30 м только внутри train-блоков (для контроля размера полигонов в QGIS)
    print("Generating 30 m grid for train blocks...")
    tr_r, tr_c = np.where(train_subalpine)
    xs = transform.c + tr_c * transform.a
    ys = transform.f + tr_r * transform.e
    grid_polys = [box(x, y + transform.e, x + transform.a, y) for x, y in zip(xs, ys)]
    gpd.GeoDataFrame({"row": tr_r, "col": tr_c}, geometry=grid_polys, crs=crs).to_file(
        QGIS_DIR / "grid_30m_train.gpkg", driver="GPKG"
    )

    # 150 m (5-pixel) buffer around all train blocks to prevent spatial leakage
    # [RU] Буфер 150 м (5 пикселей) вокруг всех train-блоков — защита от пространственной утечки
    struct_size = 2 * BUFFER_PX + 1
    train_buffer = binary_dilation(train_blocks_mask, structure=np.ones((struct_size, struct_size), dtype=bool))
    safe_test_mask = test_blocks_mask & subalpine & (~train_buffer)

    # 3 mutually exclusive and exhaustive strata (without using Sentinel-2)
    # [RU] 3 взаимоисключающие и полные страты (без участия Sentinel-2)
    strata_defs = [
        ("high_tree_1500", (dem >= 1500.0) & (esa_tree >= 0.3), 80),
        ("high_open_1500", (dem >= 1500.0) & (esa_tree < 0.3), 40),
        ("lower_subalpine", dem < 1500.0, 30),
    ]
    assert sum((safe_test_mask & cond).sum() for _, cond, _ in strata_defs) == safe_test_mask.sum()

    # Minimum 150 m spacing between any two test cells
    # [RU] >= 150 м между любыми двумя тестовыми ячейками
    min_dist_sq = BUFFER_PX ** 2
    chosen_coords: list[tuple[int, int]] = []
    records = []

    print("=== BUILDING TEST SAMPLE (150 m buffer from train + spacing >= 150 m) ===")
    for st_name, cond, target_n in strata_defs:
        st_safe_mask = safe_test_mask & cond
        n_safe = int(st_safe_mask.sum())
        n_subalpine_domain = int((subalpine & cond).sum())

        rr, cc = np.where(st_safe_mask)
        order = rng.permutation(n_safe)

        selected = []
        for idx in order:
            r, c = int(rr[idx]), int(cc[idx])
            if all((r - pr) ** 2 + (c - pc) ** 2 >= min_dist_sq for pr, pc in chosen_coords):
                selected.append((r, c))
                chosen_coords.append((r, c))
                if len(selected) == target_n:
                    break

        if len(selected) < target_n:
            print(f"  [WARN] Stratum {st_name}: only {len(selected)} of {target_n} cells sampled!")

        # Olofsson et al. (2014) weight for unbiased estimation across the subalpine domain
        # [RU] Вес по Olofsson et al. (2014) для несмещённой оценки по всему субальпийскому домену
        weight_domain = n_subalpine_domain / len(selected)
        weight_safe_test = n_safe / len(selected)
        print(
            f"  Stratum {st_name:16s}: safe_test={n_safe:5d}, full_subalpine={n_subalpine_domain:6d}, "
            f"selected={len(selected):2d}, domain_weight={weight_domain:.1f}"
        )
        for r, c in selected:
            records.append((r, c, st_name, n_safe, n_subalpine_domain, float(weight_domain), float(weight_safe_test)))

    # Shuffle ALL 150 records before assigning pt_id (guarantees blind labeling in QGIS)
    # [RU] Перемешиваем ВСЕ 150 записей ДО присвоения pt_id (гарантия полной слепоты в QGIS)
    perm = rng.permutation(len(records))
    blind_cells, key_rows, sub_pts = [], [], []

    for new_pt_id, rec_idx in enumerate(perm):
        r, c, st_name, n_safe, n_dom, w_dom, w_safe = records[rec_idx]
        xl, yt = transform * (c, r)
        xr, yb = transform * (c + 1, r + 1)

        blind_cells.append({
            "pt_id": int(new_pt_id),
            "zherep_hits_0_to_9": -1,  # Fill blindly in QGIS (0..9) | [RU] Заполнять вслепую в QGIS (0..9)
            "subtype_note": "",        # pinus_mugo / alnus / spruce / meadow / mixed
            "imagery_source": "",      # e.g. Google_2024 or Esri | [RU] напр. Google_2024 или Esri
            "geometry": box(xl, yb, xr, yt),
        })
        key_rows.append({
            "pt_id": int(new_pt_id),
            "row": r, "col": c,
            "stratum": st_name,
            "safe_test_px": n_safe,
            "subalpine_total_px": n_dom,
            "stratum_weight": w_dom,
            "stratum_weight_test": w_safe,
        })
        for dx in (5.0, 15.0, 25.0):
            for dy in (5.0, 15.0, 25.0):
                sub_pts.append({"pt_id": int(new_pt_id), "geometry": Point(xl + dx, yt - dy)})

    gpd.GeoDataFrame(blind_cells, crs=crs).to_file(QGIS_DIR / "test_cells_blind_150.gpkg", driver="GPKG")
    gpd.GeoDataFrame(sub_pts, crs=crs).to_file(QGIS_DIR / "test_subgrid_3x3.gpkg", driver="GPKG")
    pd.DataFrame(key_rows).to_csv(QGIS_DIR / "test_cells_strata_key.csv", index=False)

    print(
        f"[OK] Blocks train={(splits == 'train').sum()}, test={(splits == 'test').sum()}. "
        f"Saved {len(blind_cells)} blind cells with 150 m buffer and randomized pt_id 0..{len(blind_cells) - 1}."
    )


if __name__ == "__main__":
    cleanup_legacy_files()
    crop_and_validate()
    with rasterio.open(CLEAN_FILES["dem"]) as src:
        derivs = compute_terrain_derivatives(src.read(1))
        np.savez_compressed(PROC_DIR / "fabdem_derivatives.npz", **derivs)
    print(f"[OK] Terrain derivatives saved to {PROC_DIR / 'fabdem_derivatives.npz'}")
    run_diagnostics()
    build_qgis_layers(derivs)
