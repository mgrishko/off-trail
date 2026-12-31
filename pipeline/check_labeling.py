"""Diagnostics and validation for manual QGIS labeling (train_polygons_pilot & test_cells_blind_150).

[RU] Диагностика и валидация ручной разметки QGIS
(train_polygons_pilot.gpkg и test_cells_blind_150.gpkg).
"""

from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from shapely.ops import unary_union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

PILOT_GPKG = QGIS_DIR / "train_polygons_pilot.gpkg"
TEST_GPKG = QGIS_DIR / "test_cells_blind_150.gpkg"
BLOCKS_GPKG = QGIS_DIR / "spatial_blocks_2km.gpkg"
PEAKS_GPKG = QGIS_DIR / "landmarks_peaks.gpkg"

EXPECTED_CLASS_FOR_SUBTYPE = {
    "pinus_mugo": 1,
    "alnus": 2,
    "spruce": 0,
    "meadow": 0,
    "blueberry": 0,
    "juniper": 0,
    "scree": 0,
    "shadow": 0,
    "other": 0,
}


def read_fids(gpkg_path: Path) -> list[int]:
    conn = sqlite3.connect(gpkg_path)
    try:
        cur = conn.cursor()
        tbl = cur.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features' LIMIT 1"
        ).fetchone()[0]
        return [int(r[0]) for r in cur.execute(f'SELECT fid FROM "{tbl}" ORDER BY fid').fetchall()]
    finally:
        conn.close()


def count_pixels(geom, buf_m: float, shape: tuple[int, int], transform) -> tuple[int, np.ndarray]:
    g = geom.buffer(buf_m) if buf_m != 0.0 else geom
    if g.is_empty:
        return 0, np.zeros(shape, dtype=bool)
    mask = ~geometry_mask([g], out_shape=shape, transform=transform, all_touched=False)
    return int(mask.sum()), mask


def main() -> None:
    polys = gpd.read_file(PILOT_GPKG)
    fids = read_fids(PILOT_GPKG)
    polys["fid"] = fids if len(fids) == len(polys) else np.arange(1, len(polys) + 1)

    blocks = gpd.read_file(BLOCKS_GPKG)
    peaks = gpd.read_file(PEAKS_GPKG)
    test_cells = gpd.read_file(TEST_GPKG)

    with rasterio.open(PROC_DIR / "chornohora_fabdem_30m.tif") as src:
        dem = src.read(1)
        transform = src.transform
        shape = dem.shape
        dem_crs = src.crs

    with rasterio.open(PROC_DIR / "chornohora_esa_frac_30m.tif") as src:
        esa_desc = list(src.descriptions)
        esa_tree = src.read(esa_desc.index("esa_frac_10") + 1)
        esa_shrub = src.read(esa_desc.index("esa_frac_20") + 1)
        esa_grass = src.read(esa_desc.index("esa_frac_30") + 1)

    derivs = np.load(PROC_DIR / "fabdem_derivatives.npz")
    slope_deg = derivs["slope_deg"]
    aspect_cos = derivs["aspect_cos"]

    print("=== 1. GENERAL CHECK OF train_polygons_pilot.gpkg ===")
    print(f"Total polygons: {len(polys)} | CRS: {polys.crs} (expected {dem_crs})")
    invalid_fids = polys.loc[~polys.geometry.is_valid, "fid"].tolist()
    empty_fids = polys.loc[polys.geometry.is_empty | polys.geometry.isna(), "fid"].tolist()
    print(f"Invalid geometries: {len(invalid_fids)} {invalid_fids if invalid_fids else ''}")
    print(f"Empty geometries:   {len(empty_fids)} {empty_fids if empty_fids else ''}")

    for col in ("class_id", "subtype", "imagery_source"):
        if col in polys.columns:
            bad = polys[polys[col].isna() | (polys[col].astype(str).str.strip() == "")]
            print(f"Empty {col:<14s}: {len(bad)}" + (f" -> fids={bad['fid'].tolist()}" if len(bad) else ""))

    # Check consistency between class_id and subtype
    # [RU] Проверка согласованности class_id и subtype
    mismatches = []
    for _, r in polys.iterrows():
        st = str(r.get("subtype", "") or "").strip()
        cid = r.get("class_id")
        if st in EXPECTED_CLASS_FOR_SUBTYPE and pd.notna(cid) and int(cid) != EXPECTED_CLASS_FOR_SUBTYPE[st]:
            mismatches.append((int(r["fid"]), int(cid), st, EXPECTED_CLASS_FOR_SUBTYPE[st]))
    print(f"class_id/subtype mismatches: {len(mismatches)}" + (f" -> {mismatches}" if mismatches else ""))

    # Check geometric overlaps between polygons
    # [RU] Проверка пересечений между полигонами
    overlaps = []
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            gi, gj = polys.geometry.iloc[i], polys.geometry.iloc[j]
            if gi is None or gj is None or not gi.intersects(gj):
                continue
            inter = gi.intersection(gj)
            if not inter.is_empty and inter.area > 1.0:
                overlaps.append(
                    (
                        int(polys["fid"].iloc[i]),
                        str(polys["subtype"].iloc[i]),
                        int(polys["fid"].iloc[j]),
                        str(polys["subtype"].iloc[j]),
                        round(float(inter.area), 1),
                    )
                )
    print(f"Polygon overlaps (> 1 m²): {len(overlaps)}")
    for o in overlaps:
        print(f"  fid={o[0]} ({o[1]}) <-> fid={o[2]} ({o[3]}): {o[4]} m²")

    # Masks for train/test spatial blocks and the subalpine belt
    # [RU] Маски train/test блоков и субальпики
    train_blocks = blocks[blocks["split"] == "train"].copy()
    test_blocks = blocks[blocks["split"] == "test"].copy()
    train_union = unary_union(train_blocks.geometry)
    test_union = unary_union(test_blocks.geometry)

    subalpine = dem >= 1200.0
    train_block_mask = np.zeros(shape, dtype=bool)
    for _, b in train_blocks.iterrows():
        train_block_mask[int(b.r0):int(b.r1), int(b.c0):int(b.c1)] = True
    valid_train_px = train_block_mask & subalpine

    records = []
    for _, row in polys.iterrows():
        geom = row.geometry
        area_ha = geom.area / 10000.0
        test_area = geom.intersection(test_union).area if geom.intersects(test_union) else 0.0
        train_ratio = (geom.intersection(train_union).area / geom.area) if geom.area > 0 else 0.0

        hit_blocks = train_blocks[train_blocks.intersects(geom)]
        if len(hit_blocks) > 0:
            inter_areas = hit_blocks.geometry.intersection(geom).area
            main_blk = hit_blocks.loc[inter_areas.idxmax()]
            blk_id = int(main_blk["block_id"])
            blk_macro = str(main_blk["macroslope"])
        else:
            blk_id = -1
            blk_macro = "outside"

        c = geom.centroid
        dists = peaks.geometry.distance(c)
        p_idx = dists.idxmin()
        p_name = peaks.loc[p_idx, "name"] if "name" in peaks.columns else str(p_idx)
        near_peak = f"{p_name} ({dists.loc[p_idx] / 1000:.1f}km)"

        px0, m0 = count_pixels(geom, 0.0, shape, transform)
        px15, m15 = count_pixels(geom, -15.0, shape, transform)
        px30, m30 = count_pixels(geom, -30.0, shape, transform)
        px0_val = int((m0 & valid_train_px).sum())
        px15_val = int((m15 & valid_train_px).sum())
        px30_val = int((m30 & valid_train_px).sum())

        if px0 > 0:
            h_min = float(dem[m0].min())
            h_mean = float(dem[m0].mean())
            h_max = float(dem[m0].max())
            sl_mean = float(slope_deg[m0].mean())
            north_mean = float(aspect_cos[m0].mean())
            tree_m = float(esa_tree[m0].mean())
            shrub_m = float(esa_shrub[m0].mean())
            grass_m = float(esa_grass[m0].mean())
        else:
            col_c, row_c = ~transform * (c.x, c.y)
            rc = int(np.clip(row_c, 0, shape[0] - 1))
            cc = int(np.clip(col_c, 0, shape[1] - 1))
            h_min = h_mean = h_max = float(dem[rc, cc])
            sl_mean = float(slope_deg[rc, cc])
            north_mean = float(aspect_cos[rc, cc])
            tree_m = float(esa_tree[rc, cc])
            shrub_m = float(esa_shrub[rc, cc])
            grass_m = float(esa_grass[rc, cc])

        records.append(
            {
                "fid": int(row["fid"]),
                "cls": row["class_id"],
                "subtype": str(row.get("subtype", "") or ""),
                "img": str(row.get("imagery_source", "") or ""),
                "ha": round(area_ha, 2),
                "px0": px0,
                "px15": px15_val,
                "px30": px30_val,
                "h_min": round(h_min),
                "h_med": round(h_mean),
                "h_max": round(h_max),
                "slp": round(sl_mean, 1),
                "asp": "N" if north_mean >= 0 else "S",
                "blk": blk_id,
                "macro": blk_macro,
                "tr%": round(train_ratio * 100, 1),
                "tst_m2": round(test_area, 1),
                "esaT": round(tree_m, 2),
                "esaS": round(shrub_m, 2),
                "esaG": round(grass_m, 2),
                "peak": near_peak,
                "notes": str(row.get("notes", "") or "")[:28],
            }
        )

    df = pd.DataFrame(records).sort_values("fid").reset_index(drop=True)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)

    print("\n=== 2. ALL POLYGONS TABLE ===")
    print(df.to_string(index=False))

    print("\n=== 3. LEAKAGE AND BOUNDARY CHECKS ===")
    tst_hits = df[df["tst_m2"] > 0]
    print(f"Intersections with red TEST blocks: {len(tst_hits)}")
    if len(tst_hits):
        print(tst_hits[["fid", "cls", "subtype", "tst_m2", "blk", "peak"]].to_string(index=False))

    out_train = df[df["tr%"] < 100.0]
    print(f"Not 100% inside green TRAIN blocks: {len(out_train)}")
    if len(out_train):
        print(out_train[["fid", "cls", "subtype", "ha", "h_med", "tr%", "px15", "blk", "peak"]].to_string(index=False))

    below_sub = df[df["h_min"] < 1200]
    print(f"Pixels below subalpine belt (h_min < 1200 m): {len(below_sub)}")
    if len(below_sub):
        print(below_sub[["fid", "cls", "subtype", "h_min", "h_med", "px0", "px15", "blk"]].to_string(index=False))

    tr_df = df[df["blk"] != -1].copy()
    z15 = tr_df[tr_df["px15"] == 0]
    z30 = tr_df[tr_df["px30"] == 0]
    print(f"Inside train with 0 px at -15 m: {len(z15)} -> fids={z15['fid'].tolist()} ({z15['subtype'].tolist()})")
    print(f"Inside train with 0 px at -30 m: {len(z30)} -> fids={z30['fid'].tolist()} ({z30['subtype'].tolist()})")

    print("\n=== 4. SUMMARY BY (class_id, subtype) INSIDE TRAIN BLOCKS ===")
    tr_df["px15_cap30"] = tr_df["px15"].clip(upper=30)
    tr_df["px30_cap30"] = tr_df["px30"].clip(upper=30)
    grp = (
        tr_df.groupby(["cls", "subtype"], dropna=False)
        .agg(
            polys=("fid", "count"),
            blks=("blk", "nunique"),
            ha=("ha", "sum"),
            px0=("px0", "sum"),
            px15=("px15", "sum"),
            px15_c30=("px15_cap30", "sum"),
            px30=("px30", "sum"),
            h_min=("h_min", "min"),
            h_med=("h_med", "median"),
            h_max=("h_max", "max"),
            asp_N=("asp", lambda s: int((s == "N").sum())),
            asp_S=("asp", lambda s: int((s == "S").sum())),
            blk_N=("macro", lambda s: int((s == "north").sum())),
            blk_S=("macro", lambda s: int((s == "south").sum())),
        )
        .reset_index()
    )
    print(grp.to_string(index=False))

    print("\n=== 5. SUMMARY BY class_id INSIDE TRAIN BLOCKS ===")
    grp_c = (
        tr_df.groupby("cls", dropna=False)
        .agg(
            polys=("fid", "count"),
            blks=("blk", "nunique"),
            px0=("px0", "sum"),
            px15=("px15", "sum"),
            px15_c30=("px15_cap30", "sum"),
            px30=("px30", "sum"),
            h_min=("h_min", "min"),
            h_max=("h_max", "max"),
            asp_N=("asp", lambda s: int((s == "N").sum())),
            asp_S=("asp", lambda s: int((s == "S").sum())),
            blk_N=("macro", lambda s: int((s == "north").sum())),
            blk_S=("macro", lambda s: int((s == "south").sum())),
        )
        .reset_index()
    )
    print(grp_c.to_string(index=False))
    print(f"Unique labeled train blocks: {tr_df['blk'].nunique()} of {len(train_blocks)}")

    print("\n=== 6. ELEVATION DISTRIBUTION BY SUBTYPE (h_med, inside train) ===")
    bins = [0, 1200, 1400, 1500, 1600, 1700, 1800, 2200]
    labels = ["<1200", "1200-1400", "1400-1500", "1500-1600", "1600-1700", "1700-1800", ">=1800"]
    tr_df["h_bin"] = pd.cut(tr_df["h_med"], bins=bins, labels=labels, right=False)
    print(pd.crosstab(tr_df["subtype"], tr_df["h_bin"]))

    print("\n=== 7. PROGRESS OF test_cells_blind_150.gpkg (WITHOUT READING STRATA KEY) ===")
    filled = test_cells[test_cells["zherep_hits_0_to_9"] >= 0]
    print(f"Labeled cells: {len(filled)} / {len(test_cells)}")
    if len(filled):
        pos = (filled["zherep_hits_0_to_9"] >= 5).sum()
        neg = (filled["zherep_hits_0_to_9"] < 5).sum()
        mixed = ((filled["zherep_hits_0_to_9"] >= 1) & (filled["zherep_hits_0_to_9"] <= 8)).sum()
        print(f"  >=5/9 (pos): {pos} | <5/9 (neg): {neg} | mixed (1..8): {mixed}")
        miss_st = (filled["subtype_note"].isna() | (filled["subtype_note"].astype(str).str.strip() == "")).sum()
        miss_img = (filled["imagery_source"].isna() | (filled["imagery_source"].astype(str).str.strip() == "")).sum()
        print(f"  Missing subtype_note: {miss_st} | missing imagery_source: {miss_img}")
        unfilled_ids = sorted(int(x) for x in test_cells.loc[test_cells["zherep_hits_0_to_9"] < 0, "pt_id"].tolist())
        if unfilled_ids:
            print(f"  Unfilled count: {len(unfilled_ids)} (first 10 pt_ids: {unfilled_ids[:10]})")
        suspect = filled[
            ((filled["zherep_hits_0_to_9"] >= 5) & (~filled["subtype_note"].isin(["pinus_mugo", "alnus", "mixed", ""])))
            | ((filled["zherep_hits_0_to_9"] < 5) & (filled["subtype_note"] == "pinus_mugo"))
        ]
        if len(suspect):
            print(
                "  Suspect hits/subtype_note rows: "
                + ", ".join(
                    f"pt_id={int(r['pt_id'])} (hits={int(r['zherep_hits_0_to_9'])}, note={r['subtype_note']})"
                    for _, r in suspect.iterrows()
                )
            )

    print("\n=== 8. REVISION PART A READINESS CHECKLIST (TRAIN POLYGONS) ===")
    usable = tr_df[tr_df["px15"] > 0].copy()
    pm_all = usable[usable["subtype"] == "pinus_mugo"]
    pm_low = pm_all[pm_all["h_med"] < 1500]
    sp_all = usable[(usable["subtype"] == "spruce") & (usable["h_med"] >= 1200) & (usable["h_med"] <= 1600)]
    sp_low = sp_all[sp_all["h_med"] < 1480]
    sp_north = sp_all[sp_all["asp"] == "N"]
    hi_neg = usable[(usable["cls"] == 0) & (usable["h_med"] >= 1500) & (usable["h_med"] <= 1900)]
    hi_mead = hi_neg[hi_neg["subtype"].isin(["meadow", "blueberry"])]
    hi_scree = hi_neg[hi_neg["subtype"] == "scree"]
    hi_shadow = hi_neg[hi_neg["subtype"] == "shadow"]
    alnus_all = usable[usable["cls"] == 2]

    checks = [
        ("pinus_mugo total (target 60–80)", len(pm_all), ">= 60", len(pm_all) >= 60),
        ("pinus_mugo cold couloirs <1500 m (target 3–5)", len(pm_low), ">= 3", len(pm_low) >= 3),
        ("spruce 1200–1600 m total (target >= 12)", len(sp_all), ">= 12", len(sp_all) >= 12),
        ("  - spruce lower 1200–1480 m (target >= 8)", len(sp_low), ">= 8", len(sp_low) >= 8),
        ("  - spruce north-facing asp=N (target >= 6)", len(sp_north), ">= 6", len(sp_north) >= 6),
        (
            f"high meadow/blueberry 1500–1900 m (N={int((hi_mead['asp']=='N').sum())}, S={int((hi_mead['asp']=='S').sum())})",
            len(hi_mead),
            ">= 6 (N>=3, S>=3)",
            len(hi_mead) >= 6 and (hi_mead["asp"] == "N").sum() >= 3 and (hi_mead["asp"] == "S").sum() >= 3,
        ),
        ("high scree 1500–1900 m (target >= 5)", len(hi_scree), ">= 5", len(hi_scree) >= 5),
        ("high shadow 1500–1900 m verified on Esri (target >= 3)", len(hi_shadow), ">= 3", len(hi_shadow) >= 3),
        ("alnus (class_id=2, record decision)", len(alnus_all), "checked", True),
        ("blind test cells filled (target 150)", len(filled), "== 150", len(filled) == 150),
    ]
    for label, val, goal, ok in checks:
        tag = "PASS" if ok else "NEED"
        print(f"  [{tag}] {label:<56s}: {val:3d}  (target {goal})")


if __name__ == "__main__":
    main()
