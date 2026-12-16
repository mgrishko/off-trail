"""Менеджер слепой разметки test_cells_blind_150.gpkg: статус, слепок round1 и расчёт каппы Коэна.

СТРОГОЕ ПРАВИЛО ЗАЩИТЫ ОТ УТЕЧЕК:
Этот скрипт НИКОГДА не читает data/qgis/test_cells_strata_key.csv и растры Sentinel-2 / ESA.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QGIS_DIR = PROJECT_ROOT / "data" / "qgis"

TEST_GPKG = QGIS_DIR / "test_cells_blind_150.gpkg"
SUBGRID_GPKG = QGIS_DIR / "test_subgrid_3x3.gpkg"

ROUND1_CSV = QGIS_DIR / "blind_round1_snapshot.csv"
ROUND2_CELLS_GPKG = QGIS_DIR / "test_cells_kappa30_round2.gpkg"
ROUND2_SUBGRID_GPKG = QGIS_DIR / "test_subgrid_kappa30_round2.gpkg"
KAPPA_KEY_CSV = QGIS_DIR / "kappa30_blind_key.csv"


def cmd_status() -> None:
    gdf = gpd.read_file(TEST_GPKG).sort_values("pt_id").reset_index(drop=True)
    filled = gdf[gdf["zherep_hits_0_to_9"] >= 0]
    first40 = gdf[gdf["pt_id"] < 40]
    filled40 = first40[first40["zherep_hits_0_to_9"] >= 0]

    print("=== СТАТУС СЛЕПОЙ РАЗМЕТКИ test_cells_blind_150.gpkg ===")
    print(f"Всего заполнено:       {len(filled)} / {len(gdf)}")
    print(f"Первые 40 (pt_id 0..39): {len(filled40)} / 40")

    if len(filled) == 0:
        print("Пока ни одна ячейка не размечена (все zherep_hits_0_to_9 == -1).")
        return

    invalid_hits = filled[~filled["zherep_hits_0_to_9"].between(0, 9)]
    miss_sub = filled[filled["subtype_note"].isna() | (filled["subtype_note"].astype(str).str.strip() == "")]
    miss_img = filled[filled["imagery_source"].isna() | (filled["imagery_source"].astype(str).str.strip() == "")]

    pos = int((filled["zherep_hits_0_to_9"] >= 5).sum())
    neg = int((filled["zherep_hits_0_to_9"] < 5).sum())
    mixed = int(filled["zherep_hits_0_to_9"].between(1, 8).sum())

    print(f"  Положительные (>=5/9): {pos} ({pos / len(filled):.1%}) | Отрицательные (0..4/9): {neg}")
    print(f"  Смешанные (1..8/9):    {mixed} ({mixed / len(filled):.1%})")
    print(f"  Некорректные hits:     {len(invalid_hits)}")
    print(f"  Без subtype_note:      {len(miss_sub)}" + (f" -> pt_id={miss_sub['pt_id'].tolist()}" if len(miss_sub) else ""))
    print(f"  Без imagery_source:    {len(miss_img)}" + (f" -> pt_id={miss_img['pt_id'].tolist()}" if len(miss_img) else ""))
    print("\nРаспределение subtype_note:")
    print(filled["subtype_note"].fillna("").replace("", "<пусто>").value_counts().to_string())

    missing_in_40 = first40[first40["zherep_hits_0_to_9"] < 0]["pt_id"].tolist()
    if missing_in_40:
        print(f"\nОстались в диапазоне 0..39 ({len(missing_in_40)}): {missing_in_40}")


def cmd_snapshot_round1(n_kappa: int = 30, seed: int = 123, force: bool = False) -> None:
    if ROUND1_CSV.exists() and not force:
        raise FileExistsError(
            f"Слепок {ROUND1_CSV.name} уже существует! Не перезаписываем (используйте --force только осознанно)."
        )

    gdf = gpd.read_file(TEST_GPKG).sort_values("pt_id").reset_index(drop=True)
    sub = gpd.read_file(SUBGRID_GPKG)
    filled = gdf[gdf["zherep_hits_0_to_9"].between(0, 9)].copy()

    if len(filled) < n_kappa:
        raise ValueError(f"Заполнено только {len(filled)} ячеек, для слепка и контроля kappa нужно >= {n_kappa}.")

    miss_sub = filled[filled["subtype_note"].isna() | (filled["subtype_note"].astype(str).str.strip() == "")]
    miss_img = filled[filled["imagery_source"].isna() | (filled["imagery_source"].astype(str).str.strip() == "")]
    if len(miss_sub) or len(miss_img):
        raise ValueError(
            f"Перед слепком заполните пустые атрибуты: без subtype_note={miss_sub['pt_id'].tolist()}, "
            f"без imagery_source={miss_img['pt_id'].tolist()}"
        )

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    snap = pd.DataFrame(
        {
            "pt_id": filled["pt_id"].astype(int),
            "zherep_hits_0_to_9": filled["zherep_hits_0_to_9"].astype(int),
            "binary_label": (filled["zherep_hits_0_to_9"] >= 5).astype(int),
            "subtype_note": filled["subtype_note"].astype(str),
            "imagery_source": filled["imagery_source"].astype(str),
            "captured_at_utc": now_iso,
        }
    )
    snap.to_csv(ROUND1_CSV, index=False)
    print(f"[OK] Слепок round1 сохранён: {ROUND1_CSV} ({len(snap)} ячеек, {now_iso})")

    # Отбираем n_kappa ячеек в случайном порядке и присваиваем слепой relabel_id = 0..(n_kappa-1)
    rng = np.random.default_rng(seed)
    chosen_pt_ids = rng.choice(snap["pt_id"].to_numpy(), size=n_kappa, replace=False)

    key_rows = []
    r2_cells = []
    r2_sub_frames = []
    for relabel_id, orig_pt_id in enumerate(chosen_pt_ids):
        orig_pt_id = int(orig_pt_id)
        row = filled[filled["pt_id"] == orig_pt_id].iloc[0]
        r2_cells.append(
            {
                "relabel_id": relabel_id,
                "zherep_hits_0_to_9": -1,
                "subtype_note": "",
                "imagery_source": "",
                "geometry": row.geometry,
            }
        )
        key_rows.append({"relabel_id": relabel_id, "pt_id": orig_pt_id})

        pts = sub[sub["pt_id"] == orig_pt_id].copy()
        pts = pts[["geometry"]].copy()
        pts["relabel_id"] = relabel_id
        r2_sub_frames.append(pts)

    gpd.GeoDataFrame(r2_cells, crs=gdf.crs).to_file(ROUND2_CELLS_GPKG, driver="GPKG")
    gpd.GeoDataFrame(pd.concat(r2_sub_frames, ignore_index=True), crs=sub.crs).to_file(
        ROUND2_SUBGRID_GPKG, driver="GPKG"
    )
    pd.DataFrame(key_rows).to_csv(KAPPA_KEY_CSV, index=False)
    print(f"[OK] Подготовлен слепой набор для переразметки через 1–2 недели ({n_kappa} ячеек):")
    print(f"     {ROUND2_CELLS_GPKG}")
    print(f"     {ROUND2_SUBGRID_GPKG}")
    print(f"     Скрытый ключ соответствия: {KAPPA_KEY_CSV} (НЕ открывать до завершения переразметки!)")


def cmd_kappa() -> None:
    if not ROUND1_CSV.exists() or not ROUND2_CELLS_GPKG.exists() or not KAPPA_KEY_CSV.exists():
        raise FileNotFoundError("Сначала выполните snapshot-round1 и заполните test_cells_kappa30_round2.gpkg.")

    r1 = pd.read_csv(ROUND1_CSV)
    key = pd.read_csv(KAPPA_KEY_CSV)
    r2 = gpd.read_file(ROUND2_CELLS_GPKG)

    unfilled = r2[r2["zherep_hits_0_to_9"] < 0]["relabel_id"].tolist()
    if unfilled:
        raise ValueError(f"В раунде 2 не заполнены ячейки relabel_id={unfilled}")

    m = (
        key.merge(r1, on="pt_id", how="inner")
        .merge(
            r2[["relabel_id", "zherep_hits_0_to_9", "subtype_note"]],
            on="relabel_id",
            how="inner",
            suffixes=("_r1", "_r2"),
        )
        .sort_values("pt_id")
    )
    y1 = (m["zherep_hits_0_to_9_r1"] >= 5).astype(int).to_numpy()
    y2 = (m["zherep_hits_0_to_9_r2"] >= 5).astype(int).to_numpy()
    h1 = m["zherep_hits_0_to_9_r1"].astype(int).to_numpy()
    h2 = m["zherep_hits_0_to_9_r2"].astype(int).to_numpy()

    k_bin = cohen_kappa_score(y1, y2)
    k_quad = cohen_kappa_score(h1, h2, weights="quadratic")
    agree = float((y1 == y2).mean())
    mae_hits = float(np.abs(h1 - h2).mean())
    cm = confusion_matrix(y1, y2, labels=[0, 1])

    print("=== КОНТРОЛЬ СОГЛАСОВАННОСТИ РАЗМЕТКИ (ROUND 1 vs ROUND 2) ===")
    print(f"Ячеек сравнено: {len(m)}")
    print(f"Бинарная каппа Коэна (>= 5/9): {k_bin:.3f} (целевой порог SPEC_v3: >= 0.700)")
    print(f"Квадратичная каппа (0..9):     {k_quad:.3f}")
    print(f"Совпадение бинарных меток:     {agree:.1%} ({int((y1 == y2).sum())}/{len(m)})")
    print(f"Средняя разница по точкам:     {mae_hits:.2f} из 9")
    print(f"Матрица ошибок [r1 x r2] (0, 1):\n{cm}")
    verdict = "ПРОЙДЕН (kappa >= 0.7)" if k_bin >= 0.7 else "НЕ ПРОЙДЕН (kappa < 0.7 — уточнить критерии разметки)"
    print(f"Вердикт: {verdict}")

    diffs = m[y1 != y2][["pt_id", "relabel_id", "zherep_hits_0_to_9_r1", "zherep_hits_0_to_9_r2", "subtype_note_r1", "subtype_note_r2"]]
    if len(diffs):
        print("\nРасхождения между раундами:")
        print(diffs.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Управление слепой разметкой test_cells_blind_150.gpkg")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Показать прогресс слепой разметки")

    p_snap = sub.add_parser("snapshot-round1", help="Снять слепок round1 и создать слепой раунд 2 (30 ячеек)")
    p_snap.add_argument("--n-kappa", type=int, default=30)
    p_snap.add_argument("--seed", type=int, default=123)
    p_snap.add_argument("--force", action="store_true")

    sub.add_parser("kappa", help="Посчитать каппу Коэна между round1 и round2")

    args = parser.parse_args()
    if args.cmd == "status":
        cmd_status()
    elif args.cmd == "snapshot-round1":
        cmd_snapshot_round1(n_kappa=args.n_kappa, seed=args.seed, force=args.force)
    elif args.cmd == "kappa":
        cmd_kappa()


if __name__ == "__main__":
    main()
