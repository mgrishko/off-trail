"""Скачивание публичных GPS-треков OpenStreetMap (API v0.6) по массиву Черногора.

Сохраняет страницы GPX в data/raw/gpx/osm_public/ (в .gitignore) для последующей
фильтрации летних субальпийских off-trail сегментов >= 300 м (SPEC_v3.md §7.2).
"""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "gpx" / "osm_public"

# Два тайла <= 0.25° x 0.25°, полностью покрывающие рабочую сетку Черногоры EPSG:32635
# (X: 300000..333990, Y: 5321010..5346000)
TILES: list[tuple[str, tuple[float, float, float, float]]] = [
    ("west", (24.31, 48.01, 24.55, 48.24)),
    ("east", (24.55, 48.01, 24.78, 48.24)),
]

USER_AGENT = "ChornohoraOffTrailDiploma/1.0 (academic research; OSM public GPS traces)"


def fetch_page(bbox: tuple[float, float, float, float], page: int, timeout: float = 30.0) -> bytes:
    left, bottom, right, top = bbox
    url = (
        f"https://api.openstreetmap.org/api/0.6/trackpoints"
        f"?bbox={left:.4f},{bottom:.4f},{right:.4f},{top:.4f}&page={page}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка публичных GPX из OSM API v0.6 по Черногоре")
    parser.add_argument("--max-pages", type=int, default=25, help="Макс. страниц на тайл (5000 точек/стр.)")
    parser.add_argument("--delay", type=float, default=0.5, help="Пауза между запросами (сек)")
    parser.add_argument("--overwrite", action="store_true", help="Перезаписывать уже скачанные страницы")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_pages = 0
    total_bytes = 0

    for tile_name, bbox in TILES:
        print(f"\n=== Тайл {tile_name}: bbox={bbox} (до {args.max_pages} стр.) ===")
        for page in range(args.max_pages):
            out_path = OUT_DIR / f"{tile_name}_p{page:03d}.gpx"
            if out_path.exists() and not args.overwrite and out_path.stat().st_size > 200:
                n_pts = out_path.read_bytes().count(b"<trkpt ")
                print(f"  [CACHE] {out_path.name}: {out_path.stat().st_size / 1024:.1f} КБ, ~{n_pts} точек")
                total_pages += 1
                total_bytes += out_path.stat().st_size
                if n_pts < 100:
                    print("  -> Конец выдачи (кэш < 100 точек).")
                    break
                continue

            data = None
            for attempt in range(3):
                try:
                    data = fetch_page(bbox, page)
                    break
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                    wait_s = 2.0 * (attempt + 1)
                    print(f"  [RETRY {attempt + 1}/3] {tile_name} p={page}: {exc} (жду {wait_s:.0f} с)")
                    time.sleep(wait_s)

            if data is None:
                print(f"  [ERROR] Не удалось скачать {tile_name} p={page}, прерываю тайл.")
                break

            n_pts = data.count(b"<trkpt ")
            if n_pts == 0:
                print(f"  [END] {tile_name} p={page}: 0 точек — конец выдачи.")
                break

            out_path.write_bytes(data)
            total_pages += 1
            total_bytes += len(data)
            print(f"  [OK] {out_path.name}: {len(data) / 1024:.1f} КБ, ~{n_pts} точек")

            if n_pts < 500:
                print(f"  -> Неполная последняя страница ({n_pts} точек), завершаю тайл.")
                break

            time.sleep(args.delay)

    print(f"\n=== ИТОГО OSM GPX: страниц={total_pages}, размер={total_bytes / (1024 * 1024):.2f} МБ -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
