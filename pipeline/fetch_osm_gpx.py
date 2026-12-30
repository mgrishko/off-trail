"""Download public OpenStreetMap GPS traces (API v0.6) covering the Chornohora massif.

Saves paginated GPX files to `data/raw/gpx/osm_public/` (gitignored) for subsequent
filtering of summer subalpine off-trail segments >= 300 m (SPEC_v3.md §7.2).

[RU]
Скачивание публичных GPS-треков OpenStreetMap (API v0.6) по массиву Черногора.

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

# Two tiles <= 0.25° x 0.25° fully covering the Chornohora EPSG:32635 working grid
# (X: 300000..333990, Y: 5321010..5346000)
# [RU] Два тайла <= 0.25° x 0.25°, полностью покрывающие рабочую сетку Черногоры EPSG:32635
# [RU] (X: 300000..333990, Y: 5321010..5346000)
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
    parser = argparse.ArgumentParser(description="Download public GPX traces from OSM API v0.6 for Chornohora")
    parser.add_argument("--max-pages", type=int, default=25, help="Max pages per tile (5000 points/page)")
    parser.add_argument("--delay", type=float, default=0.5, help="Pause between requests (s)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite already downloaded pages")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_pages = 0
    total_bytes = 0

    for tile_name, bbox in TILES:
        print(f"\n=== Tile {tile_name}: bbox={bbox} (up to {args.max_pages} pages) ===")
        for page in range(args.max_pages):
            out_path = OUT_DIR / f"{tile_name}_p{page:03d}.gpx"
            if out_path.exists() and not args.overwrite and out_path.stat().st_size > 200:
                n_pts = out_path.read_bytes().count(b"<trkpt ")
                print(f"  [CACHE] {out_path.name}: {out_path.stat().st_size / 1024:.1f} KB, ~{n_pts} points")
                total_pages += 1
                total_bytes += out_path.stat().st_size
                if n_pts < 100:
                    print("  -> End of feed (cache < 100 points).")
                    break
                continue

            data = None
            for attempt in range(3):
                try:
                    data = fetch_page(bbox, page)
                    break
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                    wait_s = 2.0 * (attempt + 1)
                    print(f"  [RETRY {attempt + 1}/3] {tile_name} p={page}: {exc} (waiting {wait_s:.0f} s)")
                    time.sleep(wait_s)

            if data is None:
                print(f"  [ERROR] Failed to download {tile_name} p={page}, aborting tile.")
                break

            n_pts = data.count(b"<trkpt ")
            if n_pts == 0:
                print(f"  [END] {tile_name} p={page}: 0 points — end of feed.")
                break

            out_path.write_bytes(data)
            total_pages += 1
            total_bytes += len(data)
            print(f"  [OK] {out_path.name}: {len(data) / 1024:.1f} KB, ~{n_pts} points")

            if n_pts < 500:
                print(f"  -> Partial last page ({n_pts} points), finishing tile.")
                break

            time.sleep(args.delay)

    print(f"\n=== TOTAL OSM GPX: pages={total_pages}, size={total_bytes / (1024 * 1024):.2f} MB -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
