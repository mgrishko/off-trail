"""Интеграционные тесты FastAPI-сервиса (Шаг 5) через TestClient."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from app.main import app


def main() -> None:
    with TestClient(app) as client:
        # 1. GET /
        r_idx = client.get("/")
        assert r_idx.status_code == 200 and "Leaflet" in r_idx.text or "leaflet" in r_idx.text.lower()

        # 2. GET /health
        r_h = client.get("/health")
        assert r_h.status_code == 200
        h = r_h.json()
        assert h["status"] == "ok" and h["grid"] == [833, 1133]
        print("[OK] /health:", h)

        # 3. GET /meta
        r_m = client.get("/meta")
        assert r_m.status_code == 200
        m = r_m.json()
        assert len(m["presets"]) == 5 and "p_zherep" in m["overlays"] and "unc_ens" in m["overlays"]
        assert m["test_evaluated"] is False
        print(f"[OK] /meta: version={m['data_version']}, presets={len(m['presets'])}, overlays={list(m['overlays'].keys())}")

        # 4. POST /route (mode=both) на Шпиці → Гутин Томнатик и Брескул → Туркул
        for pid in ("shpytsi_hutyn", "breskul_turkul"):
            preset = next(p for p in m["presets"] if p["id"] == pid)
            rr = client.post("/route", json={"start": preset["start"], "goal": preset["goal"], "mode": "both"})
            assert rr.status_code == 200
            d = rr.json()
            assert d["reachable"] is True
            assert d["ml"]["flags"]["zherep_p50_m"] <= d["esa"]["flags"]["zherep_p50_m"]
            assert len(d["ml"]["profile"]) >= 2
            assert any(f["properties"]["kind"] == "route_smooth" for f in d["ml"]["geojson"]["features"])
            print(
                f"[OK] /route ({preset['label']}): ESA p>=0.5={d['esa']['flags']['zherep_p50_m']:.0f}м vs "
                f"ML p>=0.5={d['ml']['flags']['zherep_p50_m']:.0f}м | avoided={d['comparison']['zherep_avoided_m']:.0f}м | "
                f"ML A*={d['ml']['astar_ms']}мс"
            )

            # 5. POST /gpx на первом маршруте
            if pid == "shpytsi_hutyn":
                smooth = next(f for f in d["ml"]["geojson"]["features"] if f["properties"]["kind"] == "route_smooth")
                rg = client.post("/gpx", json={"name": "test_route", "coordinates": smooth["geometry"]["coordinates"]})
                assert rg.status_code == 200
                assert "application/gpx+xml" in rg.headers.get("content-type", "")
                assert "<gpx" in rg.text and "<trkpt" in rg.text
                print(f"[OK] /gpx: {len(rg.text)} bytes, valid GPX XML")

        # 6. POST /route вне сетки Черногоры -> 400
        r_bad = client.post("/route", json={"start": [50.45, 30.52], "goal": [48.16, 24.50], "mode": "ml"})
        assert r_bad.status_code == 400
        print("[OK] /route out-of-bounds -> 400")

        # 7. Белый список /overlays/
        assert client.get("/overlays/../manifest_v0_6_s2only.json").status_code in (400, 404)
        assert client.get("/overlays/nonexistent.png").status_code == 404
        print("[OK] /overlays whitelist check passed")

    print("\n[ALL API TESTS PASSED]")


if __name__ == "__main__":
    main()
