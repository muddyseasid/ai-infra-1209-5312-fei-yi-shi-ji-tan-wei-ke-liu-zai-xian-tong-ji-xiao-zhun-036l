"""End-to-end integration tests for craft_fair_rank WAL propagation, CLI, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from craft_fair_rank.cli import run_degraded, run_demo, run_quota_alloc, run_rank_command
from craft_fair_rank.server import create_http_server


class TestCraftFairRankEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "fair_e2e.db")
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.service.close()
        self.server.server_close()
        self.thread.join(timeout=3.0)
        self.tmpdir.cleanup()

    def _call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=raw, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_manifest(self) -> None:
        st_h, health = self._call("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["store"]["journal_mode"], "wal")

        st_r, routes = self._call("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/rank", paths)
        self.assertIn("/api/quotas/promote", paths)

    def test_http_wal_propagation_quota_promote_and_rank(self) -> None:
        """WAL propagation: fair_quota_registry -> closing_window_boost & craft_spacing_opt -> market_rank_journal."""
        st_bad, bad = self._call(
            "POST",
            "/api/quotas/promote",
            {"edition_id": "FAIR-QUOTA-EVE-V2", "target_status": "ACTIVE", "expected_version": 99},
        )
        self.assertEqual(st_bad, 409)
        self.assertEqual(bad["error"], "STALE_QUOTA_VERSION")

        st_ok, ok = self._call(
            "POST",
            "/api/quotas/promote",
            {"edition_id": "FAIR-QUOTA-EVE-V2", "target_status": "ACTIVE", "expected_version": 1},
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(ok["edition"]["status"], "ACTIVE")

        st_rank, rank_res = self._call("POST", "/api/rank", {"pad_to_batch": 14})
        self.assertEqual(st_rank, 200)
        self.assertEqual(rank_res["edition_id"], "FAIR-QUOTA-EVE-V2")
        self.assertTrue(rank_res["quota_conserved"])
        self.assertTrue(rank_res["window_valid"])
        self.assertTrue(rank_res["batch_invariant"])

        st_j, journal = self._call("GET", "/api/journal/entries")
        self.assertEqual(st_j, 200)
        self.assertGreaterEqual(len(journal["entries"]), 1)

    def test_http_calib_score_and_quota_register_hamilton_conservation(self) -> None:
        st_reg, reg = self._call(
            "POST",
            "/api/quotas/register",
            {
                "edition_id": "FAIR-CUSTOM-V1",
                "fair_date": "2026-12-13",
                "status": "STAGED",
                "total_slots": 9,
                "sliding_window": 3,
                "max_per_craft_in_window": 1,
                "category_weights": {"ceramic": 0.41, "lacquer": 0.33, "tie_dye": 0.26},
            },
        )
        self.assertEqual(st_reg, 200)
        self.assertEqual(sum(reg["edition"]["allocated_slots"].values()), 9)

        st_cal, cal = self._call("POST", "/api/calib/score", {"pad_to_batch": 12})
        self.assertEqual(st_cal, 200)
        self.assertEqual(len(cal["scores"]), 12)

    def test_http_list_quotas_endpoint(self) -> None:
        st, body = self._call("GET", "/api/quotas/editions")
        self.assertEqual(st, 200)
        ids = {e["edition_id"] for e in body["editions"]}
        self.assertIn("FAIR-QUOTA-DAY-V1", ids)

    def test_cli_demo_and_degraded_modes(self) -> None:
        demo = run_demo(db_path=str(Path(self.tmpdir.name) / "cli_demo.db"))
        self.assertTrue(demo["padded_batch_order_match"])
        self.assertTrue(demo["itinerary"]["quota_conserved"])

        deg = run_degraded(db_path=str(Path(self.tmpdir.name) / "cli_deg.db"))
        self.assertIn("STALE_QUOTA_VERSION", deg["stale_cas_error"])
        self.assertAlmostEqual(deg["extreme_softmax_sum"], 1.0, places=8)
        self.assertTrue(deg["hamilton_allocation"]["conserved"])
        self.assertIn("BTH-OOD-999", deg["ood_rejected_ids"])
        self.assertEqual(deg["empty_relevant_metrics"]["status_code"], "EMPTY_RELEVANT_SET")

    def test_cli_domain_subcommands_rank_and_quota_alloc(self) -> None:
        ranked = run_rank_command(top_k=5, raining=True, pad_to=12)
        self.assertTrue(ranked["window_valid"])
        self.assertTrue(ranked["batch_invariant"])

        alloc = run_quota_alloc(total_slots=11)
        self.assertTrue(alloc["conserved"])
        self.assertEqual(sum(alloc["allocated_slots"].values()), 11)


if __name__ == "__main__":
    unittest.main()
