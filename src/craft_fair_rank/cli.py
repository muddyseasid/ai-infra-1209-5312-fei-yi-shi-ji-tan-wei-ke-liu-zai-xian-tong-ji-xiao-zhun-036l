"""Structured JSON CLI for craft_fair_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .core.fair_state_store import QuotaVersionConflict, load_fair_policy
from .fair_quota_registry.quota_allocator import hamilton_apportion
from .market_rank_journal.service import MarketRankJournalService
from .visit_score_calib.logit_calibrator import logsumexp_shifted, softmax_shifted


def _sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_demo(db_path: str | None = None) -> dict[str, Any]:
    sdir = _sample_dir()
    booths_data = _read_json(sdir / "craft_fair_booths.json")
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    policy = load_fair_policy()

    with tempfile.TemporaryDirectory() as tmpdir:
        target = db_path or str(Path(tmpdir) / "fair_demo.db")
        svc = MarketRankJournalService(db_path=target, policy=policy)
        try:
            seeded = svc.seed_quota_editions(sched_data["quota_editions"])
            fit_rep = svc.calibrator.fit_temperature(sched_data["calibration_samples"])
            res_single = svc.rank_itinerary(
                booth_rows=booths_data["booths"],
                context_payload=booths_data["visitor_context"],
                exposure_rows=booths_data["exposure_history"],
                temperature_override=fit_rep.best_temperature,
            )
            res_padded = svc.rank_itinerary(
                booth_rows=booths_data["booths"],
                context_payload=booths_data["visitor_context"],
                exposure_rows=booths_data["exposure_history"],
                pad_to_batch=16,
                temperature_override=fit_rep.best_temperature,
            )
            return {
                "mode": "demo",
                "seeded_editions": [e["edition_id"] for e in seeded],
                "calibration_fit": {
                    "best_temperature": fit_rep.best_temperature,
                    "uncalibrated_ece": fit_rep.uncalibrated_ece,
                    "calibrated_ece": fit_rep.calibrated_ece,
                },
                "itinerary": res_single.to_dict(),
                "padded_batch_order_match": [i["booth_id"] for i in res_single.ranked_items]
                == [i["booth_id"] for i in res_padded.ranked_items],
                "store_diagnostics": svc.store.diagnostics(),
            }
        finally:
            svc.close()


def run_degraded(db_path: str | None = None) -> dict[str, Any]:
    sdir = _sample_dir()
    booths_data = _read_json(sdir / "craft_fair_booths.json")
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    deg_data = _read_json(sdir / "degraded_fair_cases.json")["degraded_cases"]
    policy = load_fair_policy()

    with tempfile.TemporaryDirectory() as tmpdir:
        target = db_path or str(Path(tmpdir) / "fair_degraded.db")
        svc = MarketRankJournalService(db_path=target, policy=policy)
        try:
            svc.seed_quota_editions(sched_data["quota_editions"])
            cas_error = ""
            try:
                svc.quota_registry.promote_edition("FAIR-QUOTA-EVE-V2", "ACTIVE", expected_version=88)
            except QuotaVersionConflict as exc:
                cas_error = str(exc)

            logits = deg_data["extreme_logits"]
            lse = logsumexp_shifted(logits)
            probs = softmax_shifted(logits)
            alloc = hamilton_apportion(deg_data["hamilton_weights"], deg_data["hamilton_total_slots"])

            booths_with_ood = list(booths_data["booths"]) + [deg_data["ood_booth"]]
            ctx_empty_rel = dict(booths_data["visitor_context"])
            ctx_empty_rel["relevant_booth_ids"] = []
            res = svc.rank_itinerary(
                booth_rows=booths_with_ood,
                context_payload=ctx_empty_rel,
                exposure_rows=[],
                pad_to_batch=12,
            )
            return {
                "mode": "degraded",
                "stale_cas_error": cas_error,
                "extreme_logsumexp": lse,
                "extreme_softmax_sum": sum(probs),
                "hamilton_allocation": alloc.to_dict(),
                "ood_rejected_ids": list(res.ood_rejected_ids),
                "empty_relevant_metrics": res.metrics.to_dict(),
                "batch_invariant": res.batch_invariant,
            }
        finally:
            svc.close()


def run_rank_command(top_k: int, raining: bool, pad_to: int | None) -> dict[str, Any]:
    sdir = _sample_dir()
    booths_data = _read_json(sdir / "craft_fair_booths.json")
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    with tempfile.TemporaryDirectory() as tmpdir:
        svc = MarketRankJournalService(db_path=str(Path(tmpdir) / "rank_cli.db"))
        try:
            svc.seed_quota_editions(sched_data["quota_editions"])
            ctx = dict(booths_data["visitor_context"])
            ctx["top_k"] = top_k
            ctx["raining"] = raining
            return svc.rank_itinerary(
                booth_rows=booths_data["booths"],
                context_payload=ctx,
                exposure_rows=booths_data["exposure_history"],
                pad_to_batch=pad_to,
            ).to_dict()
        finally:
            svc.close()


def run_quota_alloc(total_slots: int) -> dict[str, Any]:
    sdir = _sample_dir()
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    weights = sched_data["quota_editions"][0]["category_weights"]
    return hamilton_apportion(weights, total_slots).to_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="craft_fair_rank", description="Intangible heritage craft fair reranker CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run standard craft fair ranking and calibration workflow")
    sub.add_parser("degraded", help="Run degraded OOD, CAS conflict, and Hamilton conservation tests")

    p_rank = sub.add_parser("rank", help="Execute craft fair booth reranking")
    p_rank.add_argument("--top-k", type=int, default=6)
    p_rank.add_argument("--raining", action="store_true")
    p_rank.add_argument("--pad-to", type=int, default=None)

    p_quota = sub.add_parser("quota-alloc", help="Run Hamilton largest-remainder slot allocation")
    p_quota.add_argument("--total-slots", type=int, default=7)

    args = parser.parse_args(argv)
    db_override = os.environ.get("CRAFT_FAIR_DB_PATH")
    if args.command == "demo":
        payload = run_demo(db_override)
    elif args.command == "degraded":
        payload = run_degraded(db_override)
    elif args.command == "rank":
        payload = run_rank_command(args.top_k, args.raining, args.pad_to)
    elif args.command == "quota-alloc":
        payload = run_quota_alloc(args.total_slots)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
