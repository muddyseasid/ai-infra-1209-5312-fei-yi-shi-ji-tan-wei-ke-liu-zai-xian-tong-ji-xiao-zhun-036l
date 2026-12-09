"""Terminal verification tooling: scale/memory bench and concurrency fault replay.

These entry points back the ``craft_fair_rank.cli bench`` and
``fuzz``/``fault-replay`` subcommands referenced by RUNNING.md. They encode the
task acceptance criteria directly:

* ``run_bench`` builds 4096 real booths plus an equal number of padding slots
  and gates the *sorting-phase incremental tracemalloc peak* against 8 MiB,
  while proving plain / padded / chunked batching yield identical scores and
  itinerary order.
* ``run_fault_replay`` runs randomized batch-equivalence cases, a threaded
  quota publish/CAS-rollback + ranking replay that cross-checks every returned
  list against its WAL audit row and the acceptance-pinned edition, and a
  randomized mixed-batch policy/SLA audit sweep.
"""

from __future__ import annotations

import random
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from .batch_dispatch.contracts import BatchMixDecision
from .batch_dispatch.mix_policy import BatchMixPolicy
from .booth_attr_bundler.contracts import BoothProfile, VisitorStrollContext
from .core.fair_state_store import QuotaVersionConflict, load_fair_policy
from .market_rank_journal.service import MarketRankJournalService

BENCH_CATEGORIES = (
    "ceramic",
    "lacquer",
    "tie_dye",
    "paper_cut",
    "bamboo_weave",
    "shadow_puppet",
    "woodblock",
)

_SAMPLE_BOOTHS: list[dict[str, Any]] = [
    {"booth_id": "BTH-CER-01", "craft_category": "ceramic", "zone_code": "EAST-KILN", "walk_minutes": 4.0,
     "closing_in_minutes": 32.0, "heritage_tier": "national", "indoor_shelter": True, "sold_out": False,
     "logits": [2.8, 0.4, -0.9], "feature_vector": [0.92, 0.85, 0.78, 0.65]},
    {"booth_id": "BTH-LAC-03", "craft_category": "lacquer", "zone_code": "SOUTH-HALL", "walk_minutes": 5.0,
     "closing_in_minutes": 26.0, "heritage_tier": "national", "indoor_shelter": True, "sold_out": False,
     "logits": [2.3, 0.6, -0.8], "feature_vector": [0.84, 0.79, 0.75, 0.71]},
    {"booth_id": "BTH-CUT-05", "craft_category": "paper_cut", "zone_code": "NORTH-COURTYARD", "walk_minutes": 3.0,
     "closing_in_minutes": 21.0, "heritage_tier": "national", "indoor_shelter": True, "sold_out": False,
     "logits": [1.9, 0.3, -0.5], "feature_vector": [0.73, 0.69, 0.64, 0.55]},
    {"booth_id": "BTH-WOD-08", "craft_category": "woodblock", "zone_code": "NORTH-COURTYARD", "walk_minutes": 12.0,
     "closing_in_minutes": 14.0, "heritage_tier": "provincial", "indoor_shelter": True, "sold_out": False,
     "logits": [2.7, 0.6, -0.8], "feature_vector": [0.90, 0.84, 0.77, 0.68]},
]
_SAMPLE_CTX: dict[str, Any] = {
    "visitor_id": "VIS-FAULT",
    "current_zone": "EAST-KILN",
    "raining": False,
    "top_k": 6,
    "relevant_booth_ids": ["BTH-CER-01", "BTH-LAC-03", "BTH-CUT-05"],
}


def build_scale_booths(count: int = 4096, categories: Sequence[str] = BENCH_CATEGORIES, seed: int = 20261209) -> list[dict[str, Any]]:
    """Deterministic large booth fixture with heterogeneous categories/signals."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(count):
        cat = categories[i % len(categories)]
        jitter = rng.uniform(-0.05, 0.05)
        rows.append(
            {
                "booth_id": f"BTH-BIG-{i:05d}",
                "booth_name": f"早市摊{i:05d}",
                "craft_category": cat,
                "zone_code": f"ZONE-{i % 12}",
                "walk_minutes": 3.0 + (i % 20),
                "closing_in_minutes": 20.0 + (i % 120),
                "heritage_tier": ["national", "provincial", "municipal"][i % 3],
                "indoor_shelter": bool(i % 2),
                "sold_out": False,
                "logits": [round(2.8 - (i % 10) * 0.1 + jitter, 4),
                           round(0.4 + (i % 5) * 0.05, 4),
                           round(-0.9 + (i % 7) * 0.05, 4)],
                "feature_vector": [round(0.9 - (i % 9) * 0.03, 4),
                                   round(0.85 - (i % 8) * 0.03, 4),
                                   round(0.78 - (i % 7) * 0.03, 4),
                                   round(0.65 - (i % 6) * 0.03, 4)],
            }
        )
    return rows


def _order_ids(result: Any) -> list[str]:
    return [item["booth_id"] if isinstance(item, dict) else item.booth_id for item in result.ranked_items]


def _ranked_scores(result: Any) -> list[float]:
    return [item["calibrated_visit_score"] if isinstance(item, dict) else item.calibrated_visit_score
            for item in result.ranked_items]


def run_bench(
    booth_count: int = 4096,
    padding_count: int | None = 4096,
    batch_size: int = 512,
    budget_mib: float = 8.0,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Run the scale/memory acceptance bench and return a JSON-serializable report."""
    padding_count = int(booth_count if padding_count is None else padding_count)
    total_slots = booth_count + padding_count
    budget_bytes = float(budget_mib) * 1024.0 * 1024.0
    policy = load_fair_policy()
    if db_path is None:
        tmpdir = tempfile.TemporaryDirectory(prefix="cf-bench-")
        db_path = str(Path(tmpdir.name) / "bench.db")
        cleanup_tmp: tempfile.TemporaryDirectory | None = tmpdir
    else:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        cleanup_tmp = None

    started = time.perf_counter()
    svc = MarketRankJournalService(db_path=db_path, policy=policy)
    try:
        categories = list(BENCH_CATEGORIES)
        svc.quota_registry.register_from_dict(
            {
                "edition_id": "Q-BENCH-SCALE",
                "fair_date": "2026-12-12",
                "status": "ACTIVE",
                "total_slots": max(booth_count, 1),
                "sliding_window": 3,
                "max_per_craft_in_window": 1,
                "category_weights": {c: 1.0 for c in categories},
            }
        )
        accepted = svc.quota_registry.get_active_edition(fair_date="2026-12-12")
        rows = build_scale_booths(booth_count)
        ctx_dict = {
            "visitor_id": "VIS-BENCH-SCALE",
            "current_zone": "ZONE-0",
            "raining": False,
            "top_k": 12,
            "relevant_booth_ids": [r["booth_id"] for r in rows[:20]],
        }
        ctx_obj = VisitorStrollContext.from_dict(ctx_dict)
        profiles = [BoothProfile.from_dict(r) for r in rows]

        # ---- Sorting-phase incremental memory gate (the 8 MiB criterion) ----
        bundled_pad = svc.bundler.bundle_batch(profiles, ctx_obj, pad_to=total_slots)
        calib_pad = svc.calibrator.calibrate_batch(bundled_pad)
        closing_rep = svc.closing_boost.evaluate_closing_windows(profiles, ctx_obj, edition=accepted)
        fatigue_rep = svc.repeat_guard.evaluate_fatigue(
            "VIS-BENCH-SCALE", profiles, history=[], persist_history=False
        )
        cat_map = {item.booth_id: item.craft_category for item in bundled_pad.items if item.valid_mask}

        tracemalloc.start()
        sort_t0 = time.perf_counter()
        sort_res = svc.spacing_opt.rerank(
            bundled_pad,
            calib_pad,
            closing_rep,
            fatigue_rep,
            quota_edition=accepted,
            top_k=12,
            accepted_at="bench",
            batch_mode="bench-sort",
        )
        sort_ms = (time.perf_counter() - sort_t0) * 1000.0
        _cur, sort_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # ---- Full per-booth score equivalence across batching modes ----------
        bundled_plain = svc.bundler.bundle_batch(profiles, ctx_obj)
        calib_plain = svc.calibrator.calibrate_batch(bundled_plain)
        _bundled_chunk, calib_chunk, _eff, _mode = svc._bundle_and_calibrate(
            profiles, ctx_obj, total_slots, batch_size, None
        )
        score_plain = {s.booth_id: s.calibrated_prob for s in calib_plain.scores if s.valid_mask}
        score_pad = {s.booth_id: s.calibrated_prob for s in calib_pad.scores if s.valid_mask}
        score_chunk = {s.booth_id: s.calibrated_prob for s in calib_chunk.scores if s.valid_mask}
        all_score_delta = max(
            max(abs(score_plain[b] - score_pad[b]) for b in score_plain),
            max(abs(score_plain[b] - score_chunk[b]) for b in score_plain),
        )

        # ---- End-to-end order equivalence through the guide interface -------
        t0 = time.perf_counter()
        r_plain = svc.rank_itinerary(rows, ctx_dict, exposure_rows=[])
        plain_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        r_pad = svc.rank_itinerary(rows, ctx_dict, exposure_rows=[], pad_to_batch=total_slots)
        padded_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        r_chunk = svc.rank_itinerary(
            rows, ctx_dict, exposure_rows=[], pad_to_batch=total_slots, batch_size=batch_size
        )
        chunk_ms = (time.perf_counter() - t0) * 1000.0

        order_plain = _order_ids(r_plain)
        order_pad = _order_ids(r_pad)
        order_chunk = _order_ids(r_chunk)
        order_match_pad = order_plain == order_pad
        order_match_chunk = order_plain == order_chunk
        ranked_score_delta = max(
            [abs(a - b) for a, b in zip(_ranked_scores(r_plain), _ranked_scores(r_pad))]
            + [abs(a - b) for a, b in zip(_ranked_scores(r_plain), _ranked_scores(r_chunk))],
            default=0.0,
        )

        # Whole-call traced peak for the chunked guide path (informational).
        tracemalloc.start()
        r_mem = svc.rank_itinerary(
            rows, ctx_dict, exposure_rows=[], pad_to_batch=total_slots, batch_size=batch_size
        )
        _c, pipeline_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sort_within = sort_peak < budget_bytes
        pipeline_within = pipeline_peak < budget_bytes
        ok = (
            sort_within
            and order_match_pad
            and order_match_chunk
            and ranked_score_delta < 1e-9
            and all_score_delta < 1e-12
            and r_plain.batch_invariant
            and r_pad.batch_invariant
            and r_chunk.batch_invariant
            and r_mem.batch_invariant
            and sort_res.window_invariant_ok
            and sort_res.quota_invariant_ok
            and r_plain.edition_id == "Q-BENCH-SCALE"
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "mode": "bench",
            "ok": bool(ok),
            "booth_count": booth_count,
            "padding_count": padding_count,
            "total_slots": total_slots,
            "batch_size": batch_size,
            "budget_mib": budget_mib,
            "sort_phase_peak_bytes": int(sort_peak),
            "sort_phase_peak_mib": round(sort_peak / 1048576.0, 3),
            "sort_peak_within_budget": bool(sort_within),
            "pipeline_peak_bytes": int(pipeline_peak),
            "pipeline_peak_mib": round(pipeline_peak / 1048576.0, 3),
            "pipeline_peak_within_budget": bool(pipeline_within),
            "sort_elapsed_ms": round(sort_ms, 2),
            "plain_rank_elapsed_ms": round(plain_ms, 2),
            "padded_rank_elapsed_ms": round(padded_ms, 2),
            "chunked_rank_elapsed_ms": round(chunk_ms, 2),
            "total_elapsed_ms": round(elapsed_ms, 2),
            "order_match_plain_vs_padded": bool(order_match_pad),
            "order_match_plain_vs_chunked": bool(order_match_chunk),
            "ranked_score_max_delta": ranked_score_delta,
            "all_booth_score_max_delta": all_score_delta,
            "ranked_order": order_plain,
            "window_valid": bool(sort_res.window_invariant_ok),
            "quota_invariant_ok": bool(sort_res.quota_invariant_ok),
            "invariance_modes": {
                "plain": r_plain.batch_invariance_mode,
                "padded": r_pad.batch_invariance_mode,
                "chunked": r_chunk.batch_invariance_mode,
                "mem_probe": r_mem.batch_invariance_mode,
            },
        }
    finally:
        svc.close()
        if cleanup_tmp is not None:
            cleanup_tmp.cleanup()


def _random_booth(rng: random.Random, idx: int, categories: Sequence[str]) -> dict[str, Any]:
    cat = categories[idx % len(categories)] if rng.random() < 0.6 else rng.choice(categories)
    return {
        "booth_id": f"FZ-{idx:05d}-{rng.randrange(1 << 16):04x}",
        "booth_name": f"压测摊{idx}",
        "craft_category": cat,
        "zone_code": f"Z-{rng.randrange(6)}",
        "walk_minutes": rng.uniform(2.0, 18.0),
        "closing_in_minutes": rng.uniform(8.0, 140.0),
        "heritage_tier": rng.choice(["national", "provincial", "municipal"]),
        "indoor_shelter": rng.random() < 0.5,
        "sold_out": rng.random() < 0.05,
        "logits": [rng.uniform(-1.5, 3.0) for _ in range(3)],
        "feature_vector": [rng.uniform(0.05, 0.95) for _ in range(4)],
    }


def run_fault_replay(
    seed: int = 20261209,
    equivalence_cases: int = 60,
    rank_threads: int = 8,
    ranks_per_thread: int = 12,
    publisher_threads: int = 4,
    publish_ops_per_thread: int = 24,
    policy: dict[str, Any] | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Adversarial replay: batching equivalence + concurrent quota rollback + audit对账."""
    rng = random.Random(seed)
    started = time.perf_counter()
    if db_path is None:
        tmpdir = tempfile.TemporaryDirectory(prefix="cf-fuzz-")
        db_path = str(Path(tmpdir.name) / "fuzz.db")
        cleanup_tmp: tempfile.TemporaryDirectory | None = tmpdir
    else:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        cleanup_tmp = None

    errors: list[str] = []
    edition_mismatches: list[dict[str, Any]] = []
    audit_content_mismatches = 0
    score_mismatches = 0
    order_mismatches = 0
    equivalence_checked = 0
    publish_conflicts = 0
    publish_successes = 0
    rank_calls = 0
    batch_decisions = 0
    sla_violations: list[str] = []
    determinism_checks = 0

    svc = MarketRankJournalService(db_path=db_path, policy=policy or load_fair_policy())
    try:
        # ---- Scenario A: randomized plain / padded / chunked equivalence ----
        all_cats = list(BENCH_CATEGORIES)
        for case in range(equivalence_cases):
            n = rng.randint(1, 120)
            cat_pool = all_cats[: rng.randint(1, len(all_cats))]
            rows = [_random_booth(rng, i, cat_pool) for i in range(n)]
            ctx = {
                "visitor_id": f"VIS-FZ-{case:04d}",
                "current_zone": f"Z-{rng.randrange(6)}",
                "raining": rng.random() < 0.3,
                "top_k": rng.randint(1, 10),
                "relevant_booth_ids": [],
            }
            pad = rng.choice([None, n, n + rng.randint(0, 24), rng.choice([8, 16, 32, 64, 128])])
            chunk = rng.choice([None, 4, 8, 16, 32, 64])
            try:
                r0 = svc.rank_itinerary(rows, ctx, exposure_rows=[], verify_batch_invariance=True)
                r1 = svc.rank_itinerary(
                    rows, ctx, exposure_rows=[], pad_to_batch=pad, verify_batch_invariance=True
                )
                r2 = svc.rank_itinerary(
                    rows, ctx, exposure_rows=[], pad_to_batch=pad,
                    batch_size=chunk, verify_batch_invariance=True,
                )
            except Exception as exc:  # noqa: BLE001 - replay must collect and report
                errors.append(f"equivalence case {case}: {type(exc).__name__}: {exc}")
                continue
            equivalence_checked += 1
            if _order_ids(r0) != _order_ids(r1) or _order_ids(r0) != _order_ids(r2):
                order_mismatches += 1
            s0, s1, s2 = _ranked_scores(r0), _ranked_scores(r1), _ranked_scores(r2)
            if any(abs(a - b) > 1e-9 for a, b in zip(s0, s1 + [0.0] * (len(s0) - len(s1)))) or \
               any(abs(a - b) > 1e-9 for a, b in zip(s0, s2 + [0.0] * (len(s0) - len(s2)))) or \
               len(s0) != len(s1) or len(s0) != len(s2):
                score_mismatches += 1
            if not (r0.batch_invariant and r1.batch_invariant and r2.batch_invariant):
                errors.append(f"equivalence case {case}: batch invariant flag false")

        # ---- Scenario B: concurrent publish / CAS rollback vs ranking ------
        svc.quota_registry.register_from_dict(
            {"edition_id": "FAIR-QUOTA-DAY-V1", "fair_date": "2026-12-12", "status": "ACTIVE",
             "version": 1, "total_slots": 6, "sliding_window": 3, "max_per_craft_in_window": 1,
             "category_weights": {"ceramic": 0.28, "lacquer": 0.22, "tie_dye": 0.16}}
        )
        svc.quota_registry.register_from_dict(
            {"edition_id": "FAIR-QUOTA-EVE-V2", "fair_date": "2026-12-12", "status": "STAGED",
             "version": 1, "total_slots": 6, "sliding_window": 3, "max_per_craft_in_window": 1,
             "category_weights": {"ceramic": 0.18, "lacquer": 0.25, "tie_dye": 0.17}}
        )

        results: list[Any] = []
        results_lock = threading.Lock()
        barrier = threading.Barrier(rank_threads + publisher_threads)

        def rank_worker(wid: int) -> None:
            barrier.wait()
            for j in range(ranks_per_thread):
                try:
                    res = svc.rank_itinerary(
                        _SAMPLE_BOOTHS,
                        {**_SAMPLE_CTX, "visitor_id": f"VIS-CONC-{wid}-{j}"},
                        exposure_rows=[],
                        pad_to_batch=rng.choice([None, 12, 16]),
                        batch_size=rng.choice([None, 4, 8]),
                    )
                    with results_lock:
                        results.append(res)
                except Exception as exc:  # noqa: BLE001
                    with results_lock:
                        errors.append(f"rank worker {wid}: {type(exc).__name__}: {exc}")

        def publish_worker(pid: int) -> None:
            nonlocal publish_conflicts, publish_successes
            barrier.wait()
            for j in range(publish_ops_per_thread):
                op = (pid * 1009 + j * 37) % 6
                try:
                    if op == 0:
                        svc.quota_registry.promote_edition("FAIR-QUOTA-EVE-V2", "ACTIVE", expected_version=1)
                    elif op == 1:
                        svc.quota_registry.promote_edition("FAIR-QUOTA-EVE-V2", "ACTIVE", expected_version=999)
                    elif op == 2:
                        svc.quota_registry.promote_edition("FAIR-QUOTA-DAY-V1", "ACTIVE", expected_version=1)
                    elif op == 3:
                        svc.quota_registry.register_from_dict(
                            {"edition_id": "FAIR-QUOTA-EVE-V2", "fair_date": "2026-12-12",
                             "status": "STAGED", "total_slots": 6, "sliding_window": 3,
                             "max_per_craft_in_window": 1,
                             "category_weights": {"ceramic": 0.18, "lacquer": 0.25, "tie_dye": 0.17}},
                            expected_version=1,
                        )
                    elif op == 4:
                        ed = svc.quota_registry.get_edition("FAIR-QUOTA-EVE-V2")
                        assert ed is not None
                        svc.quota_registry.promote_edition("FAIR-QUOTA-EVE-V2", "ACTIVE", expected_version=ed.version)
                    else:
                        svc.quota_registry.register_from_dict(
                            {"edition_id": f"FUZZ-NEW-{pid}-{j}", "fair_date": "2026-12-12",
                             "status": "DRAFT", "total_slots": 4,
                             "category_weights": {"ceramic": 1.0}}
                        )
                    publish_successes += 1
                except QuotaVersionConflict:
                    publish_conflicts += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"publish worker {pid} op {op}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=rank_worker, args=(w,), daemon=True) for w in range(rank_threads)]
        threads += [threading.Thread(target=publish_worker, args=(p,), daemon=True) for p in range(publisher_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        rank_calls = len(results)

        entries = svc.list_journal_entries(limit=100000)
        by_journal = {str(e["journal_id"]): e for e in entries}
        valid_editions = {"FAIR-QUOTA-DAY-V1", "FAIR-QUOTA-EVE-V2"}
        for res in results:
            entry = by_journal.get(res.journal_id)
            if entry is None:
                edition_mismatches.append({"journal_id": res.journal_id, "problem": "journal row missing"})
                continue
            if entry["edition_id"] != res.edition_id or entry["edition_digest"] != res.edition_digest \
                    or int(entry.get("edition_version", 0)) != int(res.edition_version):
                edition_mismatches.append({
                    "journal_id": res.journal_id,
                    "response": [res.edition_id, res.edition_digest, res.edition_version],
                    "audit": [entry["edition_id"], entry["edition_digest"], entry.get("edition_version")],
                })
            if res.edition_id not in valid_editions:
                edition_mismatches.append({"journal_id": res.journal_id, "problem": f"unexpected edition {res.edition_id}"})
            detail = svc.get_journal_entry(res.journal_id)
            if detail is None:
                audit_content_mismatches += 1
                continue
            stored_ids = [item["booth_id"] for item in detail["itinerary"]["ranked_items"]]
            resp_ids = [item["booth_id"] for item in res.ranked_items]
            if stored_ids != resp_ids or detail["edition_id"] != res.edition_id \
                    or detail["itinerary"].get("edition_digest") != res.edition_digest:
                audit_content_mismatches += 1

        # Deterministic rollback anchor: stale CAS promotion must roll back and
        # the next rank must still pin the edition that is active afterwards.
        rollback_anchor = ""
        try:
            svc.quota_registry.promote_edition("FAIR-QUOTA-EVE-V2", "ACTIVE", expected_version=999)
        except QuotaVersionConflict:
            rollback_anchor = "STALE_CAS_ROLLED_BACK"
        active_after = svc.quota_registry.get_active_edition(fair_date="2026-12-12")
        anchor_res = svc.rank_itinerary(_SAMPLE_BOOTHS, {**_SAMPLE_CTX, "visitor_id": "VIS-ANCHOR"},
                                        exposure_rows=[])
        anchor_entry = by_journal.get(anchor_res.journal_id) or svc.list_journal_entries(limit=1)[0]
        if active_after is None or anchor_res.edition_id != active_after.edition_id:
            edition_mismatches.append({"problem": "rollback anchor edition mismatch",
                                       "anchor": anchor_res.edition_id, "active": None if active_after is None else active_after.edition_id})
        if anchor_entry["edition_id"] != anchor_res.edition_id:
            edition_mismatches.append({"problem": "rollback anchor journal mismatch"})

        # ---- Scenario C: randomized mixed-batch policy + audit + SLA ----------
        policy_engine = BatchMixPolicy()
        for k in range(200):
            n = rng.randint(0, 20)
            now_epoch = 1_700_000_000.0 + k * 60.0
            orders: list[dict[str, Any]] = []
            for i in range(n):
                orders.append({
                    "order_id": f"O-{seed}-{k}-{i}",
                    "craft_category": rng.choice(all_cats),
                    "weight": rng.choice([1.0, 1.0, 1.0, 2.0]),
                    "enqueued_at": now_epoch - rng.uniform(0.0, 420.0),
                    "max_wait_minutes": rng.choice([0.5, 1.0, 2.0, 5.0, 15.0]),
                })
            decision = svc.batch_dispatch.decide_and_record(orders, now=now_epoch)
            replay = policy_engine.evaluate(orders, now=now_epoch)
            batch_decisions += 1
            determinism_checks += 1
            if decision.decision_digest != replay.decision_digest or decision.decision_type != replay.decision_type:
                errors.append(f"batch policy non-deterministic at case {k}")
            if decision.action == "DISPATCH":
                due_ids = {
                    o["order_id"]
                    for o in orders
                    if (now_epoch - float(o["enqueued_at"])) / 60.0 + 1e-9 >= float(o["max_wait_minutes"])
                }
                missing = due_ids - set(decision.member_order_ids)
                if missing:
                    sla_violations.append(f"case {k}: due orders not dispatched: {sorted(missing)}")

        audit_rows = svc.list_batch_decisions(limit=100000)
        audit_decision_ids = {str(r["decision_id"]) for r in audit_rows}
        if batch_decisions and not audit_decision_ids:
            errors.append("batch decisions were not persisted to WAL audit")

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        ok = (
            not errors
            and not edition_mismatches
            and audit_content_mismatches == 0
            and order_mismatches == 0
            and score_mismatches == 0
            and not sla_violations
            and rank_calls == rank_threads * ranks_per_thread
            and publish_conflicts > 0
            and rollback_anchor == "STALE_CAS_ROLLED_BACK"
        )
        return {
            "mode": "fault-replay",
            "ok": bool(ok),
            "seed": seed,
            "elapsed_ms": round(elapsed_ms, 2),
            "equivalence_cases": equivalence_checked,
            "order_mismatches": order_mismatches,
            "score_mismatches": score_mismatches,
            "rank_calls": rank_calls,
            "rank_threads": rank_threads,
            "ranks_per_thread": ranks_per_thread,
            "publish_successes": publish_successes,
            "publish_cas_conflicts_rolled_back": publish_conflicts,
            "journal_rows_checked": len(results),
            "edition_mismatches": edition_mismatches[:10],
            "audit_content_mismatches": audit_content_mismatches,
            "rollback_anchor": rollback_anchor,
            "batch_decisions": batch_decisions,
            "batch_policy_determinism_checks": determinism_checks,
            "batch_audit_rows": len(audit_rows),
            "sla_violations": sla_violations[:10],
            "errors": errors[:20],
        }
    finally:
        svc.close()
        if cleanup_tmp is not None:
            cleanup_tmp.cleanup()


def run_batch_mix_demo(db_path: str | None = None) -> dict[str, Any]:
    """Canonical scenarios answering 'mix or wait?' with audited decisions."""
    if db_path is None:
        tmpdir = tempfile.TemporaryDirectory(prefix="cf-mix-")
        db_path = str(Path(tmpdir.name) / "mix.db")
        cleanup_tmp: tempfile.TemporaryDirectory | None = tmpdir
    else:
        cleanup_tmp = None
    svc = MarketRankJournalService(db_path=db_path, policy=load_fair_policy())
    try:
        now = 1_700_000_000.0
        scenarios: dict[str, list[dict[str, Any]]] = {
            "mixed_fill": [
                {"order_id": "M-1", "craft_category": "ceramic", "enqueued_at": now - 120, "max_wait_minutes": 10},
                {"order_id": "M-2", "craft_category": "ceramic", "enqueued_at": now - 110, "max_wait_minutes": 10},
                {"order_id": "M-3", "craft_category": "ceramic", "enqueued_at": now - 100, "max_wait_minutes": 10},
                {"order_id": "M-4", "craft_category": "lacquer", "enqueued_at": now - 90, "max_wait_minutes": 10},
                {"order_id": "M-5", "craft_category": "lacquer", "enqueued_at": now - 80, "max_wait_minutes": 10},
                {"order_id": "M-6", "craft_category": "tie_dye", "enqueued_at": now - 70, "max_wait_minutes": 10},
            ],
            "same_category_full": [
                {"order_id": f"S-{i}", "craft_category": "paper_cut", "enqueued_at": now - 60 - i,
                 "max_wait_minutes": 20}
                for i in range(1, 9)
            ],
            "short_order_deadline": [
                {"order_id": "SHORT-1", "craft_category": "ceramic", "enqueued_at": now - 420,
                 "max_wait_minutes": 5},
                {"order_id": "LONG-1", "craft_category": "lacquer", "enqueued_at": now - 30,
                 "max_wait_minutes": 30},
                {"order_id": "LONG-2", "craft_category": "tie_dye", "enqueued_at": now - 20,
                 "max_wait_minutes": 30},
                {"order_id": "LONG-3", "craft_category": "bamboo_weave", "enqueued_at": now - 10,
                 "max_wait_minutes": 30},
            ],
            "hold_for_fill": [
                {"order_id": "H-1", "craft_category": "ceramic", "enqueued_at": now - 30, "max_wait_minutes": 30},
                {"order_id": "H-2", "craft_category": "lacquer", "enqueued_at": now - 20, "max_wait_minutes": 30},
            ],
        }
        decisions: dict[str, Any] = {}
        for name, orders in scenarios.items():
            d: BatchMixDecision = svc.batch_dispatch.decide_and_record(orders, now=now)
            decisions[name] = d.to_dict()
        audit = svc.list_batch_decisions(limit=10)
        return {
            "mode": "batch-mix",
            "policy": load_fair_policy()["batch_dispatch"],
            "decisions": decisions,
            "audit_rows": len(audit),
            "audit_latest": [
                {"decision_id": r["decision_id"], "decision_type": r["decision_type"],
                 "reason_code": r["reason_code"], "member_order_ids": r["member_order_ids"]}
                for r in audit[:4]
            ],
        }
    finally:
        svc.close()
        if cleanup_tmp is not None:
            cleanup_tmp.cleanup()
