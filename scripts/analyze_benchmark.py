"""
Benchmark Analysis and Export – NeuroRoute Phase 11 / 11B.

Loads raw benchmark records (from scripts/run_benchmark.py output),
computes per-strategy summary metrics, percentage differences against
each fixed-model baseline, and exports to JSON and CSV.

Phase 11B additions
-------------------
- Reports sample count and success count per strategy.
- Identifies incomplete benchmarks.
- Compares strategies only on MATCHED query IDs (intersection).
- Reports failures separately; never hides them.
- Shows matched query count for each comparison.
- Suppresses NeuroRoute baseline comparisons when NeuroRoute has no records.
- Distinguishes partial from complete results.
- Preserves all existing quality, pricing and causality disclaimers.

Disclaimer enforcement
----------------------
Offline results are labelled SIMULATED. Quality = heuristic structural
estimate. Reference checks = objective string-containment only. Cost =
ESTIMATE from provisional pricing snapshot. No causal superiority claim.

Usage:
    python scripts/analyze_benchmark.py [results.json] [--out-prefix benchmarks/summary]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _percentile(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    vs = sorted(values)
    k = (len(vs) - 1) * p
    f = int(k)
    c = min(f + 1, len(vs) - 1)
    return vs[f] + (vs[c] - vs[f]) * (k - f) if f != c else vs[f]


def _mean(values: list) -> Optional[float]:
    return statistics.fmean(values) if values else None


def _pct_diff(new: Optional[float], base: Optional[float]) -> Optional[float]:
    """% difference of new vs base; None on missing/zero base."""
    if new is None or base is None or base == 0:
        return None
    return round((new - base) / abs(base) * 100, 2)


def _agg(values: list, key: str) -> list:
    return [float(r[key]) for r in values if r.get(key) is not None]


# ---------------------------------------------------------------------------
# Strategy aggregation
# ---------------------------------------------------------------------------


def summarize_strategy(records: list[dict]) -> dict:
    """Per-strategy summary metrics for the given record list."""
    n = len(records)
    if n == 0:
        return {"n": 0, "success_count": 0}

    successes = [r for r in records if r.get("success")]
    lat = _agg(records, "total_latency_ms")
    toks = _agg(records, "total_tokens")
    ptoks = _agg(records, "prompt_tokens")
    ctoks = _agg(records, "completion_tokens")
    costs = _agg(records, "estimated_cost_usd")
    quality = _agg(records, "quality_score")

    passes = [r for r in records if r.get("quality_status") == "pass"]
    fails  = [r for r in records if r.get("quality_status") == "fail"]
    checked = passes + fails

    ref_checks = [r for r in records if r.get("reference_check") is not None]
    ref_ok = [r for r in ref_checks if r["reference_check"] is True]

    escalated = [r for r in records if (r.get("escalation_count") or 0) > 0]
    promoted = [r for r in records if r.get("adaptive_applied")]
    route_ok = [r for r in records if r.get("route_correct")]

    return {
        "n": n,
        "success_count": len(successes),
        "success_rate": len(successes) / n,
        "latency_mean_ms":   _mean(lat),
        "latency_median_ms": statistics.median(lat) if lat else None,
        "latency_p95_ms":    _percentile(lat, 0.95),
        "total_tokens":      sum(toks) if toks else None,
        "avg_tokens":        _mean(toks),
        "avg_prompt_tokens": _mean(ptoks),
        "avg_completion_tokens": _mean(ctoks),
        "estimated_cost_usd_total": sum(costs) if costs else None,
        "estimated_cost_usd_avg":  _mean(costs),
        "cost_coverage": len(costs) / n if n else 0,
        "avg_quality_score": _mean(quality),
        "quality_pass_rate": (len(passes) / len(checked)) if checked else None,
        "escalation_rate":  len(escalated) / n,
        "promotion_rate":   len(promoted) / n,
        "route_accuracy":   len(route_ok) / n,
        "reference_correct_rate": (len(ref_ok) / len(ref_checks)) if ref_checks else None,
        "reference_check_count": len(ref_checks),
    }


# ---------------------------------------------------------------------------
# Matched-query comparison (Phase 11B)
# ---------------------------------------------------------------------------


def compare_matched(
    summaries_all: dict,            # strat → summary over all records
    records_by_strat: dict,         # strat → [records]
    baseline: str,
) -> dict:
    """
    Compare every other strategy to *baseline* using ONLY the query IDs
    that BOTH strategies completed successfully.  Reports the matched
    query count so the comparison is transparent.

    NeuroRoute comparisons are suppressed when NeuroRoute has no records.
    """
    base_records = records_by_strat.get(baseline, [])
    if not base_records:
        return {}

    base_ids = {r["query_id"] for r in base_records if r.get("success")}
    out = {}

    for strat, s_records in records_by_strat.items():
        if strat == baseline:
            continue
        strat_ids = {r["query_id"] for r in s_records if r.get("success")}
        matched_ids = base_ids & strat_ids
        matched_n = len(matched_ids)
        if matched_n == 0:
            out[strat] = {"matched_query_count": 0, "note": "No matched queries."}
            continue

        base_m = [r for r in base_records
                  if r.get("success") and r["query_id"] in matched_ids]
        strat_m = [r for r in s_records
                   if r.get("success") and r["query_id"] in matched_ids]
        base_s = summarize_strategy(base_m)
        strat_s = summarize_strategy(strat_m)

        out[strat] = {
            "matched_query_count": matched_n,
            "latency_mean_pct":  _pct_diff(strat_s["latency_mean_ms"],  base_s["latency_mean_ms"]),
            "total_tokens_pct":  _pct_diff(strat_s["total_tokens"],      base_s["total_tokens"]),
            "est_cost_pct":      _pct_diff(strat_s["estimated_cost_usd_total"],
                                           base_s["estimated_cost_usd_total"]),
            "avg_quality_pct":   _pct_diff(strat_s["avg_quality_score"],  base_s["avg_quality_score"]),
            "success_rate_pct":  _pct_diff(strat_s["success_rate"],        base_s["success_rate"]),
            "route_accuracy_pct": _pct_diff(strat_s["route_accuracy"],     base_s["route_accuracy"]),
        }
    return out


# ---------------------------------------------------------------------------
# Completeness reporting (Phase 11B)
# ---------------------------------------------------------------------------


def _completeness(records: list[dict], queries_path: Path) -> dict:
    """Report how complete the benchmark is per strategy."""
    try:
        with open(queries_path, encoding="utf-8") as f:
            all_ids = {q["id"] for q in json.load(f)["queries"]}
    except (OSError, KeyError):
        all_ids = set()

    strategies = ["fixed_quick", "fixed_balanced", "fixed_reasoning", "neuroute"]
    report = {}
    for s in strategies:
        done = {r["query_id"] for r in records if r.get("strategy") == s}
        missing = sorted(all_ids - done) if all_ids else []
        report[s] = {
            "completed": len(done),
            "total": len(all_ids),
            "missing": missing,
            "complete": len(missing) == 0 and len(all_ids) > 0,
        }
    return report


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------


def analyze(results: dict) -> dict:
    records = results.get("records", [])
    failures = results.get("failures", [])

    strategies = results.get("strategies",
                             ["fixed_quick", "fixed_balanced",
                              "fixed_reasoning", "neuroute"])

    records_by_strat: dict[str, list[dict]] = {s: [] for s in strategies}
    for r in records:
        s = r.get("strategy")
        if s in records_by_strat:
            records_by_strat[s].append(r)

    failure_summary: dict[str, dict] = {}
    for r in failures:
        s = r.get("strategy", "unknown")
        failure_summary.setdefault(s, []).append({
            "query_id": r.get("query_id"),
            "error_category": r.get("error_category"),
        })

    # Per-strategy summaries over ALL their records.
    summaries: dict[str, dict] = {}
    for strat, recs in records_by_strat.items():
        if recs:
            summaries[strat] = summarize_strategy(recs)

    # Matched-query baseline comparisons.
    has_neuroute = bool(records_by_strat.get("neuroute"))
    comparisons: dict[str, dict] = {}
    for baseline in ("fixed_quick", "fixed_balanced", "fixed_reasoning"):
        c = compare_matched(summaries, records_by_strat, baseline)
        # Suppress neuroute comparison if it has no records.
        if not has_neuroute:
            c.pop("neuroute", None)
        if c:
            comparisons[baseline] = c

    # Completeness.
    bench_queries = ROOT / "data" / "benchmark_queries.json"
    completeness = _completeness(records, bench_queries)
    any_incomplete = any(not v["complete"] for v in completeness.values())
    total_expected = len(strategies) * (len(next(iter(
        [{"id": q["id"]} for q in json.load(open(bench_queries, encoding="utf-8"))["queries"]]
        if bench_queries.exists() else []
    ), {"id": None})) if bench_queries.exists() else 0)

    return {
        "mode": results.get("mode"),
        "label": results.get("label"),
        "generated_at": results.get("generated_at"),
        "aborted_reason": results.get("aborted_reason"),
        "adaptive_start_condition": results.get("adaptive_start_condition"),
        "resumed": results.get("resumed", False),
        "total_records": len(records),
        "total_failures": len(failures),
        "attempts_used": results.get("attempts_used"),
        "is_partial": any_incomplete,
        "completeness": completeness,
        "strategy_summaries": summaries,
        "failure_details": failure_summary,
        "baseline_comparisons": comparisons,
        "disclaimers": {
            "simulated": (
                "OFFLINE results are SIMULATED (deterministic fake provider) — "
                "latency, tokens, costs and quality are not live measurements."
            ) if results.get("mode") == "offline" else None,
            "partial": (
                "PARTIAL live results: not all strategies/queries completed. "
                "Comparisons are restricted to matched query IDs only."
            ) if any_incomplete else None,
            "quality": (
                "Quality scores are heuristic structural estimates, "
                "NOT factual accuracy or semantic correctness."
            ),
            "reference": (
                "Reference checks are objective string-containment checks, "
                "available only for queries with reference answers "
                "(5 factual queries). Other queries carry manual evaluation "
                "criteria only."
            ),
            "cost": (
                "Cost figures are ESTIMATES from a provisional pricing snapshot "
                "(Groq models page, 2025-06). NOT actual billing."
            ),
            "causality": (
                "Differences between strategies are observational; no causal "
                "claim of superiority is made without measured support."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_csv(analysis: dict, csv_path: Path) -> Path:
    rows = []
    for strat, s in analysis["strategy_summaries"].items():
        comp = analysis.get("completeness", {}).get(strat, {})
        rows.append({
            "strategy": strat,
            "n": s.get("n"),
            "success_count": s.get("success_count"),
            "complete": comp.get("complete"),
            "latency_mean_ms": s.get("latency_mean_ms"),
            "latency_median_ms": s.get("latency_median_ms"),
            "latency_p95_ms": s.get("latency_p95_ms"),
            "total_tokens": s.get("total_tokens"),
            "avg_tokens": s.get("avg_tokens"),
            "est_cost_usd_total": s.get("estimated_cost_usd_total"),
            "est_cost_usd_avg": s.get("estimated_cost_usd_avg"),
            "cost_coverage": s.get("cost_coverage"),
            "avg_quality_score": s.get("avg_quality_score"),
            "quality_pass_rate": s.get("quality_pass_rate"),
            "success_rate": s.get("success_rate"),
            "escalation_rate": s.get("escalation_rate"),
            "promotion_rate": s.get("promotion_rate"),
            "route_accuracy": s.get("route_accuracy"),
            "reference_correct_rate": s.get("reference_correct_rate"),
        })
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return csv_path


def print_report(analysis: dict) -> None:
    mode = analysis.get("mode", "?")
    partial = analysis.get("is_partial", False)
    print("=" * 70)
    print(f"  Benchmark analysis — mode: {mode.upper()}"
          + ("  [PARTIAL]" if partial else "")
          + ("  [RESUMED]" if analysis.get("resumed") else ""))
    print("=" * 70)
    if analysis.get("aborted_reason"):
        print(f"  ! {analysis['aborted_reason']}")

    # Completeness table
    if partial:
        print("\nCompleteness:")
        for s, c in analysis.get("completeness", {}).items():
            status = "complete" if c["complete"] else f"incomplete ({c['completed']}/{c['total']})"
            if c.get("missing"):
                status += f" missing: {c['missing'][:5]}"
            print(f"  {s:18s} {status}")

    # Failures
    if analysis.get("total_failures", 0) > 0:
        print(f"\nFailures ({analysis['total_failures']} total):")
        for s, fl in analysis.get("failure_details", {}).items():
            cats = {}
            for f in fl:
                cats[f.get("error_category", "?")] = \
                    cats.get(f.get("error_category", "?"), 0) + 1
            print(f"  {s:18s} {cats}")

    # Strategy summary table
    hdr = (f"{'strategy':18s} {'n':>4} {'ok':>4} {'lat_ms':>8} "
           f"{'p95':>8} {'tokens':>8} {'cost$':>9} {'qual':>5} "
           f"{'pass%':>6} {'succ%':>6} {'route%':>7}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for strat, s in analysis["strategy_summaries"].items():
        lat = f"{s['latency_mean_ms']:.0f}" if s.get("latency_mean_ms") is not None else "N/A"
        p95 = f"{s['latency_p95_ms']:.0f}" if s.get("latency_p95_ms") is not None else "N/A"
        tok = f"{s['total_tokens']:.0f}" if s.get("total_tokens") is not None else "N/A"
        cost = f"{s['estimated_cost_usd_total']:.4f}" if s.get("estimated_cost_usd_total") is not None else "N/A"
        qual = f"{s['avg_quality_score']:.2f}" if s.get("avg_quality_score") is not None else "N/A"
        qp = f"{s['quality_pass_rate']*100:.0f}" if s.get("quality_pass_rate") is not None else "N/A"
        sc = f"{s['success_rate']*100:.0f}" if s.get("success_rate") is not None else "N/A"
        rt = f"{s['route_accuracy']*100:.0f}" if s.get("route_accuracy") is not None else "N/A"
        ok = str(s.get("success_count", "?"))
        print(f"{strat:18s} {str(s.get('n','?')):>4} {ok:>4} {lat:>8} "
              f"{p95:>8} {tok:>8} {cost:>9} {qual:>5} {qp:>6} {sc:>6} {rt:>7}")

    print("\nBaseline comparisons (matched-query only; % diff vs baseline):")
    for baseline, comps in analysis.get("baseline_comparisons", {}).items():
        if not comps:
            continue
        print(f"\n  vs {baseline}:")
        for strat, c in comps.items():
            if "note" in c:
                print(f"    {strat:18s} {c['note']}")
                continue
            mn = c.get("matched_query_count", "?")
            parts = []
            for k, label in [("latency_mean_pct", "latency"),
                              ("total_tokens_pct", "tokens"),
                              ("est_cost_pct", "cost"),
                              ("avg_quality_pct", "quality")]:
                v = c.get(k)
                parts.append(f"{label}: {v:+.1f}%" if v is not None else f"{label}: N/A")
            print(f"    {strat:18s} [n={mn}]  " + "  ".join(parts))

    print("\nDisclaimers:")
    for k, v in analysis.get("disclaimers", {}).items():
        if v:
            print(f"  [{k}] {v}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze benchmark results")
    parser.add_argument("results", nargs="?", type=Path,
                        default=BENCH / "results_offline.json")
    parser.add_argument("--out-prefix", type=Path, default=None)
    args = parser.parse_args()

    if not args.results.exists():
        sys.exit(f"Results file not found: {args.results}\n"
                 f"Run scripts/run_benchmark.py first.")

    with open(args.results, encoding="utf-8") as f:
        results = json.load(f)

    analysis = analyze(results)
    mode = analysis.get("mode", "offline")
    prefix = args.out_prefix or (BENCH / f"summary_{mode}")
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    export_csv(analysis, csv_path)

    print_report(analysis)
    print(f"\nSummary JSON -> {json_path}")
    print(f"Summary CSV  -> {csv_path}")


if __name__ == "__main__":
    main()
