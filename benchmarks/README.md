# NeuroRoute Comparative Benchmarks

## What is benchmarked

Four routing strategies execute the **same 15 queries** (5 LOW / 5 MEDIUM /
5 HIGH complexity; factual, coding, mathematics, reasoning and explanation
tasks — see `data/benchmark_queries.json`):

| Strategy | Routing | Escalation | Adaptive |
|---|---|---|---|
| `fixed_quick` | Always QUICK | disabled | disabled |
| `fixed_balanced` | Always BALANCED | disabled | disabled |
| `fixed_reasoning` | Always REASONING | disabled | disabled |
| `neuroute` | Full pipeline (hybrid classifier → routing) | enabled (max 1) | enabled (cold start) |

All strategies share the same provider interface, quality verification,
and cost estimation. Generation settings are identical per route (same
system prompt, same per-route `max_tokens`) — fixed strategies simply
force the route, so the only difference is which tier answers each query.

## Running

```powershell
# OFFLINE (default) — deterministic fake provider, zero quota:
d:\NeuroRoute\.venv\Scripts\python.exe scripts\run_benchmark.py
d:\NeuroRoute\.venv\Scripts\python.exe scripts\analyze_benchmark.py

# LIVE — real Groq inference, requires explicit authorization:
d:\NeuroRoute\.venv\Scripts\python.exe scripts\run_benchmark.py --live
# then confirm 'yes' at the prompt
d:\NeuroRoute\.venv\Scripts\python.exe scripts\analyze_benchmark.py benchmarks\results_live.json
```

## Live-mode safeguards

- Requires typing `yes` at an explicit authorization prompt.
- Sequential execution; automatic provider retries **disabled**.
- Hard cap of **75 logical inference attempts** per run.
- Stops gracefully on quota / authentication / rate-limit errors and
  **saves partial results**.
- Never upgrades billing; costs are the ordinary API rates.
- Uses an **isolated benchmark database** (`benchmarks/benchmark.db`);
  the production `neuroroute.db` and live adaptive learning are never
  touched by benchmark or simulated records.

## Adaptive-history starting condition

Every benchmark run starts from an **empty, isolated benchmark database**
(documented cold start). In a cold-start run the adaptive layer retains
the baseline route for every query — the `neuroute` strategy therefore
exercises the *baseline policy + quality-driven escalation* path. This is
reported honestly in `adaptive_start_condition` in the results JSON.

## Outputs

| File | Contents |
|---|---|
| `results_offline.json` / `results_live.json` | Raw per-query, per-strategy records (route, model, attempts, latency, tokens, cost, quality, escalation, promotion, reference check) |
| `summary_offline.json` / `summary_live.json` | Per-strategy aggregates + percentage differences vs each fixed baseline |
| `summary_offline.csv` / `summary_live.csv` | Same summary as CSV |
| `classifier_eval_results.json` | Phase 11 classifier-mode evaluation (heuristic / ML / hybrid) |
| `benchmark.db` | Isolated benchmark database (recreated per run; git-ignored) |

## Interpretation rules — read before citing numbers

1. **Offline results are SIMULATED.** They use a deterministic fake
   provider; latency, tokens, costs and quality scores are not live
   measurements. They demonstrate the *machinery*, not real performance.
2. **Quality ≠ correctness.** The quality score is a heuristic structural
   estimate. Objective reference checks (string containment) exist only
   for the 5 factual queries; the other 10 carry manual evaluation criteria.
3. **Cost is an ESTIMATE.** Prices are a provisional 2025-06 snapshot of
   the Groq models page; older model cards show conflicting GPT-OSS prices.
   Costs are not actual billing.
4. **No causal claims.** Strategy differences are observational. Do not
   claim NeuroRoute is superior unless live, reference-checked results
   support it — offline simulated numbers never can.
