"""
NeuroRoute Streamlit Dashboard – Phase 6.

A dark-themed, professional frontend for the NeuroRoute inference
architecture.  Two tabs:

* **Playground** — submit a query, watch the routing pipeline, read the
  AI response, inspect routing metadata and measured metrics.
* **Analytics** — session-scoped statistics computed from real responses.

Run with::

    streamlit run frontend/app.py

The backend URL is configurable via the ``NEUROROUTE_BACKEND_URL``
environment variable or the sidebar input.

Security notes
--------------
* The frontend talks *only* to the FastAPI backend.  It has no knowledge of
  provider credentials and never reads .env.
* User input and AI-generated text are rendered through ``st.markdown``
  with ``unsafe_allow_html`` disabled (the default), so raw HTML is
  escaped.  Custom HTML is used exclusively for our own static cards.
"""

import os
import sys

import streamlit as st
import pandas as pd

# Make the `frontend` package importable when running from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frontend.api import (  # noqa: E402
    BackendError,
    BackendRateLimitError,
    BackendRequestError,
    BackendTimeoutError,
    BackendUnavailableError,
    NeuroRouteClient,
)
from frontend.helpers import (  # noqa: E402
    EXAMPLE_QUERIES,
    classifier_source_label,
    complexity_color,
    fmt,
    fmt_cost,
    fmt_ms,
    fmt_probability,
    fmt_quality_score,
    fmt_tokens,
    inference_source_badge,
    quality_status_color,
    route_color,
    session_stats,
)

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title       = "NeuroRoute",
    page_icon        = "🧭",
    layout           = "wide",
    initial_sidebar_state = "expanded",
)

# ---------------------------------------------------------------------------
# CSS — metric cards, pipeline, badges (our own static styles only)
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
    /* Page background */
    .stApp { background: #0b1120; }

    /* Metric card */
    .nr-card {
        background: linear-gradient(145deg, #131c31, #0f1729);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 6px;
    }
    .nr-card .label {
        color: #94a3b8;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-weight: 600;
    }
    .nr-card .value {
        color: #e2e8f0;
        font-size: 1.55rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .nr-card .sub {
        color: #64748b;
        font-size: 0.75rem;
        margin-top: 2px;
    }

    /* Pipeline step */
    .nr-step {
        background: #131c31;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 10px 8px;
        text-align: center;
    }
    .nr-step .title {
        font-size: 0.7rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }
    .nr-step .body {
        font-size: 0.85rem;
        color: #e2e8f0;
        margin-top: 4px;
        font-weight: 600;
    }
    .nr-arrow {
        text-align: center;
        color: #475569;
        font-size: 1.2rem;
        padding-top: 14px;
    }

    /* Badge */
    .nr-badge {
        display: inline-block;
        border-radius: 999px;
        padding: 3px 12px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
</style>
"""


# ---------------------------------------------------------------------------
# Cached health check (refreshed at most every 30 s)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=30, show_spinner=False)
def fetch_health(base_url: str) -> dict:
    """GET /health, cached for 30 s to avoid hammering the backend."""
    client = NeuroRouteClient(base_url=base_url, timeout=5)
    return client.health()


# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------

def init_state() -> None:
    defaults = {
        "history":     [],   # list of successful chat responses
        "last_result": None, # most recent chat response dict
        "last_query":  "",   # query that produced last_result
        "triggered":   False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# Small render helpers
# ---------------------------------------------------------------------------

def metric_card(label: str, value: str, sub: str = "") -> str:
    """Return the HTML for one metric card (static content only)."""
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return (
        f'<div class="nr-card">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f'{sub_html}</div>'
    )


def pipeline_row(result: dict) -> None:
    """Render the Query → Analyzer → Router → Model → Response pipeline."""
    route     = (result.get("selected_route") or "—").upper()
    task      = (result.get("task_type") or "—").title()
    complexity = result.get("complexity") or "—"
    model_id  = result.get("model_id") or (result.get("model_tier") or "—").title()
    provider  = result.get("provider") or "—"
    r_color   = route_color(result.get("selected_route"))
    c_color   = complexity_color(complexity)

    col_a, arrow1, col_b, arrow2, col_c, arrow3, col_d, arrow4, col_e = st.columns(
        [2.2, 0.4, 2.2, 0.4, 2.2, 0.4, 2.4, 0.4, 2.2]
    )

    with col_a:
        st.markdown(
            f'<div class="nr-step"><div class="title">Query</div>'
            f'<div class="body" style="color:#e2e8f0;">📝 User input</div></div>'
            f'<div class="nr-step" style="margin-top:6px;"><div class="title">Analyzer</div>'
            f'<div class="body">{task}</div></div>',
            unsafe_allow_html=True,
        )
    with arrow1:
        st.markdown('<div class="nr-arrow">➜</div>', unsafe_allow_html=True)
    with col_b:
        st.markdown(
            f'<div class="nr-step"><div class="title">Complexity</div>'
            f'<div class="body" style="color:{c_color};">{complexity}</div></div>',
            unsafe_allow_html=True,
        )
    with arrow2:
        st.markdown('<div class="nr-arrow">➜</div>', unsafe_allow_html=True)
    with col_c:
        st.markdown(
            f'<div class="nr-step"><div class="title">Routing Engine</div>'
            f'<div class="body" style="color:{r_color};">{route}</div></div>',
            unsafe_allow_html=True,
        )
    with arrow3:
        st.markdown('<div class="nr-arrow">➜</div>', unsafe_allow_html=True)
    with col_d:
        st.markdown(
            f'<div class="nr-step"><div class="title">Selected Model</div>'
            f'<div class="body" style="color:{r_color};">{model_id}</div>'
            f'<div class="sub" style="color:#64748b;font-size:0.7rem;">'
            f'provider: {provider}</div></div>',
            unsafe_allow_html=True,
        )
    with arrow4:
        st.markdown('<div class="nr-arrow">➜</div>', unsafe_allow_html=True)
    with col_e:
        badge = inference_source_badge(result.get("is_mock"))
        badge_color = "#f59e0b" if result.get("is_mock") else "#22c55e"
        st.markdown(
            f'<div class="nr-step"><div class="title">Response</div>'
            f'<div class="body" style="color:#e2e8f0;">✅ Generated</div>'
            f'<span class="nr-badge" style="background:{badge_color}22;'
            f'color:{badge_color};margin-top:6px;">{badge}</span></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Playground tab
# ---------------------------------------------------------------------------

def render_playground(client: NeuroRouteClient) -> None:
    st.header("🧭 Playground", anchor=False)
    st.caption("Submit a query and watch NeuroRoute classify, route and answer it.")

    # --- Example queries -------------------------------------------------
    st.subheader("Example queries", anchor=False)
    ex_cols = st.columns(len(EXAMPLE_QUERIES))
    for col, example in zip(ex_cols, EXAMPLE_QUERIES):
        if col.button(example["label"], use_container_width=True, key=f"ex_{example['complexity']}"):
            st.session_state["query_input"]  = example["query"]
            st.session_state["triggered"]   = True
            st.rerun()

    # --- Query input -----------------------------------------------------
    query = st.text_area(
        "Your query",
        value=st.session_state.get("query_input", ""),
        height=110,
        placeholder="e.g. Explain how transformer attention works…",
        key="query_area",
        label_visibility="collapsed",
    )

    run_clicked = st.button(
        "🚀 Run Inference",
        type="primary",
        use_container_width=True,
        disabled=not query.strip(),
    )

    if run_clicked:
        st.session_state["triggered"]  = True
        st.session_state["last_query"] = query

    # --- Execute ---------------------------------------------------------
    if st.session_state.get("triggered") and query.strip():
        st.session_state["triggered"] = False
        with st.spinner("Analyzing → routing → generating…"):
            try:
                result = client.chat(query.strip())
                st.session_state["last_result"] = result
                st.session_state["last_query"]  = query.strip()
                if isinstance(result, dict) and "response" in result:
                    st.session_state["history"].append(result)
            except BackendUnavailableError as exc:
                st.error(f"Backend unavailable: {exc}")
                st.session_state["last_result"] = None
            except BackendTimeoutError as exc:
                st.error(f"Request timed out: {exc}")
                st.session_state["last_result"] = None
            except BackendRateLimitError as exc:
                st.warning(f"Rate limited / provider failure: {exc}")
                st.session_state["last_result"] = None
            except BackendRequestError as exc:
                st.error(f"Bad request: {exc}")
                st.session_state["last_result"] = None
            except BackendError as exc:
                st.error(f"Backend error: {exc}")
                st.session_state["last_result"] = None

    elif st.session_state.get("triggered") and not query.strip():
        st.session_state["triggered"] = False
        st.warning("Please enter a non-empty query.")

    # --- Result ----------------------------------------------------------
    result = st.session_state.get("last_result")
    if result:
        st.divider()
        render_result(result)
    elif not st.session_state.get("history"):
        st.info("Run an inference to see the routing pipeline and response here.")


def render_benchmark_section(client: "NeuroRouteClient") -> None:
    """
    Phase 11 — Benchmark Comparison section.

    Loads SAVED benchmark results from the backend (no provider calls).
    Displays strategy comparisons for latency, tokens, cost, quality and
    success rate, plus mode, sample size and limitations.
    """
    import requests as _req
    try:
        _resp = _req.get(f"{client.base_url}/analytics/benchmark", timeout=10)
        if _resp.status_code != 200:
            return
        data = _resp.json()
    except Exception:
        return

    st.subheader("🏁 Benchmark Comparison", anchor=False)

    available = data.get("available", [])
    if not available:
        st.info(
            "No saved benchmark results yet. Generate them with "
            "`python scripts/run_benchmark.py` (offline, default — simulated) "
            "or `--live` (real inference, explicit authorization required)."
        )
        return

    mode_choice = st.radio(
        "Mode", available, horizontal=True, label_visibility="collapsed",
        key="bench_mode",
    )
    summary = data.get(mode_choice)
    if not summary:
        st.warning(f"No {mode_choice} summary available.")
        return

    is_simulated = mode_choice == "offline"
    mode_badge_color = "#f59e0b" if is_simulated else "#22c55e"
    st.markdown(
        f'<span class="nr-badge" style="background:{mode_badge_color}22;'
        f'color:{mode_badge_color};">{("SIMULATED — offline" if is_simulated else "LIVE")}</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Sample size: {summary.get('total_records', '?')} records · "
        f"Attempts: {summary.get('attempts_used', '?')} · "
        f"15 queries × 4 strategies"
    )

    summaries = summary.get("strategy_summaries", {})
    if not summaries:
        st.info("No strategy summaries in the saved results.")
        return

    import pandas as pd
    rows = []
    for strat, s in summaries.items():
        rows.append({
            "strategy":    strat,
            "latency (ms, mean)": round(s["latency_mean_ms"], 1) if s.get("latency_mean_ms") is not None else None,
            "latency P95": round(s["latency_p95_ms"], 1) if s.get("latency_p95_ms") is not None else None,
            "total tokens": s.get("total_tokens"),
            "est. cost ($)": round(s["estimated_cost_usd_total"], 5) if s.get("estimated_cost_usd_total") is not None else None,
            "avg quality":  round(s["avg_quality_score"], 2) if s.get("avg_quality_score") is not None else None,
            "pass %":       round(s["quality_pass_rate"] * 100, 0) if s.get("quality_pass_rate") is not None else None,
            "success %":    round(s["success_rate"] * 100, 0) if s.get("success_rate") is not None else None,
            "route acc %":  round(s["route_accuracy"] * 100, 0) if s.get("route_accuracy") is not None else None,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # NeuroRoute vs fixed_reasoning comparison (the interesting one)
    comps = (summary.get("baseline_comparisons", {}).get("fixed_reasoning", {})
             or {}).get("neuroute")
    if comps:
        c1, c2, c3, c4 = st.columns(4)
        def _delta(v):
            return f"{v:+.1f}%" if v is not None else "N/A"
        with c1:
            st.markdown(metric_card("Latency vs REASONING", _delta(comps.get("latency_mean_pct")),
                                    "lower is better"), unsafe_allow_html=True)
        with c2:
            st.markdown(metric_card("Tokens vs REASONING", _delta(comps.get("total_tokens_pct")),
                                    "lower is better"), unsafe_allow_html=True)
        with c3:
            st.markdown(metric_card("Quality vs REASONING", _delta(comps.get("avg_quality_pct")),
                                    "equal is ideal"), unsafe_allow_html=True)
        with c4:
            st.markdown(metric_card("Success vs REASONING", _delta(comps.get("success_rate_pct")),
                                    ""), unsafe_allow_html=True)

    st.caption(
        "⚠️ Limitations: " + (
            "OFFLINE results are **simulated** (deterministic fake provider) — "
            "latency, tokens, costs and quality are not live measurements. "
            if is_simulated else
            "LIVE results use real inference; costs are **estimates**, not billing. "
        ) +
        "Quality scores are heuristic structural estimates, not factual accuracy. "
        "Adaptive routing starts cold (empty benchmark DB) in every run. "
        "No causal superiority claim is made without measured support."
    )


def render_adaptive_panel(result: dict) -> None:
    """
    Phase 10 adaptive routing detail panel.

    Shows baseline route, adaptive route, sample count, decision reason
    and historical evidence.  Renders only when adaptive metadata exists.
    """
    if result.get("adaptive_applied") is None and result.get("adaptive_reason") is None:
        return  # adaptive routing not active for this request

    applied     = bool(result.get("adaptive_applied"))
    base_route  = result.get("baseline_route") or "—"
    ad_route    = result.get("adaptive_route") or "—"
    samples     = result.get("adaptive_sample_count")
    reason      = result.get("adaptive_reason") or "—"

    with st.expander(
        f"🧠 Adaptive routing  {'· ⬆️ promoted' if applied else '· baseline kept'}",
        expanded=applied,
    ):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                metric_card(
                    "Baseline route",
                    f'<span style="color:{route_color(base_route)};">'
                    f'{base_route.upper()}</span>',
                    "deterministic policy",
                ),
                unsafe_allow_html=True,
            )
        with c2:
            badge_color = "#22c55e" if applied else "#64748b"
            st.markdown(
                metric_card(
                    "Adaptive route",
                    f'<span style="color:{route_color(ad_route)};">'
                    f'{ad_route.upper()}</span>',
                    "applied" if applied else "unchanged",
                ),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                metric_card(
                    "Sample count",
                    str(samples) if samples is not None else "N/A",
                    "historical observations",
                ),
                unsafe_allow_html=True,
            )

        st.caption(f"**Decision:** {reason}")

        stats = result.get("adaptive_statistics")
        if isinstance(stats, dict) and stats:
            import pandas as pd
            st.markdown("**Historical evidence** (live, non-mock attempts):")
            rows = []
            for route_name, s in stats.items():
                rows.append({
                    "route":          route_name,
                    "samples":        s.get("sample_count", 0),
                    "pass_rate":      f"{s['quality_pass_rate']*100:.0f}%" if s.get("quality_pass_rate") is not None else "N/A",
                    "avg_quality":    f"{s['avg_quality_score']:.2f}" if s.get("avg_quality_score") is not None else "N/A",
                    "avg_latency":    fmt_ms(s.get("avg_latency_ms")),
                    "escalation":     f"{s['escalation_rate']*100:.0f}%" if s.get("escalation_rate") is not None else "N/A",
                    "helpful":        f"{s['helpful_rate']*100:.0f}%" if s.get("helpful_rate") is not None else "N/A",
                    "feedback_n":    s.get("feedback_count", 0),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.caption(
            "ℹ️ Adaptive decisions use deterministic threshold rules over "
            "observational statistics. They are NOT reinforcement learning "
            "and NOT proof of causal improvement."
        )


def render_adaptive_analytics_section(client: "NeuroRouteClient") -> None:
    """
    Adaptive Intelligence analytics section (Phase 10).

    Reads GET /analytics/adaptive and shows promotion rate, cold-start
    status, task-specific model performance, and feedback stats.
    """
    import requests as _req
    try:
        _resp = _req.get(f"{client.base_url}/analytics/adaptive", timeout=10)
        if _resp.status_code != 200:
            return
        data = _resp.json()
    except Exception:
        return

    st.subheader("🧠 Adaptive Intelligence", anchor=False)

    cold = data.get("cold_start", True)
    if cold:
        st.info(
            "❄️ **Cold start** — fewer than 10 live inferences recorded. "
            "Adaptive routing retains the baseline route until enough "
            "comparable observations exist."
        )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            metric_card("Adaptive decisions", str(data.get("adaptive_decision_count", 0))),
            unsafe_allow_html=True,
        )
    with m2:
        pr = data.get("promotion_rate")
        st.markdown(
            metric_card(
                "Promotion rate",
                f"{pr*100:.1f}%" if pr is not None else "N/A",
                "routes promoted one tier",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        fb = data.get("feedback_stats", {})
        st.markdown(
            metric_card(
                "User feedback",
                str(fb.get("total", 0)),
                f"👍 {fb.get('helpful', 0)} · 👎 {fb.get('not_helpful', 0)}",
            ),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            metric_card(
                "Cold start",
                "YES" if cold else "No",
                "≥10 live obs required",
            ),
            unsafe_allow_html=True,
        )

    # Task-specific model performance
    task_perf = data.get("task_route_performance") or {}
    if task_perf:
        import pandas as pd
        st.markdown("**Task × route performance** (live attempts):")
        rows = []
        for task, routes in task_perf.items():
            for route, s in routes.items():
                rows.append({
                    "task_type":   task,
                    "route":       route,
                    "observations": s.get("n", 0),
                    "avg_quality": f"{s['avg_quality']:.2f}" if s.get("avg_quality") is not None else "N/A",
                    "avg_latency": fmt_ms(s.get("avg_latency_ms")),
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Route-level quality pass rates
    route_stats = data.get("route_stats") or {}
    if route_stats:
        import pandas as pd
        st.markdown("**Historical quality pass rates by route:**")
        rows = []
        for route, s in route_stats.items():
            rows.append({
                "route":     route,
                "samples":   s.get("sample_count", 0),
                "pass_rate": f"{s['quality_pass_rate']*100:.0f}%" if s.get("quality_pass_rate") is not None else "N/A",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if data.get("disclaimer"):
        st.caption(data["disclaimer"])


def render_quality_panel(result: dict) -> None:
    """
    Compact Phase 8 quality verification and escalation panel.

    Only renders when quality metadata is present (skipped for mock-only
    responses with no verifier active).

    Quality scores are heuristic structural estimates — NOT factual accuracy,
    semantic correctness, or calibrated confidence.
    """
    q_status = result.get("quality_status")
    if q_status is None:
        return

    q_score   = result.get("quality_score")
    q_signals = result.get("quality_signals") or {}
    esc_count = result.get("escalation_count")
    esc_reason = result.get("escalation_reason") or "—"
    init_route = result.get("initial_route") or "—"
    fin_route  = result.get("final_route")  or result.get("selected_route") or "—"
    history    = result.get("attempt_history") or []

    status_color = quality_status_color(q_status)

    with st.expander(
        f"🔍 Quality verification  ·  "
        f"{'⬆️ Escalated' if esc_count else ''}  "
        f"{fmt_quality_score(q_score)} {'✅' if q_status == 'pass' else ('⚠️' if q_status == 'fail' else 'ℹ️')}",
        expanded=bool(esc_count),
    ):
        # --- Top row: score + status + routes ---
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                metric_card(
                    "Quality score",
                    f'<span style="color:{status_color};">'
                    f'{fmt_quality_score(q_score)}</span>',
                    "heuristic estimate, NOT factual accuracy",
                ),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                metric_card(
                    "Status",
                    f'<span style="color:{status_color};">'
                    f'{(q_status or "—").upper()}</span>',
                    "pass ≥ 0.70 threshold",
                ),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                metric_card(
                    "Initial route",
                    f'<span style="color:{route_color(init_route)};">'
                    f'{init_route.upper()}</span>',
                    "first attempt",
                ),
                unsafe_allow_html=True,
            )
        with c4:
            escalated = esc_count and esc_count > 0
            fin_color = route_color(fin_route)
            st.markdown(
                metric_card(
                    "Final route",
                    f'<span style="color:{fin_color};">'
                    f'{fin_route.upper()}</span>',
                    f"{'↑ escalated' if escalated else 'no change'}",
                ),
                unsafe_allow_html=True,
            )

        # --- Escalation reason ---
        if esc_reason and esc_reason != "—":
            st.caption(f"**Escalation:** {esc_reason}")

        # --- Quality signals ---
        if q_signals and q_status != "skip":
            fired   = [s for s, v in q_signals.items() if v]
            ok_sigs = [s for s, v in q_signals.items() if not v]
            if fired:
                st.markdown(
                    "**Signals fired:** "
                    + " · ".join(
                        f'<span style="color:#ef4444;">{s}</span>'
                        for s in fired
                    ),
                    unsafe_allow_html=True,
                )
            if ok_sigs:
                st.markdown(
                    "**Signals clear:** "
                    + " · ".join(
                        f'<span style="color:#22c55e;">{s}</span>'
                        for s in ok_sigs
                    ),
                    unsafe_allow_html=True,
                )

        # --- Attempt history table ---
        if len(history) > 1:
            st.markdown("**Attempt history:**")
            import pandas as pd
            rows = []
            for a in history:
                rows.append({
                    "#":          a.get("attempt", "?"),
                    "route":      a.get("route", "—"),
                    "model_id":   (a.get("model_id") or "N/A")[:30],
                    "quality":    fmt_quality_score(a.get("quality_score")),
                    "status":     a.get("quality_status") or "—",
                    "latency_ms": fmt_ms(a.get("latency_ms")),
                    "tokens":     fmt_tokens(a.get("total_tokens")),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.caption(
            "⚠️ Quality score is a heuristic structural estimate based on "
            "response length, overlap with query keywords, truncation, code "
            "block completeness and repetition. It is NOT factual accuracy, "
            "semantic correctness, or calibrated confidence."
        )

        if q_status == "skip":
            st.info(
                "Quality verification was skipped for this response "
                "(mock provider active — structural signals are not meaningful "
                "on simulated templates)."
            )


def render_classification_panel(result: dict) -> None:
    """
    Render the Phase 7C hybrid classifier detail panel.

    Shows both heuristic and ML predictions, the final complexity decision,
    the probability distribution (clearly labelled as uncalibrated scores),
    classification latency, and the decision explanation.

    Only renders when classifier metadata is present in the response.
    Safe to call with a pure-heuristic or mock response — degrades to nothing.
    """
    # Only show when hybrid metadata is present
    mode = result.get("classifier_mode")
    if mode is None:
        return

    with st.expander("🤖 Classifier detail (Phase 7C)", expanded=False):
        c1, c2, c3 = st.columns(3)

        h_comp = result.get("heuristic_complexity") or "N/A"
        ml_comp = result.get("ml_complexity") or "N/A"
        final   = result.get("complexity") or "N/A"
        source  = result.get("classification_source") or "—"
        ml_avail = result.get("ml_available")

        with c1:
            st.markdown(
                metric_card(
                    "Heuristic",
                    f'<span style="color:{complexity_color(h_comp)};">{h_comp}</span>',
                    "rule-based prediction",
                ),
                unsafe_allow_html=True,
            )
        with c2:
            ml_color = complexity_color(ml_comp) if ml_comp != "N/A" else "#64748b"
            ml_note  = "unavailable" if ml_avail is False else "ML prediction"
            st.markdown(
                metric_card(
                    "ML Model",
                    f'<span style="color:{ml_color};">{ml_comp}</span>',
                    ml_note,
                ),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                metric_card(
                    "Final (hybrid)",
                    f'<span style="color:{complexity_color(final)};">{final}</span>',
                    classifier_source_label(source),
                ),
                unsafe_allow_html=True,
            )

        # --- Probability bar ---
        probs = result.get("ml_probabilities")
        ml_p  = result.get("ml_probability")
        if probs and isinstance(probs, dict):
            st.markdown(
                "**ML class scores** — "
                "*uncalibrated decision scores, NOT calibrated confidence values*",
                help=(
                    "These probabilities come from the softmax output of LogisticRegression. "
                    "A score of 0.70 does not mean the prediction is correct 70% of the time. "
                    "They are relative certainty signals only."
                ),
            )
            bar_cols = st.columns(3)
            for col, tier in zip(bar_cols, ["LOW", "MEDIUM", "HIGH"]):
                p = probs.get(tier, 0.0)
                col.metric(
                    tier,
                    fmt_probability(p),
                    delta=None,
                )
                col.progress(min(1.0, max(0.0, float(p))))
            st.caption(
                "⚠️ These are uncalibrated model scores (not calibrated probabilities). "
                f"Threshold used: 0.50 · Max score: {fmt_probability(ml_p)}"
            )
        elif ml_avail is False:
            st.info("ML model unavailable — running in heuristic fallback mode.")

        # --- Classification latency & reason ---
        lat = result.get("classification_latency_ms")
        reason = result.get("classification_reason")
        st_col1, st_col2 = st.columns([1, 3])
        with st_col1:
            st.markdown(
                metric_card(
                    "Classification latency",
                    fmt_ms(lat),
                    "analysis step only",
                ),
                unsafe_allow_html=True,
            )
        with st_col2:
            st.markdown(
                metric_card(
                    "Decision",
                    f'<span style="font-size:0.9rem;font-weight:500;">{reason or "N/A"}</span>',
                    "",
                ),
                unsafe_allow_html=True,
            )

        # Mode badge
        mode_colors = {"heuristic": "#22c55e", "ml": "#38bdf8", "hybrid": "#a855f7"}
        mc = mode_colors.get(mode, "#64748b")
        st.markdown(
            f'<span class="nr-badge" style="background:{mc}22;color:{mc};">'
            f'mode: {mode}</span>',
            unsafe_allow_html=True,
        )


def render_result(result: dict) -> None:
    """Render the full inference result: pipeline, response, metadata, metrics."""
    route       = result.get("selected_route") or "—"
    r_color     = route_color(route)
    badge       = inference_source_badge(result.get("is_mock"))
    badge_color = "#f59e0b" if result.get("is_mock") else "#22c55e"

    # --- Pipeline ---------------------------------------------------------
    st.subheader("Routing pipeline", anchor=False)
    pipeline_row(result)

    st.divider()

    # --- Response ---------------------------------------------------------
    st.subheader("AI Response", anchor=False)
    st.markdown(
        f'<span class="nr-badge" style="background:{badge_color}22;'
        f'color:{badge_color};">{badge} · route: {route}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("")  # spacing
    # Rendered with default-safe markdown: raw HTML in the response is
    # escaped, and $...$ / $$...$$ LaTeX is rendered natively by Streamlit.
    st.markdown(result.get("response") or "*(empty response)*")

    # Phase 6.1: warn when the model hit its completion token limit.
    if result.get("is_truncated"):
        st.warning(
            "⚠️ **Incomplete answer** — this response reached its completion "
            "token limit and was cut off. Re-run the query, or phrase it more "
            "narrowly, to get the remaining part. (No automatic retry was "
            "performed to avoid consuming extra API quota.)"
        )

    # Phase 8 — quality verification and escalation panel
    render_quality_panel(result)

    # Phase 10 — adaptive routing panel
    render_adaptive_panel(result)

    st.divider()

    # --- Routing metadata -------------------------------------------------
    st.subheader("Routing metadata", anchor=False)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            metric_card("Task type", (result.get("task_type") or "N/A").title()),
            unsafe_allow_html=True,
        )
    with m2:
        complexity = result.get("complexity") or "N/A"
        st.markdown(
            metric_card(
                "Complexity",
                f'<span style="color:{complexity_color(complexity)};">{complexity}</span>',
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            metric_card(
                "Selected route",
                f'<span style="color:{r_color};">{(route or "N/A").upper()}</span>',
            ),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            metric_card("Provider", result.get("provider") or "N/A"),
            unsafe_allow_html=True,
        )

    st.markdown(
        metric_card(
            "Model ID",
            result.get("model_id") or "N/A (mock provider)",
            "specific model that produced this response",
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Routing reason"):
        st.markdown(result.get("routing_reason") or "N/A")

    # Phase 7C — hybrid classifier detail
    render_classification_panel(result)

    st.divider()

    # --- Metrics ----------------------------------------------------------
    st.subheader("Inference metrics", anchor=False)
    lat1, lat2 = st.columns(2)
    with lat1:
        st.markdown(
            metric_card(
                "Provider latency",
                fmt_ms(result.get("provider_latency_ms")),
                "measured around the provider API call",
            ),
            unsafe_allow_html=True,
        )
    with lat2:
        st.markdown(
            metric_card(
                "Total pipeline latency",
                fmt_ms(result.get("total_latency_ms")),
                "analysis + routing + generation",
            ),
            unsafe_allow_html=True,
        )

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(
            metric_card("Prompt tokens", fmt_tokens(result.get("prompt_tokens"))),
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            metric_card("Completion tokens", fmt_tokens(result.get("completion_tokens"))),
            unsafe_allow_html=True,
        )
    with t3:
        st.markdown(
            metric_card("Total tokens", fmt_tokens(result.get("total_tokens"))),
            unsafe_allow_html=True,
        )

    if result.get("is_mock"):
        st.caption(
            "ℹ️ This is a simulated response from the mock provider — "
            "token and latency metrics are unavailable (shown as N/A)."
        )
    else:
        st.caption("✅ Live AI inference — metrics reported by the provider.")


# ---------------------------------------------------------------------------
# Analytics tab
# ---------------------------------------------------------------------------

def render_analytics(client: "NeuroRouteClient") -> None:
    st.header("📊 Analytics", anchor=False)
    st.caption("Persistent statistics from the backend database (all sessions).")

    # --- Source toggle ---
    source = st.radio(
        "Data source",
        ["All requests", "Live only (non-mock)", "Mock only"],
        horizontal=True,
        label_visibility="collapsed",
    )
    is_mock_filter: "Optional[bool]" = None
    if source == "Live only (non-mock)":
        is_mock_filter = False
    elif source == "Mock only":
        is_mock_filter = True

    # Build query param
    params: dict = {}
    if is_mock_filter is not None:
        params["is_mock"] = str(is_mock_filter).lower()

    # --- Summary ---
    try:
        summary = client.health()   # reuse client pattern
        # Actually fetch analytics
        import requests as _req
        _base = client.base_url
        _timeout = 10
        _resp = _req.get(f"{_base}/analytics/summary", params=params, timeout=_timeout)
        if _resp.status_code == 200:
            data = _resp.json()
        else:
            data = None
    except Exception:
        data = None

    if data:
        total = data.get("total_requests", 0)
        st.subheader(f"Overview — {total:,} request(s)", anchor=False)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(metric_card("Total requests", f"{total:,}"), unsafe_allow_html=True)
        with c2:
            st.markdown(
                metric_card("Avg latency", fmt_ms(data.get("avg_latency_ms")),
                            "total pipeline"),
                unsafe_allow_html=True,
            )
        with c3:
            toks = data.get("total_tokens")
            missing = data.get("missing_token_count", 0)
            st.markdown(
                metric_card(
                    "Total tokens",
                    fmt_tokens(toks) if toks is not None else "N/A",
                    f"{missing} request(s) without token data",
                ),
                unsafe_allow_html=True,
            )
        with c4:
            cost = data.get("estimated_total_cost_usd")
            priced = data.get("priced_request_count", 0)
            st.markdown(
                metric_card(
                    "Est. cost (ESTIMATE)",
                    fmt_cost(cost) if cost is not None else "N/A",
                    f"{priced} request(s) priced",
                ),
                unsafe_allow_html=True,
            )

        q1, q2 = st.columns(2)
        with q1:
            qpr = data.get("quality_pass_rate")
            st.markdown(
                metric_card(
                    "Quality pass rate",
                    f"{qpr*100:.0f}%" if qpr is not None else "N/A",
                    "heuristic estimate",
                ),
                unsafe_allow_html=True,
            )
        with q2:
            esc = data.get("escalation_rate")
            st.markdown(
                metric_card(
                    "Escalation rate",
                    f"{esc*100:.1f}%" if esc is not None else "N/A",
                    "% of requests that escalated",
                ),
                unsafe_allow_html=True,
            )

        st.caption(
            "⚠️ Cost figures are ESTIMATES based on listed prices at a specific date. "
            "They are NOT actual charges. " + (data.get("cost_disclaimer") or "")
        )

        # --- Route distribution ---
        route_dist = data.get("route_distribution") or {}
        if route_dist:
            st.subheader("Route distribution", anchor=False)
            import pandas as pd
            df_r = pd.DataFrame(
                {"route": list(route_dist.keys()), "requests": list(route_dist.values())}
            )
            st.bar_chart(df_r.set_index("route"))

        # --- Model distribution ---
        model_dist = data.get("model_distribution") or {}
        if model_dist:
            st.subheader("Model usage", anchor=False)
            df_m = pd.DataFrame(
                {"model": list(model_dist.keys()), "requests": list(model_dist.values())}
            )
            st.dataframe(df_m, use_container_width=True, hide_index=True)

        # --- Adaptive Intelligence section (Phase 10) ---
        render_adaptive_analytics_section(client)

        # --- Benchmark Comparison section (Phase 11) ---
        render_benchmark_section(client)

    else:
        st.info("Could not load analytics from the backend. Is the server running?")
        # Fallback: session-scoped stats
        history = st.session_state.get("history", [])
        stats   = session_stats(history)
        if stats["success_count"] > 0:
            st.caption("Showing in-session data only.")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(metric_card("Session requests", str(stats["success_count"])), unsafe_allow_html=True)
            with c2:
                st.markdown(metric_card("Avg latency", fmt_ms(stats["avg_latency_ms"])), unsafe_allow_html=True)
            with c3:
                st.markdown(metric_card("Session tokens", fmt_tokens(stats["total_tokens"])), unsafe_allow_html=True)

    # --- Recent history ---
    st.subheader("Recent inferences", anchor=False)
    try:
        import requests as _req
        _resp = _req.get(
            f"{client.base_url}/analytics/history",
            params={**params, "limit": "30"},
            timeout=10,
        )
        if _resp.status_code == 200:
            rows_raw = _resp.json().get("rows", [])
            if rows_raw:
                import pandas as pd
                display_rows = []
                for r in rows_raw:
                    display_rows.append({
                        "created_at":    (r.get("created_at") or "")[:19],
                        "route":         r.get("final_route") or "—",
                        "provider":      r.get("provider") or "—",
                        "model_id":      (r.get("model_id") or "N/A")[:25],
                        "quality":       fmt_quality_score(r.get("quality_score")),
                        "latency_ms":    fmt_ms(r.get("total_latency_ms")),
                        "tokens":        fmt_tokens(r.get("total_tokens")),
                        "est_cost":      fmt_cost(r.get("estimated_cost_usd")),
                        "escalated":     "✓" if (r.get("escalation_count") or 0) > 0 else "",
                        "feedback":      r.get("rating") or "",
                    })
                st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)

                # --- Feedback controls ---
                st.subheader("Submit feedback", anchor=False)
                st.caption(
                    "Rate the most recent live (non-mock) inference. "
                    "Each request accepts one rating."
                )
                live_rows = [r for r in rows_raw if not r.get("is_mock") and not r.get("rating")]
                if live_rows:
                    latest = live_rows[0]
                    rid = latest.get("request_id", "")
                    if rid:
                        col_h, col_n = st.columns(2)
                        if col_h.button("👍 Helpful", key="fb_helpful", use_container_width=True):
                            _fb = _req.post(
                                f"{client.base_url}/feedback",
                                json={"request_id": rid, "rating": "helpful"},
                                timeout=5,
                            )
                            if _fb.status_code == 200:
                                st.success("Feedback saved — thank you!")
                            else:
                                st.error(_fb.json().get("detail", "Failed to save feedback."))
                        if col_n.button("👎 Not helpful", key="fb_not_helpful", use_container_width=True):
                            _fb = _req.post(
                                f"{client.base_url}/feedback",
                                json={"request_id": rid, "rating": "not_helpful"},
                                timeout=5,
                            )
                            if _fb.status_code == 200:
                                st.success("Feedback saved — thank you!")
                            else:
                                st.error(_fb.json().get("detail", "Failed to save feedback."))
            else:
                st.info("No inference history yet.")
    except Exception:
        # Fall back to in-session history
        history = st.session_state.get("history", [])
        if history:
            import pandas as pd
            rows = []
            for item in reversed(history[-15:]):
                rows.append({
                    "query":      (item.get("query") or "")[:60],
                    "route":      item.get("selected_route") or "—",
                    "complexity": item.get("complexity") or "—",
                    "provider":   item.get("provider") or "—",
                    "source":     inference_source_badge(item.get("is_mock")),
                    "latency_ms": item.get("latency_ms"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> NeuroRouteClient:
    with st.sidebar:
        st.markdown("## 🧭 NeuroRoute")
        st.caption("Intelligent AI Inference Architecture")
        st.divider()

        default_url = os.environ.get("NEUROROUTE_BACKEND_URL", "http://127.0.0.1:8000")
        base_url = st.text_input(
            "Backend URL",
            value=default_url,
            help="FastAPI backend root URL",
        ).rstrip("/")

        st.divider()

        # Backend status via cached health check
        try:
            health = fetch_health(base_url)
            status = health.get("status", "unknown")
            components = health.get("components", {})
            inference = components.get("inference_service", "unknown")
            ml_clf    = components.get("ml_classifier", "unknown")
            qv        = components.get("quality_verifier", "unknown")
            if status == "ok":
                st.success("Backend online")
            else:
                st.warning("Backend degraded — some components not implemented")
            st.caption(f"status: {status} · inference: {inference}")
            st.caption(f"classifier: {ml_clf}")
            st.caption(f"verifier: {qv}")
            st.caption(f"version: {health.get('version', 'N/A')}")
        except Exception:
            st.error("Backend unreachable")
            st.caption("Start it with: `uvicorn backend.main:app --reload`")

        st.divider()
        st.caption(
            "Routes — "
            "🟢 QUICK (low latency) · "
            "🟠 BALANCED (intermediate) · "
            "🟣 REASONING (advanced)"
        )

    return NeuroRouteClient(base_url=base_url, timeout=60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Header
    st.markdown(
        "<h1 style='margin-bottom:2px;'>🧭 NeuroRoute</h1>"
        "<p style='color:#94a3b8;margin-top:0;'>"
        "Intelligent AI Inference Architecture — every query routed to the "
        "right model, for the right reason.</p>",
        unsafe_allow_html=True,
    )

    init_state()
    client = render_sidebar()

    tab_playground, tab_analytics = st.tabs(["🧭 Playground", "📊 Analytics"])
    with tab_playground:
        render_playground(client)
    with tab_analytics:
        render_analytics(client)


if __name__ == "__main__":
    main()
