"""Planner Z1/Z2/Z3 rules; no model imports or runtime mutations."""
from __future__ import annotations

import math

POSTINGS_BUDGET = 16807.0


def measurement_bias_grid():
    """Extend calibration only when the original 0..0.20 range cannot match density."""
    return tuple(i / 100 for i in range(0, 101, 5)) + (1.1, 1.2, 1.4, 1.6, 2.0)


def inside_budget(metrics: dict, selection_density: float, density_limit: float) -> bool:
    return (math.isfinite(selection_density) and selection_density <= density_limit + 1e-6
            and math.isfinite(metrics["postings_per_query"]) and metrics["postings_per_query"] <= POSTINGS_BUDGET + 1e-6)


def arm_density(arm: dict) -> float:
    if "selected" in arm:
        return arm["selected"]["density"]["mean"]
    if "selected_density" in arm:
        return arm["selected_density"]["mean"]
    return arm["density"]["mean"]


def reference_slope(points: list[dict], at_postings: float) -> dict | None:
    """Nearest measured segment; explicitly a proxy, never a causal attribution."""
    ordered = sorted(points, key=lambda p: p["postings"])
    candidates = []
    for left, right in zip(ordered, ordered[1:]):
        width = right["postings"] - left["postings"]
        if width <= 1e-6:
            continue
        distance = max(left["postings"] - at_postings, at_postings - right["postings"], 0)
        candidates.append((distance, left, right))
    if not candidates:
        return None
    _, left, right = min(candidates, key=lambda p: p[0])
    return {"points_per_1000_postings": 1000 * (right["score"] - left["score"]) / (right["postings"] - left["postings"]),
            "left": left, "right": right, "extrapolation": not left["postings"] <= at_postings <= right["postings"],
            "interpretation": "Descriptive bias-front proxy; may change documents in symmetric fallback; not identified causal contribution"}


def comparison(candidate: dict, control: dict, points: list[dict] | None = None) -> dict:
    delta = candidate["tiny10"]["score"] - control["tiny10"]["score"]
    c, b = candidate["cost"]["metrics"], control["cost"]["metrics"]
    posting_delta = c["postings_per_query"] - b["postings_per_query"]
    result = {"tiny10_delta": delta, "postings_delta": posting_delta,
              "postings_ratio": c["postings_per_query"] / b["postings_per_query"]}
    slope = reference_slope(points or [], b["postings_per_query"])
    if slope:
        explained = slope["points_per_1000_postings"] * posting_delta / 1000
        result.update(front_reference=slope, front_movement_proxy_points=explained,
                      residual_after_proxy_points=delta - explained)
    else:
        result.update(front_movement_proxy_points=None, front_reference="not yet measured")
    return result


def pilot_decision(control: dict, mined: dict, rejected: dict, points=None) -> dict:
    limit = arm_density(control)
    m, u = comparison(mined, control, points), comparison(rejected, control, points)
    m_ok = inside_budget(mined["cost"]["metrics"], arm_density(mined), limit)
    u_ok = inside_budget(rejected["cost"]["metrics"], arm_density(rejected), limit)
    return {"mined_minus_p0": m["tiny10_delta"], "u_minus_p0": u["tiny10_delta"],
            "mined_comparison": m, "u_comparison": u,
            "mined_within_budget": m_ok, "u_within_budget": u_ok,
            "use_mined_lists": m_ok and m["tiny10_delta"] >= 0.3 - 1e-9,
            "u_branch": "include_fresh" if u_ok and u["tiny10_delta"] >= -0.1 - 1e-9 else "keep_filters" if u["tiny10_delta"] < -0.3 - 1e-9 else "inconclusive",
            "postings_budget": POSTINGS_BUDGET, "selection_density_limit": limit,
            "query_dims_are_gate": False, "threshold_policy": "Planner Z1: absolute native-base postings budget plus selection density"}


def q0_decision(candidate: dict, control: dict, points=None, marginal_policy="keep") -> dict:
    delta = comparison(candidate, control, points)
    fits = inside_budget(candidate["cost"]["metrics"], arm_density(candidate), 410)
    gain = delta["tiny10_delta"]
    if fits and gain >= 0.5 - 1e-9:
        branch, adopt = "query_sparsity_costs_quality", True
    elif abs(gain) <= 0.3 + 1e-9:
        branch, adopt = "no_clear_gain", False
    elif fits and 0.3 < gain < 0.5 and marginal_policy == "adopt":
        branch, adopt = "marginal_gain_planner_adopted", True
    else:
        branch, adopt = "inconclusive" if gain > 0 else "worse", False
    return dict(delta, within_budget=fits, branch=branch, adopt_q0=adopt,
                s1_query_regularizer_weight=0.000032 if adopt else 0.000096,
                post_s1_stage2_query_regularizer_weight=0.0 if adopt else 0.00005,
                effect_qualification="efekt prawdopodobny, niepotwierdzony" if branch == "marginal_gain_planner_adopted" else "operational readout; single seed",
                marginal_policy=marginal_policy)


def choose_two_front_forms(forms: list[dict], targets=(5300.0, 9000.0)) -> list[dict]:
    if len(forms) < 2:
        raise ValueError("Two distinct profiled forms are required")
    pairs = [(a, b) for a in forms for b in forms if a["threshold"] != b["threshold"]]
    a, b = min(pairs, key=lambda pair: sum(abs(form["cost"]["metrics"]["postings_per_query"] - target) for form, target in zip(pair, targets)))
    return [dict(a, target_postings=targets[0]), dict(b, target_postings=targets[1])]
