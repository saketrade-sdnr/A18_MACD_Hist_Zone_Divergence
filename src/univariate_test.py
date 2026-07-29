from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as sp_stats


FEATURE_KEYS = [
    "zone_duration",
    "zone_total_area",
    "normalized_zone_area",
    "divergence_sub_area",
]


def compute_quartile_means(
    values: list[float],
    labels: list[float],
) -> dict[str, float]:
    arr = np.array(values)
    labs = np.array(labels)
    valid = ~(np.isnan(arr) | np.isnan(labs))
    arr = arr[valid]
    labs = labs[valid]

    if len(arr) < 4:
        return {"error": "insufficient data"}

    quartiles = np.percentile(arr, [25, 50, 75])
    q_labels = np.zeros(len(arr), dtype=int)
    q_labels[arr <= quartiles[0]] = 0
    q_labels[(arr > quartiles[0]) & (arr <= quartiles[1])] = 1
    q_labels[(arr > quartiles[1]) & (arr <= quartiles[2])] = 2
    q_labels[arr > quartiles[2]] = 3

    means = []
    for q in range(4):
        mask = q_labels == q
        if mask.sum() > 0:
            means.append(float(labs[mask].mean()))
        else:
            means.append(0.0)

    q4_vs_q1_t = 0.0
    q4_vs_q1_p = 1.0
    mask_q1 = q_labels == 0
    mask_q4 = q_labels == 3
    if mask_q1.sum() > 1 and mask_q4.sum() > 1:
        t_stat, p_val = sp_stats.ttest_ind(
            labs[mask_q4], labs[mask_q1], alternative="greater"
        )
        q4_vs_q1_t = float(t_stat)
        q4_vs_q1_p = float(p_val)

    monotonic = all(
        means[i] <= means[i + 1] for i in range(3)
    )

    return {
        "q1_mean": means[0],
        "q2_mean": means[1],
        "q3_mean": means[2],
        "q4_mean": means[3],
        "q4_vs_q1_t_stat": q4_vs_q1_t,
        "q4_vs_q1_p_value": q4_vs_q1_p,
        "monotonic_trend": monotonic,
        "n_events": int(len(arr)),
    }


def run_univariate_test(
    events: list[dict[str, Any]],
    feature_key: str,
    label_key: str = "forward_mfe",
) -> dict[str, Any]:
    values = [e.get(feature_key, 0.0) for e in events]
    labels = [e.get(label_key, 0.0) for e in events]
    return compute_quartile_means(values, labels)


def run_all_tests(
    events: list[dict[str, Any]],
    label_key: str = "forward_mfe",
) -> dict[str, dict]:
    results = {}
    for fk in FEATURE_KEYS:
        fk_actual = fk
        if fk == "normalized_zone_area":
            fk_actual = "normalized_zone_area"
            if not any(fk_actual in e for e in events):
                continue

        vals = [e.get(fk_actual, 0.0) for e in events]
        if all(v == 0.0 for v in vals):
            continue

        results[fk] = run_univariate_test(events, fk_actual, label_key)

    return results


def baseline_binary_signal(
    events: list[dict[str, Any]],
    label_key: str = "forward_mfe",
) -> dict[str, float]:
    labels = [e.get(label_key, 0.0) for e in events]
    if not labels:
        return {"mean_mfe": 0.0, "n_events": 0}
    return {
        "mean_mfe": float(np.mean(labels)),
        "std_mfe": float(np.std(labels)),
        "n_events": len(labels),
    }


def baseline_zone_duration(
    events: list[dict[str, Any]],
    label_key: str = "forward_mfe",
) -> dict[str, Any]:
    return run_univariate_test(events, "zone_duration", label_key)


def controlled_contribution_test(
    events: list[dict[str, Any]],
    control_feature: str,
    test_feature: str,
    label_key: str = "forward_mfe",
    control_quartile: int = 1,
) -> dict[str, Any]:
    values_ctrl = np.array([e.get(control_feature, 0.0) for e in events])
    values_test = np.array([e.get(test_feature, 0.0) for e in events])
    labels = np.array([e.get(label_key, 0.0) for e in events])

    valid = ~(np.isnan(values_ctrl) | np.isnan(values_test) | np.isnan(labels))
    values_ctrl = values_ctrl[valid]
    values_test = values_test[valid]
    labels = labels[valid]

    if len(values_ctrl) < 4:
        return {"error": "insufficient data"}

    q = np.percentile(values_ctrl, [25, 50, 75])
    if control_quartile == 0:
        mask = values_ctrl <= q[0]
    elif control_quartile == 1:
        mask = (values_ctrl > q[0]) & (values_ctrl <= q[1])
    elif control_quartile == 2:
        mask = (values_ctrl > q[1]) & (values_ctrl <= q[2])
    else:
        mask = values_ctrl > q[2]

    if mask.sum() < 4:
        return {"error": "insufficient data in control quartile"}

    sub_test = values_test[mask]
    sub_labels = labels[mask]

    q_test = np.percentile(sub_test, [25, 50, 75])
    q_labs = np.zeros(len(sub_test), dtype=int)
    q_labs[sub_test <= q_test[0]] = 0
    q_labs[(sub_test > q_test[0]) & (sub_test <= q_test[1])] = 1
    q_labs[(sub_test > q_test[1]) & (sub_test <= q_test[2])] = 2
    q_labs[sub_test > q_test[2]] = 3

    means = []
    for qq in range(4):
        mm = q_labs == qq
        means.append(float(sub_labels[mm].mean()) if mm.sum() > 0 else 0.0)

    return {
        f"controlled_{control_feature}_q{control_quartile + 1}": True,
        "test_feature": test_feature,
        "n_samples": int(mask.sum()),
        "q1_mean": means[0],
        "q2_mean": means[1],
        "q3_mean": means[2],
        "q4_mean": means[3],
    }
