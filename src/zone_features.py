from __future__ import annotations

from typing import Any


def zone_duration(histogram: list[float], current_idx: int) -> int:
    if histogram[current_idx] == 0:
        return 0
    sign = 1 if histogram[current_idx] > 0 else -1
    duration = 0
    i = current_idx
    while i >= 0 and (histogram[i] * sign) > 0:
        duration += 1
        i -= 1
    return duration


def zone_total_area(histogram: list[float], current_idx: int) -> float:
    if histogram[current_idx] == 0:
        return 0.0
    sign = 1 if histogram[current_idx] > 0 else -1
    area = 0.0
    i = current_idx
    while i >= 0 and (histogram[i] * sign) > 0:
        area += abs(histogram[i])
        i -= 1
    return area


def normalized_zone_area(
    histogram: list[float],
    current_idx: int,
    atr: list[float],
) -> float:
    raw_area = zone_total_area(histogram, current_idx)
    dur = zone_duration(histogram, current_idx)
    start = max(0, current_idx - dur + 1)
    avg_atr = sum(atr[start : current_idx + 1]) / max(1, dur)
    return raw_area / avg_atr if avg_atr > 0 else 0.0


def divergence_sub_area(
    price: list[float],
    histogram: list[float],
    current_idx: int,
) -> float:
    if current_idx < 2 or histogram[current_idx] == 0:
        return 0.0

    sign = 1 if histogram[current_idx] > 0 else -1
    sub_area = 0.0
    i = current_idx

    while i >= 1 and (histogram[i] * sign) > 0:
        histogram_shrinking = abs(histogram[i]) < abs(histogram[i - 1])
        price_extending = (
            (price[i] > price[i - 1]) if sign > 0 else (price[i] < price[i - 1])
        )

        if histogram_shrinking and price_extending:
            sub_area += abs(histogram[i - 1]) - abs(histogram[i])
            i -= 1
        else:
            break

    return sub_area


def detect_zone_end_events(
    histogram: list[float],
    price: list[float] | None = None,
    atr: list[float] | None = None,
) -> list[dict[str, Any]]:
    events = []
    for i in range(1, len(histogram)):
        if histogram[i] == 0:
            continue

        last_nz = i - 1
        while last_nz >= 0 and histogram[last_nz] == 0:
            last_nz -= 1
        if last_nz < 0 or histogram[i] * histogram[last_nz] >= 0:
            continue

        prior_idx = last_nz
        event: dict[str, Any] = {
            "idx": prior_idx,
            "zone_duration": zone_duration(histogram, prior_idx),
            "zone_total_area": zone_total_area(histogram, prior_idx),
            "divergence_sub_area": divergence_sub_area(
                price=price, histogram=histogram, current_idx=prior_idx
            ) if price is not None else 0.0,
            "prior_sign": 1 if histogram[prior_idx] > 0 else -1,
        }
        if atr is not None:
            event["normalized_zone_area"] = normalized_zone_area(
                histogram, prior_idx, atr
            )
        events.append(event)
    return events


def forward_mfe(
    price: list[float],
    idx: int,
    n_bars: int,
    direction: int,
) -> float:
    window = price[idx + 1 : idx + 1 + n_bars]
    if not window:
        return 0.0
    if direction > 0:
        return max(window) - price[idx]
    else:
        return price[idx] - min(window)
