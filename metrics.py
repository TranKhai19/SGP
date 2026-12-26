"""Standardized drift detection evaluation metrics (Iovine et al., 2026).

Metrics are normalized to [0, 1]:
- TDR: True Detection Rate (fraction of true drifts detected within max_delay)
- FAR: False Alarm Rate (false alarms / (true detections + false alarms), excluding repeated alarms)
- MTD_norm: Normalized Mean Time to Detection (mean delay / max_delay)
- M1: Composite score = TDR * (1 - FAR) * (1 - MTD_norm)
"""

from __future__ import annotations

from typing import Iterable


def evaluate_alarms(
    drift_points: Iterable[int],
    alarms: Iterable[int],
    max_delay: int = 1000,
) -> dict[str, float | int]:
    """Compute TDR, FAR, MTD_norm, M1, and alarm counts."""
    sorted_drifts = sorted(drift_points)
    sorted_alarms = sorted(alarms)

    true_detections = 0
    repeated_alarms = 0
    false_alarms = 0
    delays: list[int] = []

    detected_flags = {dp: False for dp in sorted_drifts}

    for alarm_t in sorted_alarms:
        matched_dp = None
        for dp in sorted_drifts:
            if dp <= alarm_t <= dp + max_delay:
                matched_dp = dp
                break

        if matched_dp is None:
            false_alarms += 1
        else:
            if not detected_flags[matched_dp]:
                detected_flags[matched_dp] = True
                true_detections += 1
                delays.append(alarm_t - matched_dp)
            else:
                repeated_alarms += 1

    num_drifts = len(sorted_drifts)
    effective_alarms = true_detections + false_alarms

    tdr = true_detections / num_drifts if num_drifts > 0 else 0.0
    far = false_alarms / effective_alarms if effective_alarms > 0 else 0.0
    mtd_norm = (sum(delays) / len(delays)) / max_delay if delays else 1.0
    m1 = tdr * (1.0 - far) * (1.0 - mtd_norm) if true_detections > 0 else 0.0

    return {
        "M1": round(m1, 4),
        "TDR": round(tdr, 4),
        "FAR": round(far, 4),
        "MTD_norm": round(mtd_norm, 4),
        "true": true_detections,
        "repeated": repeated_alarms,
        "false": false_alarms,
        "mean_delay": round(sum(delays) / len(delays), 2) if delays else float(max_delay),
    }
