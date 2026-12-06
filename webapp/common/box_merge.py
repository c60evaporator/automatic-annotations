"""複数のボックスを 1 つに合体する（webapp・inference 共有）.

inference の Box-Orient Based Merge（services/box_orient_merge.py）と、
webapp の manual 編集の Merge with Selected で同じ作り方にする。

- yaw: 結合前の点数で重み付けした平均（180 度違う向きは同じ軸とみなして揃える）
- XY: 両方の凸包をまとめ、その yaw の軸で囲む矩形
- z: 下面は低い方、上面は高い方
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def _wrap_angle(rad: float) -> float:
    """角度を [-π, π) にする."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def merged_box(units: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """複数のボックスを合体したボックス {center_ego, size_wlh, yaw_ego, hull}.

    units は ``{"row", "weight"}``（row は center_ego / size_wlh / yaw_ego / hull_xy を持つ）。
    凸包が無ければ None。
    """
    hulls = [np.asarray((u["row"].get("hull_xy") or {}).get("points") or [], dtype=float)
             for u in units]
    hulls = [h[:, :2] for h in hulls if h.ndim == 2 and h.shape[0]]
    if not hulls:
        return None
    # 重みが最大のボックスの向きを基準に、180 度違う向きを同じ側へ揃えてから平均する
    reference = max(units, key=lambda u: u["weight"])
    base = float(reference["row"]["yaw_ego"])
    sin_sum = cos_sum = 0.0
    for unit in units:
        yaw = float(unit["row"]["yaw_ego"])
        if abs(_wrap_angle(yaw - base)) > math.pi / 2.0:
            yaw += math.pi
        weight = max(float(unit["weight"]), 1e-6)
        sin_sum += weight * math.sin(yaw)
        cos_sum += weight * math.cos(yaw)
    yaw = math.atan2(sin_sum, cos_sum)

    points = np.vstack(hulls)
    u = np.array([math.cos(yaw), math.sin(yaw)])   # 長さ方向
    v = np.array([-math.sin(yaw), math.cos(yaw)])  # 幅方向
    pu, pv = points @ u, points @ v
    center_xy = ((pu.max() + pu.min()) / 2.0) * u + ((pv.max() + pv.min()) / 2.0) * v
    bottoms, tops = [], []
    for unit in units:
        cz, h = float(unit["row"]["center_ego"][2]), float(unit["row"]["size_wlh"][2])
        bottoms.append(cz - h / 2.0)
        tops.append(cz + h / 2.0)
    bottom, top = min(bottoms), max(tops)
    return {
        "center_ego": [float(center_xy[0]), float(center_xy[1]), (bottom + top) / 2.0],
        "size_wlh": [float(pv.max() - pv.min()), float(pu.max() - pu.min()), top - bottom],
        "yaw_ego": yaw,
        "hull": points,
    }
