"""manual ボックスに対する Track Smoother の再実行（Rerun Track Smoother）.

推論パイプラインの「動き（静止 / カルマンスムーザー）に応じた補正」と
「global_track_id 単位の寸法補正」だけを、manual のトラックを
box_merged_track とみなして行う（track_smoother.correct_track_motion と
box_size.correct_global_track_sizes をそのまま使う）。

- 手修正のボックス（fixed）は観測には使うが、位置・角度・寸法を変えない
- 手修正のボックスを含む global_track は寸法補正をしない（webapp 側で、
  最後に手修正した箱の寸法へ当て直す）
"""
from __future__ import annotations

from typing import Any

from app.services.box_size import correct_global_track_sizes
from app.services.track_smoother import correct_track_motion


def rerun_track_smoother(
    boxes: list[dict[str, Any]],
    reference_ego_poses: dict[str, dict[str, Any]],
    box_fitting_params: dict[str, Any],
) -> dict[str, Any]:
    """manual ボックスを平滑化・結合し、補正後のボックスを返す.

    Args:
        boxes: ``{id, track_id, label, sample_token, center_ego, size_wlh, yaw_ego,
            sensor_origin_xy, has_lidar, fixed}``
        reference_ego_poses: sample_token → 基準 ego_pose（timestamp を含む）
        box_fitting_params: run の box_fitting_params（track_smoother・size_correction）

    Returns:
        ``{"boxes": [{id, global_track_id, center_ego, size_wlh, yaw_ego,
        position_corrected, yaw_corrected, size_corrected, kind,
        motion_correction, motion_corrected}], "diagnostics": {...}}``。
        motion_correction は推論パイプラインの ``fit_metrics["motion_correction"]``、
        motion_corrected は寸法補正前のボックス、diagnostics は ``track_smoother_diagnostics``
        と同じ形（num_static_links 等の件数を足したもの）
    """
    # 明示的に再実行するので、run で無効にしていても行う
    params = {**box_fitting_params,
              "track_smoother": {**(box_fitting_params.get("track_smoother") or {}),
                                 "enabled": True}}
    rows: dict[str, dict[str, Any]] = {}
    fitted = []
    has_lidar: dict[tuple[str, str], bool] = {}
    for box in boxes:
        row = {
            "center_ego": [float(v) for v in box["center_ego"]],
            "size_wlh": [float(v) for v in box["size_wlh"]],
            "yaw_ego": float(box.get("yaw_ego") or 0.0),
            "fit_metrics": {},
            "_fixed": bool(box.get("fixed")),
        }
        rows[box["id"]] = row
        # センサー原点が無い箱（Add BBox）は自車の位置からの距離で観測ノイズを決める
        origin = tuple(box.get("sensor_origin_xy") or (0.0, 0.0))
        track_id = str(box["track_id"])
        fitted.append((track_id, box.get("label"), row, origin, box["sample_token"]))
        key = (track_id, box["sample_token"])
        has_lidar[key] = has_lidar.get(key, False) or bool(box.get("has_lidar"))

    motion = correct_track_motion(fitted, reference_ego_poses, params, has_lidar=has_lidar)
    global_ids = motion["global_ids"]
    # 動きに応じた補正の後・寸法補正の前のボックス（Track Smoother タブの Before Correction）
    motion_corrected = {
        box_id: {"center_ego": list(row["center_ego"]), "size_wlh": list(row["size_wlh"]),
                 "yaw_ego": float(row["yaw_ego"])}
        for box_id, row in rows.items()
    }

    # 手修正のボックスを含む global_track は寸法補正の対象外
    fixed_tracks = {global_ids.get(tid, tid) for tid, _, row, _, _ in fitted if row["_fixed"]}
    size_stats = correct_global_track_sizes(
        [(global_ids.get(tid, tid), tid, label, row)
         for tid, label, row, _, _ in fitted
         if global_ids.get(tid, tid) not in fixed_tracks],
        params,
    )

    results = []
    for box in boxes:
        row = rows[box["id"]]
        motion_record = (row.get("fit_metrics") or {}).get("motion_correction") or {}
        track_id = str(box["track_id"])
        results.append({
            "id": box["id"],
            "global_track_id": global_ids.get(track_id, track_id),
            "center_ego": row["center_ego"],
            "size_wlh": row["size_wlh"],
            "yaw_ego": row["yaw_ego"],
            "position_corrected": bool(motion_record.get("position_corrected")),
            "yaw_corrected": bool(motion_record.get("yaw_corrected")),
            "size_corrected": "global_size_correction" in (row.get("fit_metrics") or {}),
            "kind": motion_record.get("kind"),
            "motion_correction": motion_record or None,
            "motion_corrected": motion_corrected[box["id"]],
        })
    diagnostics = motion["diagnostics"]
    # 推論パイプラインの track_smoother_diagnostics と同じ形に、件数の要約を足す
    return {
        "boxes": results,
        "diagnostics": {
            **diagnostics,
            "num_static_links": len(diagnostics["static_links"]),
            "num_moving_links": len(diagnostics["moving_links"]),
            "num_size_corrected_tracks": size_stats["num_tracks"],
        },
    }
