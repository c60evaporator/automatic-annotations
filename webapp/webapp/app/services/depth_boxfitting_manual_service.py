"""manual 編集した 3D ボックスの作成・編集と、source='manual' のアノテーション化.

manual は推論 run とは独立に、シーンに 1 つだけ持つ（sample 単位で status を持つ）。
run から作るときは、run の最終ボックス（is_primary かつ status='fitted' の行）を
global_track_id をトラック ID として引き継ぐ。点群・凸包は引き継ぎ元の run の
保存値を表示に使い、寸法補正・結合・Track Smoother に要る値だけをボックスへ複製する。

manual のボックスを DB で変更したら、必ず materialize() でそのシーンの
source='manual' のアノテーションを作り直す（Export が読むのはそちら）。
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sqlalchemy import select

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import read_only_session, session_scope
from app.models.ann_intermediate import (
    BOXFIT_STATUS_FITTED,
    BOXFIT_STATUS_MERGED,
    MANUAL_STATUS_AUTO_ANNOTATED,
    MANUAL_STATUS_REVIEWED,
    MANUAL_STATUSES,
    RUN_STATUS_SUCCEEDED,
)
from app.models.annotation import SOURCE_MANUAL, Category, Instance, SampleAnnotation
from app.repositories.depth_boxfitting import DepthBoxFittingRepository
from app.repositories.depth_boxfitting_manual import DepthBoxFittingManualRepository
from app.repositories.manual_refs import block_message as manual_ref_block_message  # noqa: F401（ページから使う）
from app.repositories.scene import SceneRepository
from app.repositories.sensor import SensorRepository
from app.services import inference_client
from app.services.depth_boxfitting_service import _update_instance_chains
from app.services.geometry.detection import convex_hull_2d
from app.services.geometry.pointcloud import transform_ego_to_global
from app.services.geometry.transform import (
    normalize_quaternion,
    quaternion_multiply,
    yaw_to_quaternion,
)
from app.services.label_service import label_to_nusc_category
from common.box_merge import merged_box
from common.box_size import apply_height, apply_width_length, correct_box_sizes
from common.transform3d import ego_to_ego

logger = get_logger(__name__)

# 寸法が変わったとみなす差 [m]（number_input の丸めで動いたことにしない）
_SIZE_EPS = 1e-3

# Rerun Track Smoother で中心が動いたとみなす差 [m]（グローバル座標を経由した丸めの
# ずれ（数 mm）を更新に数えない）
_MOVE_EPS = 0.01

# 代表行と同じボックスにまとめられたメンバー行の状態
_MEMBER_STATUSES = (BOXFIT_STATUS_FITTED, BOXFIT_STATUS_MERGED)


# ── 基準 ego 姿勢 ─────────────────────────────────────────────────────────────

def _reference_ego_poses(frames: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """sample ごとの基準 ego 姿勢（ボックスの座標系）.

    基準センサーが無い sample は、その sample の最初のフレームの姿勢へ落とす。
    """
    channel = get_settings().EGO_REFERENCE_CHANNEL
    poses: dict[str, dict[str, Any]] = {}
    for f in frames:
        if f["channel"] == channel and f.get("ego_pose"):
            poses[f["sample_token"]] = f["ego_pose"]
    for f in frames:
        if f.get("ego_pose"):
            poses.setdefault(f["sample_token"], f["ego_pose"])
    return poses


# ── run からの作成 ────────────────────────────────────────────────────────────

def member_key(fit: dict[str, Any], channel: str) -> str:
    """同じ最終ボックスにまとめられた行を束ねる鍵（ボックスの結合後のトラック）."""
    return str(fit.get("box_merged_track_id") or fit.get("global_track_id")
               or f"{channel}:{fit['track_id']}")


def _used_points(fit: dict[str, Any]) -> int:
    """当てはめに使った点数（深度点群を使わなかった行は LiDAR だけ）."""
    lidar = int(fit.get("num_points_lidar_kept") or 0)
    depth = int(fit.get("num_points_depth_kept") or 0) if fit.get("depth_used", True) else 0
    return lidar + depth


def _run_boxes_by_sample(
    session, dataset_id: str, scene_token: str, params_id: str
) -> dict[str, list[dict[str, Any]]]:
    """run の最終ボックスを、シーンの全 sample（ボックス 0 個は空リスト）で返す."""
    depth_repo = DepthBoxFittingRepository(session)
    run = depth_repo.get_run(params_id)
    if run is None:
        raise ValueError(f"Box Fitting run が見つかりません: {params_id}")
    if run["status"] != RUN_STATUS_SUCCEEDED:
        raise ValueError(f"成功していない run からは取り込めません: {params_id}")
    if run["scene_token"] != scene_token or run["dataset_id"] != dataset_id:
        raise ValueError("別シーンの run です")

    samples = SceneRepository(session).list_samples(scene_token)
    frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
    frame_of = {f["token"]: f for f in frames}
    reference_poses = _reference_ego_poses(frames)

    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for token, items in depth_repo.list_box_fittings_by_run(
        params_id, include_hull=True
    ).items():
        frame = frame_of.get(token)
        if frame is None:
            continue
        rows.extend((frame, fit) for fit in items)

    members: dict[tuple[str, str], list[tuple[dict, dict]]] = defaultdict(list)
    for frame, fit in rows:
        if fit["status"] in _MEMBER_STATUSES:
            members[(frame["sample_token"], member_key(fit, frame["channel"]))].append(
                (frame, fit))

    boxes: dict[str, list[dict[str, Any]]] = {s["token"]: [] for s in samples}
    track_count: Counter = Counter()
    for frame, fit in sorted(rows, key=lambda r: (r[0]["sample_timestamp"], r[1]["id"])):
        if not (fit["is_primary"] and fit["status"] == BOXFIT_STATUS_FITTED
                and fit.get("center_ego") and fit.get("size_wlh")):
            continue
        sample_token = frame["sample_token"]
        group = members.get((sample_token, member_key(fit, frame["channel"]))) \
            or [(frame, fit)]

        # 点数が最も多いカメラの位置を、基準 ego 座標でのセンサー原点にする
        best_frame, _ = max(group, key=lambda m: _used_points(m[1]))
        origin = ego_to_ego(
            np.asarray([best_frame["calibrated_sensor"]["translation"][:3]], dtype=np.float64),
            best_frame.get("ego_pose"), reference_poses.get(sample_token),
        )[0]

        hull_points = [p for _, m in group for p in ((m.get("hull_xy") or {}).get("points") or [])]
        hull = convex_hull_2d(np.asarray(hull_points, dtype=np.float64)).tolist() \
            if hull_points else None

        track_id = str(fit.get("global_track_id") or member_key(fit, frame["channel"]))
        # 同じ sample に同じトラックが 2 つあると編集の前提が崩れるので、別トラックにする
        track_count[(sample_token, track_id)] += 1
        if track_count[(sample_token, track_id)] > 1:
            track_id = f"{track_id}#{track_count[(sample_token, track_id)]}"

        boxes.setdefault(sample_token, []).append({
            "manual_track_id": track_id,
            "label": fit["label"],
            "center_ego": [float(v) for v in fit["center_ego"]],
            "size_wlh": [float(v) for v in fit["size_wlh"]],
            "yaw_ego": float(fit.get("yaw_ego") or 0.0),
            "source_box_fitting_id": fit["id"],
            "sensor_origin_xy": [float(origin[0]), float(origin[1])],
            "hull_xy": {"points": hull} if hull else None,
            "num_points": sum(_used_points(m) for _, m in group),
            "num_points_lidar": sum(int(m.get("num_points_lidar") or 0) for _, m in group),
            "has_lidar": any(int(m.get("num_points_lidar_kept") or 0) > 0 for _, m in group),
            "source_member_keys": [member_key(fit, frame["channel"])],
        })
    return boxes


def create_from_run(dataset_id: str, scene_token: str, params_id: str) -> tuple[int, int]:
    """run の最終ボックスから manual を作る（manual が無いシーンでのみ）.

    Returns:
        (作成した sample 数, 作成したボックス数)
    """
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        if repo.list_samples(dataset_id, scene_token):
            raise ValueError("このシーンには既に manual があります")
        boxes_by_sample = _run_boxes_by_sample(session, dataset_id, scene_token, params_id)
        counts = repo.create_samples(
            dataset_id, scene_token, boxes_by_sample, source_params_id=params_id
        )
        n_ann = _materialize(session, dataset_id, scene_token)
    logger.info("created boxfitting manual from run %s: %d samples, %d boxes, %d annotations",
                params_id, *counts, n_ann)
    return counts


# ── 参照 ──────────────────────────────────────────────────────────────────────

def list_samples(dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
    with read_only_session() as session:
        return DepthBoxFittingManualRepository(session).list_samples(dataset_id, scene_token)


def has_manual(dataset_id: str, scene_token: str) -> bool:
    return bool(list_samples(dataset_id, scene_token))


def summarize(dataset_id: str, scene_token: str) -> dict[str, Any]:
    """シーンの manual の件数（UI の一覧表示用）."""
    samples = list_samples(dataset_id, scene_token)
    by_status = {s: 0 for s in MANUAL_STATUSES}
    for s in samples:
        by_status[s["status"]] = by_status.get(s["status"], 0) + 1
    return {
        "nbr_samples": len(samples),
        "nbr_boxes": sum(s["nbr_boxes"] for s in samples),
        "by_status": by_status,
        "source_params_ids": sorted({s["source_params_id"] for s in samples
                                     if s["source_params_id"]}),
        "updated_at": max((s["updated_at"] for s in samples), default=None),
    }


def view_state(dataset_id: str, scene_token: str) -> dict[str, Any]:
    """通常画面で manual を表示するための状態.

    Returns:
        ``{"source_params_id"（点群を読む run。sample が最も多く参照しているもの）,
        "track_smoother_ran_at", "track_smoother_diagnostics",
        "track_smoother_stale"（Rerun より後に編集があったか）}``
    """
    with read_only_session() as session:
        repo = DepthBoxFittingManualRepository(session)
        samples = repo.list_samples(dataset_id, scene_token)
        state = repo.get_scene_state(dataset_id, scene_token) or {}
    sources = Counter(s["source_params_id"] for s in samples if s["source_params_id"])
    ran_at, edited_at = state.get("track_smoother_ran_at"), state.get("edited_at")
    return {
        "source_params_id": sources.most_common(1)[0][0] if sources else None,
        "track_smoother_ran_at": ran_at,
        "track_smoother_diagnostics": state.get("track_smoother_diagnostics"),
        "track_smoother_stale": bool(ran_at and edited_at and edited_at > ran_at),
    }


def load_boxes(
    dataset_id: str, scene_token: str, *, sample_tokens: list[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """manual ボックスを {sample_token: [box, ...]} で返す（0 個の sample も含む）."""
    with read_only_session() as session:
        return DepthBoxFittingManualRepository(session).list_boxes(
            dataset_id, scene_token, sample_tokens=sample_tokens
        )


# ── 削除・確認状態 ────────────────────────────────────────────────────────────

def delete_scene(dataset_id: str, scene_token: str) -> int:
    """シーンの manual と source='manual' のアノテーションを削除する（run は残す）."""
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        n = repo.delete_scene(dataset_id, scene_token)
        repo.delete_manual_annotations(scene_token)
    logger.info("deleted boxfitting manual of scene %s: %d samples", scene_token, n)
    return n


def set_sample_status(sample_token: str, status: str) -> None:
    """sample の確認状態を変える（Mark / Unmark Reviewed）."""
    if status not in MANUAL_STATUSES:
        raise ValueError(f"不明な status: {status}")
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        sample = repo.get_sample(sample_token)
        if sample is None:
            raise ValueError(f"manual sample がありません: {sample_token}")
        repo.set_sample_status(sample["id"], status)


def mark_scene_reviewed(dataset_id: str, scene_token: str) -> int:
    """auto-annotated の sample をまとめて reviewed にする（approved は触らない）."""
    with session_scope() as session:
        n = DepthBoxFittingManualRepository(session).promote_scene(
            dataset_id, scene_token,
            from_status=MANUAL_STATUS_AUTO_ANNOTATED, to_status=MANUAL_STATUS_REVIEWED,
        )
    logger.info("marked %d boxfitting manual samples reviewed", n)
    return n


# ── ボックスの編集 ────────────────────────────────────────────────────────────

def default_box(label: str, sample_boxes: list[dict[str, Any]]) -> dict[str, Any]:
    """Add BBox で挿入するボックス（基準 ego 座標）.

    自車前方 MANUAL_BOX3D_ADD_FORWARD_M、yaw 0、大きさはラベルの DEFAULT_BOX_SIZES。
    底面は同じ sample の他のボックスの底面の中央値（無ければ MANUAL_BOX3D_ADD_BOTTOM_Z）。
    """
    settings = get_settings()
    length, width, height = settings.DEFAULT_BOX_SIZES.get(
        label, settings.MANUAL_BOX_FALLBACK_SIZE)
    bottoms = [float(b["center_ego"][2]) - float(b["size_wlh"][2]) / 2.0
               for b in sample_boxes if b.get("center_ego") and b.get("size_wlh")]
    bottom = float(np.median(bottoms)) if bottoms else settings.MANUAL_BOX3D_ADD_BOTTOM_Z
    return {
        "label": label,
        "center_ego": [settings.MANUAL_BOX3D_ADD_FORWARD_M, 0.0, bottom + height / 2.0],
        "size_wlh": [float(width), float(length), float(height)],
        "yaw_ego": 0.0,
    }


def box_geometry(box: dict[str, Any]) -> dict[str, Any]:
    """ボックスの形だけを取り出す."""
    return {"center_ego": [float(v) for v in box["center_ego"]],
            "size_wlh": [float(v) for v in box["size_wlh"]],
            "yaw_ego": float(box.get("yaw_ego") or 0.0)}


def _resize_like(box: dict[str, Any], size_wlh: list[float]) -> dict[str, Any]:
    """同じトラックの別フレームの箱へ、編集した寸法を当てる.

    高さは底面を固定し、幅・長さはセンサーから見えている面を固定して反対側を動かす
    （見えていなければ中心を固定して対称に。Box Fitting の寸法補正と同じ規則）。
    回転・移動は伝えない。
    """
    row = {"center_ego": list(box["center_ego"]), "size_wlh": list(box["size_wlh"]),
           "yaw_ego": float(box.get("yaw_ego") or 0.0)}
    apply_height(row, float(size_wlh[2]))
    # センサー原点が無い箱（Add BBox で足したもの）は中心固定にする
    origin = box.get("sensor_origin_xy") or row["center_ego"][:2]
    apply_width_length(
        row, {"width": float(size_wlh[0]), "length": float(size_wlh[1])}, tuple(origin))
    return {"center_ego": row["center_ego"], "size_wlh": row["size_wlh"]}


def save_box(
    dataset_id: str,
    scene_token: str,
    sample_token: str,
    box_id: str | None,
    geometry: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    """編集したボックスを保存する（box_id が None なら新しいトラックとして作る）.

    既存のボックスでは、寸法を変えたら同じトラックの他の sample の箱にも当て直し、
    ラベルを変えたらトラック全体のラベルを揃える。保存した箱には手修正フラグを立てる。

    Returns:
        ``{"box_id", "num_resized", "num_relabeled"}``
    """
    values = {
        "center_ego": [round(float(v), 3) for v in geometry["center_ego"]],
        "size_wlh": [round(float(v), 3) for v in geometry["size_wlh"]],
        "yaw_ego": float(geometry["yaw_ego"]),
        "label": label,
        "manually_modified": True,
    }
    if min(values["size_wlh"]) <= 0:
        raise ValueError("ボックスの大きさは正の値にしてください")
    num_resized = num_relabeled = 0
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        if box_id is None:
            msample = repo.get_sample(sample_token)
            if msample is None or msample["scene_token"] != scene_token:
                raise ValueError(f"manual sample がありません: {sample_token}")
            values["manual_track_id"] = f"manual-{uuid.uuid4().hex[:8]}"
            box_id = repo.create_box(dataset_id, msample["id"], values)
        else:
            old = repo.get_box(box_id)
            if old is None:
                raise ValueError("ボックスが見つかりません（削除された可能性があります）")
            repo.update_box(box_id, values)
            size_changed = any(abs(float(a) - float(b)) > _SIZE_EPS
                               for a, b in zip(old["size_wlh"], values["size_wlh"]))
            label_changed = old["label"] != label
            if size_changed or label_changed:
                for other in repo.list_track_boxes(
                        dataset_id, scene_token, old["manual_track_id"]):
                    if other["id"] == box_id:
                        continue
                    update: dict[str, Any] = {}
                    if size_changed:
                        update |= _resize_like(other, values["size_wlh"])
                        num_resized += 1
                    if label_changed and other["label"] != label:
                        update["label"] = label
                        num_relabeled += 1
                    if update:
                        repo.update_box(other["id"], update)
        _materialize(session, dataset_id, scene_token)
    logger.info("saved boxfitting manual box %s (resized %d, relabeled %d)",
                box_id, num_resized, num_relabeled)
    return {"box_id": box_id, "num_resized": num_resized, "num_relabeled": num_relabeled}


def track_counts(
    dataset_id: str, scene_token: str, manual_track_id: str, exclude_box_id: str | None = None,
) -> dict[str, int]:
    """トラックのボックス数と、そのうち手修正済みの数（exclude_box_id の箱は手修正に数えない）."""
    with read_only_session() as session:
        boxes = DepthBoxFittingManualRepository(session).list_track_boxes(
            dataset_id, scene_token, manual_track_id)
    return {"num_boxes": len(boxes),
            "num_manual": sum(1 for b in boxes
                              if b.get("manually_modified") and b["id"] != exclude_box_id)}


def _move_box_between_egos(
    geometry: dict[str, Any], source_pose: dict[str, Any], target_pose: dict[str, Any],
) -> tuple[list[float], float]:
    """ある sample の基準 ego 座標のボックスを、グローバル座標で動かさずに別 sample の基準 ego 座標へ移す."""
    center = np.asarray(geometry["center_ego"], dtype=np.float64)
    yaw = float(geometry["yaw_ego"])
    ahead = center + np.array([np.cos(yaw), np.sin(yaw), 0.0])
    moved = ego_to_ego(np.stack([center, ahead]), source_pose, target_pose)
    d = moved[1] - moved[0]
    return moved[0].tolist(), float(np.arctan2(d[1], d[0]))


def save_to_all_frames(
    dataset_id: str,
    scene_token: str,
    sample_token: str,
    box_id: str,
    geometry: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    """編集中のボックスを保存し、トラックを静止とみなして全 sample の箱に同じボックスを当てる.

    寸法とラベルはそのまま、位置・角度はグローバル座標で同じになるよう各 sample の基準 ego 座標へ
    移して書き込む（手修正済みの箱も上書きする）。トラックに箱が無い sample には作らない。
    全ての箱に手修正フラグを立て、編集中の箱を最後に更新する（「最後に手修正した箱」にするため）。

    Returns:
        ``{"box_id", "num_applied", "num_overwritten"}``（num_applied は編集中の箱以外の数）
    """
    size = [round(float(v), 3) for v in geometry["size_wlh"]]
    if min(size) <= 0:
        raise ValueError("ボックスの大きさは正の値にしてください")
    edited = {
        "center_ego": [float(v) for v in geometry["center_ego"]],
        "yaw_ego": float(geometry["yaw_ego"]),
    }
    num_applied = num_overwritten = 0
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        old = repo.get_box(box_id)
        if old is None:
            raise ValueError("ボックスが見つかりません（削除された可能性があります）")
        frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
        poses = _reference_ego_poses(frames)
        source_pose = poses.get(sample_token)
        if source_pose is None:
            raise ValueError(f"基準 ego 姿勢がありません: {sample_token}")
        others = [b for b in repo.list_track_boxes(dataset_id, scene_token, old["manual_track_id"])
                  if b["id"] != box_id]
        missing = sorted({b["sample_token"] for b in others if b["sample_token"] not in poses})
        if missing:
            raise ValueError(f"基準 ego 姿勢が無い sample があります: {missing}")
        for other in others:
            center, yaw = _move_box_between_egos(edited, source_pose, poses[other["sample_token"]])
            repo.update_box(other["id"], {
                "center_ego": [round(v, 3) for v in center],
                "size_wlh": size,
                "yaw_ego": round(yaw, 5),
                "label": label,
                "manually_modified": True,
            })
            num_applied += 1
            num_overwritten += bool(other.get("manually_modified"))
        repo.update_box(box_id, {
            "center_ego": [round(v, 3) for v in edited["center_ego"]],
            "size_wlh": size,
            "yaw_ego": edited["yaw_ego"],
            "label": label,
            "manually_modified": True,
        })
        _materialize(session, dataset_id, scene_token)
    logger.info("saved boxfitting manual box %s to all frames of track %s (%d boxes, %d overwritten)",
                box_id, old["manual_track_id"], num_applied, num_overwritten)
    return {"box_id": box_id, "num_applied": num_applied, "num_overwritten": num_overwritten}


# ── 隣のフレームへの追加（Add to Prev / Add to Next）──────────────────────────

ADJACENT_PREV = "prev"
ADJACENT_NEXT = "next"


def _ordered_manual_samples(session, dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
    """manual の sample を時刻順に（token と timestamp [s]）."""
    manual = {s["sample_token"] for s in DepthBoxFittingManualRepository(session).list_samples(
        dataset_id, scene_token)}
    return [{"token": s["token"], "time": float(s["timestamp"]) * 1e-6}
            for s in SceneRepository(session).list_samples(scene_token) if s["token"] in manual]


def _adjacent_targets(
    samples: list[dict[str, Any]], track_tokens: set[str], sample_token: str,
) -> dict[str, str | None]:
    """選択中の sample の直前・直後の manual sample（トラックの箱が既にあれば None）."""
    order = [s["token"] for s in samples]
    if sample_token not in order:
        return {ADJACENT_PREV: None, ADJACENT_NEXT: None}
    i = order.index(sample_token)
    prev_token = order[i - 1] if i > 0 else None
    next_token = order[i + 1] if i + 1 < len(order) else None
    return {ADJACENT_PREV: prev_token if prev_token not in track_tokens else None,
            ADJACENT_NEXT: next_token if next_token not in track_tokens else None}


def adjacent_targets(
    dataset_id: str, scene_token: str, sample_token: str, manual_track_id: str,
) -> dict[str, str | None]:
    """Add to Prev / Add to Next で箱を置ける sample（置けなければ None）."""
    with read_only_session() as session:
        samples = _ordered_manual_samples(session, dataset_id, scene_token)
        track_tokens = {b["sample_token"] for b in DepthBoxFittingManualRepository(
            session).list_track_boxes(dataset_id, scene_token, manual_track_id)}
    return _adjacent_targets(samples, track_tokens, sample_token)


def _axial_diff(a: float, b: float) -> float:
    """a から b への角度差（-pi〜pi）. 90° を超えるなら前後の反転とみなし、軸として最短の差にする."""
    d = float(np.arctan2(np.sin(b - a), np.cos(b - a)))
    if abs(d) > np.pi / 2:
        d -= np.sign(d) * np.pi
    return d


def interpolate_adjacent_box(
    selected: dict[str, Any], selected_time: float, target_time: float,
    others: list[tuple[float, dict[str, Any]]],
) -> dict[str, Any]:
    """設置先の sample の基準 ego 座標でのボックス（center_ego / yaw_ego）を求める.

    selected と others（(時刻, 箱) のリスト）はどれも設置先の基準 ego 座標に移したもの。
    設置先の両側に箱があれば、両側の最寄りの箱から時刻で線形補間する（角度は最短回り。
    90° を超える差は前後の反転とみなす）。選択中の側にしか無ければ、選択中の箱と
    その先の最寄りの箱から位置だけを外挿し、角度は選択中の箱のままにする。
    他に箱が無ければ、選択中の箱と同じ位置（グローバル座標）に置く。
    """
    sel_center = np.asarray(selected["center_ego"], dtype=np.float64)
    sel_yaw = float(selected["yaw_ego"])
    forward = target_time > selected_time  # 選択中の箱より後ろへ置くか
    # 設置先から見て選択中の箱と反対側の最寄りの箱
    far_side = [(t, b) for t, b in others if (t > target_time) == forward]
    if far_side:
        t_far, far = min(far_side, key=lambda x: abs(x[0] - target_time))
        w = (target_time - selected_time) / (t_far - selected_time)
        far_center = np.asarray(far["center_ego"], dtype=np.float64)
        center = sel_center + w * (far_center - sel_center)
        yaw = sel_yaw + w * _axial_diff(sel_yaw, float(far["yaw_ego"]))
        return {"center_ego": center.tolist(), "yaw_ego": float(yaw), "method": "interpolate"}
    # 選択中の側だけ: 選択中の箱とその先の最寄りの箱で位置を外挿する
    near_side = [(t, b) for t, b in others if (t < selected_time) == forward]
    if near_side:
        t_near, near = min(near_side, key=lambda x: abs(x[0] - selected_time))
        w = (target_time - selected_time) / (selected_time - t_near)
        near_center = np.asarray(near["center_ego"], dtype=np.float64)
        center = sel_center + w * (sel_center - near_center)
        return {"center_ego": center.tolist(), "yaw_ego": sel_yaw, "method": "extrapolate"}
    return {"center_ego": sel_center.tolist(), "yaw_ego": sel_yaw, "method": "copy"}


def add_to_adjacent(
    dataset_id: str, scene_token: str, box_id: str, direction: str,
) -> dict[str, Any]:
    """選択中の箱のトラックに、直前（prev）・直後（next）の sample の箱を足す.

    寸法・ラベル・トラックは選択中の箱と同じ。位置・角度は interpolate_adjacent_box で
    決める（補間はグローバル座標で行う。全ての箱を設置先の基準 ego 座標へ移してから
    補間するのと同じ）。点群から求めた箱ではないので、手修正フラグを立てる
    （Rerun Track Smoother で動かさない）。

    Returns:
        ``{"box_id", "sample_token", "method"}``
    """
    if direction not in (ADJACENT_PREV, ADJACENT_NEXT):
        raise ValueError(f"direction は prev / next です: {direction}")
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        selected = repo.get_box(box_id)
        if selected is None:
            raise ValueError("ボックスが見つかりません（削除された可能性があります）")
        track = repo.list_track_boxes(dataset_id, scene_token, selected["manual_track_id"])
        selected = next(b for b in track if b["id"] == box_id)
        samples = _ordered_manual_samples(session, dataset_id, scene_token)
        target = _adjacent_targets(samples, {b["sample_token"] for b in track},
                                   selected["sample_token"])[direction]
        if target is None:
            raise ValueError("直前・直後の Sample が無いか、既に同じトラックの箱があります")
        time_of = {s["token"]: s["time"] for s in samples}
        frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
        poses = _reference_ego_poses(frames)
        missing = sorted({b["sample_token"] for b in track} | {target})
        missing = [t for t in missing if t not in poses or t not in time_of]
        if missing:
            raise ValueError(f"基準 ego 姿勢か時刻が無い sample があります: {missing}")

        def moved(box: dict[str, Any]) -> dict[str, Any]:
            center, yaw = _move_box_between_egos(
                box_geometry(box), poses[box["sample_token"]], poses[target])
            return {"center_ego": center, "yaw_ego": yaw}

        placed = interpolate_adjacent_box(
            moved(selected), time_of[selected["sample_token"]], time_of[target],
            [(time_of[b["sample_token"]], moved(b)) for b in track if b["id"] != box_id])
        msample = repo.get_sample(target)
        new_id = repo.create_box(dataset_id, msample["id"], {
            "manual_track_id": selected["manual_track_id"],
            "label": selected["label"],
            "center_ego": [round(float(v), 3) for v in placed["center_ego"]],
            "size_wlh": [float(v) for v in selected["size_wlh"]],
            "yaw_ego": round(float(placed["yaw_ego"]), 5),
            "manually_modified": True,
        })
        _materialize(session, dataset_id, scene_token)
    logger.info("added boxfitting manual box %s to %s sample %s of track %s (%s)",
                new_id, direction, target, selected["manual_track_id"], placed["method"])
    return {"box_id": new_id, "sample_token": target, "method": placed["method"]}


def count_track_boxes(dataset_id: str, scene_token: str, manual_track_id: str) -> int:
    with read_only_session() as session:
        return len(DepthBoxFittingManualRepository(session).list_track_boxes(
            dataset_id, scene_token, manual_track_id))


def delete_box(dataset_id: str, scene_token: str, box_id: str) -> int:
    """ボックスを 1 つ削除する（sample 行は残す）."""
    with session_scope() as session:
        n = DepthBoxFittingManualRepository(session).delete_boxes([box_id])
        _materialize(session, dataset_id, scene_token)
    return n


def delete_track(dataset_id: str, scene_token: str, manual_track_id: str) -> int:
    """トラックの全 sample のボックスを削除する. 削除数を返す."""
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        ids = [b["id"] for b in repo.list_track_boxes(dataset_id, scene_token, manual_track_id)]
        n = repo.delete_boxes(ids)
        _materialize(session, dataset_id, scene_token)
    logger.info("deleted boxfitting manual track %s: %d boxes", manual_track_id, n)
    return n


# ── トラックの結合（Merge with Selected）────────────────────────────────────

def _box_corners_xy(box: dict[str, Any]) -> list[list[float]]:
    """箱の BEV の 4 隅（凸包を持たない箱＝Add BBox で足した箱の代わりに使う）."""
    width, length = float(box["size_wlh"][0]), float(box["size_wlh"][1])
    cx, cy = float(box["center_ego"][0]), float(box["center_ego"][1])
    yaw = float(box.get("yaw_ego") or 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    return [[cx + u * c - v * s, cy + u * s + v * c]
            for u, v in ((length / 2, width / 2), (length / 2, -width / 2),
                         (-length / 2, -width / 2), (-length / 2, width / 2))]


def _hull_row(box: dict[str, Any]) -> dict[str, Any]:
    """merged_box へ渡す行（凸包が無ければ箱の 4 隅を凸包とみなす）."""
    hull = (box.get("hull_xy") or {}).get("points") or _box_corners_xy(box)
    return {**box, "hull_xy": {"points": hull}}


def _run_params(session, dataset_id: str, scene_token: str, key: str) -> dict[str, Any] | None:
    """引き継ぎ元の run（sample 数の多い順）のうち、key を持つ box_fitting_params."""
    repo = DepthBoxFittingManualRepository(session)
    sources = Counter(s["source_params_id"] for s in repo.list_samples(dataset_id, scene_token)
                      if s.get("source_params_id"))
    for params_id, _ in sources.most_common():
        run = DepthBoxFittingRepository(session).get_run(params_id)
        params = (run or {}).get("box_fitting_params") or {}
        if params.get(key):
            return params
    return None


def _size_params(session, dataset_id: str, scene_token: str) -> dict[str, Any]:
    """寸法補正の設定. 引き継ぎ元の run の値を使い、run が無ければ config の値."""
    params = _run_params(session, dataset_id, scene_token, "size_correction")
    if params is not None:
        return params
    settings = get_settings()
    return {
        "box_sizes": {k: [float(x) for x in v] for k, v in settings.DEFAULT_BOX_SIZES.items()},
        "size_correction": {
            "height": {"methods": dict(settings.BOX_HEIGHT_CORRECTIONS),
                       "percentile": float(settings.BOX_HEIGHT_CORRECTION_PERCENTILE_DEFAULT)},
            "width": {"methods": dict(settings.BOX_WIDTH_CORRECTIONS),
                      "percentile": float(settings.BOX_WIDTH_CORRECTION_PERCENTILE_DEFAULT)},
            "length": {"methods": dict(settings.BOX_LENGTH_CORRECTIONS),
                       "percentile": float(settings.BOX_LENGTH_CORRECTION_PERCENTILE_DEFAULT)},
            "min_frames": int(settings.BOX_SIZE_CORRECTION_MIN_FRAMES_DEFAULT),
        },
    }


def _box_source_fits(
    session, scene_token: str, boxes: list[dict[str, Any]], source_of: dict[str, str | None],
) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """箱ごとの、それを作った引き継ぎ元の run の行（カメラ, box_fittings の行）.

    run の行のうち、``member_key`` が箱の ``source_member_keys`` に入るもの（点群を捨てた
    メンバーも含む）。鍵を持たない箱（Add BBox / Add to Prev / Add to Next で足したもの）と、
    引き継ぎ元の run が無い sample の箱は空。
    """
    out: dict[str, list[tuple[str, dict[str, Any]]]] = {b["id"]: [] for b in boxes}
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in boxes:
        run_id = source_of.get(b["sample_token"])
        if run_id and b.get("source_member_keys"):
            by_run[run_id].append(b)
    if not by_run:
        return out
    frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
    frame_of = {f["token"]: f for f in frames}
    depth_repo = DepthBoxFittingRepository(session)
    for run_id, run_boxes in by_run.items():
        wanted = {(b["sample_token"], k): b["id"] for b in run_boxes
                  for k in b["source_member_keys"]}
        tokens = sorted({f["token"] for f in frames
                         if f["sample_token"] in {b["sample_token"] for b in run_boxes}})
        for sd_token, fits in depth_repo.list_box_fittings_by_run(
                run_id, sample_data_tokens=tokens).items():
            frame = frame_of.get(sd_token)
            if frame is None:
                continue
            for fit in fits:
                box_id = wanted.get((frame["sample_token"], member_key(fit, frame["channel"])))
                if box_id is not None:
                    out[box_id].append((frame["channel"], fit))
    return out


def _box_instances(
    session, dataset_id: str, scene_token: str, boxes: list[dict[str, Any]],
    source_of: dict[str, str | None],
) -> dict[str, list[tuple[str, int]]]:
    """箱ごとの、それを作った引き継ぎ元の run のインスタンス（カメラ, Instance Tracking の track_id）."""
    fits = _box_source_fits(session, scene_token, boxes, source_of)
    return {box_id: sorted({(channel, int(fit["track_id"])) for channel, fit in rows})
            for box_id, rows in fits.items()}


def box_source_instances(dataset_id: str, scene_token: str, box: dict[str, Any]) -> list[tuple[str, int]]:
    """箱を作った引き継ぎ元の run のインスタンス（カメラ, Instance Tracking の track_id）.

    鍵を持たない箱（Add BBox / Add to Prev / Add to Next で足したもの）は空。
    """
    if not box.get("source_member_keys"):
        return []
    with read_only_session() as session:
        source_of = {s["sample_token"]: s["source_params_id"]
                     for s in DepthBoxFittingManualRepository(session).list_samples(
                         dataset_id, scene_token)
                     if s["sample_token"] == box["sample_token"]}
        return _box_instances(session, dataset_id, scene_token, [box], source_of)[box["id"]]


def track_motion_warning(dataset_id: str, scene_token: str, manual_track_id: str) -> dict[str, Any] | None:
    """Save to All Frames の前に、最後の Track Smoother がトラックを移動と判定していたかを調べる.

    箱ごとの判定は、manual で Rerun Track Smoother していればその記録（``track_smoother_record``）、
    していなければ引き継ぎ元の run の Track Smoother の記録（``fit_metrics["motion_correction"]``）。
    記録の無い箱と「短い」判定の箱は数えない。1 箱でも「移動」なら警告する。

    Returns:
        警告が無ければ None。あれば ``{"num_moving", "num_boxes", "max_speed"（m/s か None）,
        "rerun"（manual の Rerun の判定か）, "stale"（判定より後に編集があったか）}``
    """
    with read_only_session() as session:
        repo = DepthBoxFittingManualRepository(session)
        boxes = repo.list_track_boxes(dataset_id, scene_token, manual_track_id)
        state = repo.get_scene_state(dataset_id, scene_token) or {}
        ran_at, edited_at = state.get("track_smoother_ran_at"), state.get("edited_at")
        if ran_at:
            records = {b["id"]: [(b.get("track_smoother_record") or {}).get("motion_correction")]
                       for b in boxes}
        else:
            source_of = {s["sample_token"]: s["source_params_id"]
                         for s in repo.list_samples(dataset_id, scene_token)}
            fits = _box_source_fits(session, scene_token, boxes, source_of)
            records = {box_id: [(fit.get("fit_metrics") or {}).get("motion_correction")
                                for _, fit in rows] for box_id, rows in fits.items()}
    num_moving, speeds = 0, []
    for rows in records.values():
        moving = [r for r in rows if r and r.get("kind") == "moving"]
        if moving:
            num_moving += 1
            speeds += [float(r["speed"]) for r in moving if r.get("speed") is not None]
    if not num_moving:
        return None
    stale = (bool(edited_at and edited_at > ran_at) if ran_at
             else any(b.get("manually_modified") for b in boxes))
    return {"num_moving": num_moving, "num_boxes": len(boxes),
            "max_speed": max(speeds) if speeds else None, "rerun": bool(ran_at), "stale": stale}


def merge_warnings(
    dataset_id: str, scene_token: str, target_track_id: str, other_track_id: str,
) -> dict[str, Any]:
    """Merge with Selected の前に、別物体を結合しようとしていないかを調べる.

    - instance_conflicts: 両方のトラックに箱がある sample で、同じカメラにそれぞれの箱を作った
      インスタンス（Instance Tracking の別のマスク）がある組
    - labels: ラベルが違えば (target のラベル, other のラベル)
    - distance: 位置が離れすぎていれば、その箱の組（同じ sample に両方あれば、そのうち最も
      離れた組を上限 MANUAL_MERGE_WARN_DISTANCE_M と比べる。無ければ時刻の最も近い組を、
      上限 MANUAL_MERGE_WARN_DISTANCE_M + MANUAL_MERGE_WARN_SPEED_MPS × 時刻差と比べる。
      距離はグローバル座標の XY）

    Returns:
        ``{"instance_conflicts": [{"sample_idx", "sample_token", "channel", "target", "other"}],
        "labels": tuple | None, "distance": dict | None}``（target / other はその
        カメラの Instance Tracking の track_id のリスト）
    """
    settings = get_settings()
    with read_only_session() as session:
        repo = DepthBoxFittingManualRepository(session)
        target = repo.list_track_boxes(dataset_id, scene_token, target_track_id)
        other = repo.list_track_boxes(dataset_id, scene_token, other_track_id)
        if not target or not other:
            raise ValueError("結合するトラックが見つかりません（削除された可能性があります）")
        source_of = {s["sample_token"]: s["source_params_id"]
                     for s in repo.list_samples(dataset_id, scene_token)}
        samples = SceneRepository(session).list_samples(scene_token)
        frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
        instances = _box_instances(session, dataset_id, scene_token, target + other, source_of)
    idx_of = {s["token"]: i for i, s in enumerate(samples)}
    time_of = {s["token"]: float(s["timestamp"]) * 1e-6 for s in samples}
    poses = _reference_ego_poses(frames)

    # 1) 同じ sample・同じカメラに、それぞれの箱を作った別のインスタンスがある
    conflicts = []
    other_by_sample = defaultdict(list)
    for b in other:
        other_by_sample[b["sample_token"]].append(b)
    for a in target:
        for b in other_by_sample.get(a["sample_token"], []):
            cams_a, cams_b = defaultdict(list), defaultdict(list)
            for cam, tid in instances[a["id"]]:
                cams_a[cam].append(tid)
            for cam, tid in instances[b["id"]]:
                cams_b[cam].append(tid)
            for cam in sorted(set(cams_a) & set(cams_b)):
                conflicts.append({"sample_idx": idx_of.get(a["sample_token"]),
                                  "sample_token": a["sample_token"], "channel": cam,
                                  "target": cams_a[cam], "other": cams_b[cam]})
    conflicts.sort(key=lambda c: (c["sample_idx"] is None, c["sample_idx"], c["channel"]))

    # 2) ラベル（トラック内で揃っている。念のため多数派）
    def label_of(boxes: list[dict[str, Any]]) -> str:
        return Counter(b["label"] for b in boxes).most_common(1)[0][0]
    labels = (label_of(target), label_of(other))

    # 3) 位置: 全ての箱を 1 つの sample の基準 ego 座標へ移して XY の距離を測る（グローバルと同じ距離）
    ref_pose = poses.get(target[0]["sample_token"])
    distance = None
    if ref_pose is not None and all(b["sample_token"] in poses and b["sample_token"] in time_of
                                    for b in target + other):
        def xy(box: dict[str, Any]) -> np.ndarray:
            center, _ = _move_box_between_egos(box_geometry(box), poses[box["sample_token"]],
                                               ref_pose)
            return np.asarray(center[:2])
        pairs = [(abs(time_of[a["sample_token"]] - time_of[b["sample_token"]]),
                  float(np.linalg.norm(xy(a) - xy(b))), a, b)
                 for a in target for b in other]
        same = [p for p in pairs if p[2]["sample_token"] == p[3]["sample_token"]]
        dt, dist, a, b = (max(same, key=lambda p: p[1]) if same
                          else min(pairs, key=lambda p: (p[0], p[1])))
        limit = (settings.MANUAL_MERGE_WARN_DISTANCE_M
                 + settings.MANUAL_MERGE_WARN_SPEED_MPS * dt)
        if dist > limit:
            distance = {"distance": round(dist, 2), "limit": round(limit, 2),
                        "dt": round(dt, 2), "same_sample": bool(same),
                        "target_sample_idx": idx_of.get(a["sample_token"]),
                        "other_sample_idx": idx_of.get(b["sample_token"])}
    return {"instance_conflicts": conflicts,
            "labels": labels if labels[0] != labels[1] else None,
            "distance": distance}


def merge_tracks(
    dataset_id: str, scene_token: str, target_track_id: str, other_track_id: str,
) -> dict[str, Any]:
    """2 つのトラックを結合する（Merge with Selected）.

    結合後のトラック ID は target_track_id（Select for Merge で選んだボックスのもの）。

    1. 両方のトラックのボックスがある sample は、2 つを合体した箱を新しいボックスにする
       （common/box_merge.merged_box。点数で重み付けした yaw、凸包をまとめて囲む矩形、
       下面は低い方・上面は高い方）。点数が多い方の行を残して書き換え、もう一方は削除する
    2. ラベルは点数の合計が多い方のトラックのものに揃える
    3. 結合後のトラックの全 sample で寸法を補正する（高さ → 見えている面の判定 → 幅 → 長さ。
       Box Fitting の box_merged_track 単位の補正と同じで、設定は引き継ぎ元の run の値）。
       ただし手修正のボックスを含むときは、最後に手修正した箱の寸法に揃える
       （Save BBox と同じ当て直し方）

    Returns:
        ``{"num_boxes", "num_combined", "label", "size_source"}``
    """
    if target_track_id == other_track_id:
        raise ValueError("同じトラックどうしは結合できません")
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        target = repo.list_track_boxes(dataset_id, scene_token, target_track_id)
        other = repo.list_track_boxes(dataset_id, scene_token, other_track_id)
        if not target or not other:
            raise ValueError("結合するトラックが見つかりません（削除された可能性があります）")

        def points(boxes: list[dict[str, Any]]) -> int:
            return sum(int(b.get("num_points") or 0) for b in boxes)

        # ラベル: 点数の合計が多い方（同数なら Select for Merge で選んだ方）
        label = (other if points(other) > points(target) else target)[0]["label"]
        # 手修正の寸法（結合前の箱から。最後に手修正したもの）
        edited = [b for b in target + other if b.get("manually_modified")]
        edited_size = (max(edited, key=lambda b: b["updated_at"])["size_wlh"]
                       if edited else None)

        by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for box in target + other:
            by_sample[box["sample_token"]].append(box)

        kept: list[dict[str, Any]] = []
        removed: list[str] = []
        num_combined = 0
        for boxes in by_sample.values():
            if len(boxes) == 1:
                kept.append(boxes[0])
                continue
            # 1 sample に 1 トラックのボックスは 1 つのはずだが、念のため全てまとめる
            num_combined += 1
            primary = max(boxes, key=lambda b: int(b.get("num_points") or 0))
            box = merged_box([{"row": _hull_row(b), "weight": float(b.get("num_points") or 0)}
                              for b in boxes])
            hull = convex_hull_2d(np.asarray(box["hull"], dtype=float))
            kept.append({
                **primary,
                "center_ego": box["center_ego"], "size_wlh": box["size_wlh"],
                "yaw_ego": box["yaw_ego"],
                "hull_xy": {"points": np.round(np.asarray(hull, dtype=float), 3).tolist()},
                "num_points": sum(int(b.get("num_points") or 0) for b in boxes),
                "num_points_lidar": sum(int(b.get("num_points_lidar") or 0) for b in boxes),
                "has_lidar": any(b.get("has_lidar") for b in boxes),
                "manually_modified": any(b.get("manually_modified") for b in boxes),
                # 点群の色分けのため、合体したどちらの点群もこの箱に属させる
                "source_member_keys": sorted({k for b in boxes
                                              for k in (b.get("source_member_keys") or [])}),
            })
            removed += [b["id"] for b in boxes if b["id"] != primary["id"]]

        # 寸法の補正（行はその場で書き換える）
        if edited_size is not None:
            size_source = "manual"
            for box in kept:
                box |= _resize_like(box, list(edited_size))
        else:
            size_source = "correction"
            fitted = [(target_track_id, label, box,
                       tuple(box.get("sensor_origin_xy") or box["center_ego"][:2]),
                       box["sample_token"]) for box in kept]
            correct_box_sizes(fitted, _size_params(session, dataset_id, scene_token))

        repo.delete_boxes(removed)
        for box in kept:
            repo.update_box(box["id"], {
                "manual_track_id": target_track_id, "label": label,
                "center_ego": [round(float(v), 3) for v in box["center_ego"]],
                "size_wlh": [round(float(v), 3) for v in box["size_wlh"]],
                "yaw_ego": float(box["yaw_ego"]),
                **{k: box[k] for k in ("hull_xy", "num_points", "num_points_lidar",
                                       "has_lidar", "manually_modified", "source_member_keys")
                   if k in box},
            })
        _materialize(session, dataset_id, scene_token)
    logger.info("merged boxfitting manual track %s into %s: %d boxes (%d combined, size=%s)",
                other_track_id, target_track_id, len(kept), num_combined, size_source)
    return {"num_boxes": len(kept), "num_combined": num_combined, "label": label,
            "size_source": size_source}


# ── Track Smoother の再実行（Rerun Track Smoother）──────────────────────────

def _default_smoother_params() -> dict[str, Any]:
    """引き継ぎ元の run が無い（または古い）ときの Track Smoother の設定（config の値）."""
    s = get_settings()
    return {
        "enabled": True,
        "min_frames": int(s.TRACK_SMOOTHER_MIN_FRAMES_DEFAULT),
        "outlier_threshold": float(s.TRACK_SMOOTHER_OUTLIER_THRESHOLD_DEFAULT),
        "num_iters": int(s.TRACK_SMOOTHER_NUM_ITERS_DEFAULT),
        "initial_velocity_var": float(s.TRACK_SMOOTHER_INITIAL_VELOCITY_VAR),
        "measurement_noise": {k: {a: [float(x) for x in c] for a, c in v.items()}
                              for k, v in s.TRACK_SMOOTHER_MEASUREMENT_NOISE.items()},
        "process_noise": {k: float(v) for k, v in s.TRACK_SMOOTHER_PROCESS_NOISE.items()},
        "static_radius": float(s.TRACK_SMOOTHER_STATIC_RADIUS_DEFAULT),
        "static_spread_percentile": float(s.TRACK_SMOOTHER_STATIC_SPREAD_PERCENTILE),
        "static_max_displacement": float(s.TRACK_SMOOTHER_STATIC_MAX_DISPLACEMENT_DEFAULT),
        "static_max_speed": float(s.TRACK_SMOOTHER_STATIC_MAX_SPEED_DEFAULT),
        "static_link_distance": float(s.TRACK_SMOOTHER_STATIC_LINK_DISTANCE_DEFAULT),
        "static_bottom_percentile": float(s.TRACK_SMOOTHER_STATIC_BOTTOM_PERCENTILE_DEFAULT),
        "track_orient_diff_deg": float(s.TRACK_SMOOTHER_TRACK_ORIENT_DIFF_DEFAULT),
        "neighbor_orient_diff_deg": float(s.TRACK_SMOOTHER_NEIGHBOR_ORIENT_DIFF_DEFAULT),
        "search_length": float(s.STABLE_TRACK_ORIENT_SEARCH_LENGTH),
        "search_width": float(s.STABLE_TRACK_ORIENT_SEARCH_WIDTH),
        "max_link_gap": float(s.TRACK_SMOOTHER_MAX_LINK_GAP_DEFAULT),
        "link_threshold_4d": float(s.TRACK_SMOOTHER_LINK_THRESHOLD_4D),
        "link_threshold_2d": float(s.TRACK_SMOOTHER_LINK_THRESHOLD_2D),
        "correct_moving_position": bool(s.TRACK_SMOOTHER_CORRECT_MOVING_POSITION_DEFAULT),
        "position_gate": float(s.TRACK_SMOOTHER_POSITION_GATE),
        "min_position_correction": float(s.TRACK_SMOOTHER_MIN_POSITION_CORRECTION_DEFAULT),
        "min_speed_heading": float(s.TRACK_SMOOTHER_MIN_SPEED_HEADING_DEFAULT),
        "heading_diff_deg": float(s.TRACK_SMOOTHER_HEADING_DIFF_DEFAULT),
    }


def rerun_track_smoother(dataset_id: str, scene_token: str) -> dict[str, Any]:
    """manual の全ボックスに Track Smoother 以降の処理をやり直す.

    推論サーバーの同期 API（/depth-boxfitting/track-smoother）で、manual のトラックを
    box_merged_track とみなして、平滑化・静止判定・静止 / 移動トラックの結合と補正・
    結合したトラックの寸法補正を行い、結果のボックスとトラック ID で manual を更新する。

    - 手修正のボックスは観測には使うが、位置・角度・寸法を変えない
    - 手修正のボックスを含むトラック（結合後のものを含む）は、寸法を補正で求めず、
      最後に手修正した箱の寸法に揃える（Save BBox と同じ当て直し方）
    - パラメータは引き継ぎ元の run のもの（run が無ければ config の値）

    Returns:
        ``{"num_boxes", "num_changed", "num_tracks_before", "num_tracks_after",
        "num_position_corrected",
        "num_yaw_corrected", "num_size_corrected", "num_manual_size_tracks", "diagnostics"}``
    """
    # 推論サーバーへの問い合わせ中はトランザクションを持たない
    with read_only_session() as session:
        boxes = [b for bs in DepthBoxFittingManualRepository(session).list_boxes(
            dataset_id, scene_token, with_updated_at=True).values() for b in bs]
        if not boxes:
            raise ValueError("manual にボックスがありません")
        frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
        params = dict(_size_params(session, dataset_id, scene_token))
        smoother_run = _run_params(session, dataset_id, scene_token, "track_smoother")
        params["track_smoother"] = ((smoother_run or {}).get("track_smoother")
                                    or _default_smoother_params())
    poses = _reference_ego_poses(frames)
    payload = {
        "boxes": [{
            "id": b["id"], "track_id": b["manual_track_id"], "label": b["label"],
            "sample_token": b["sample_token"],
            "center_ego": [float(v) for v in b["center_ego"]],
            "size_wlh": [float(v) for v in b["size_wlh"]],
            "yaw_ego": float(b.get("yaw_ego") or 0.0),
            "sensor_origin_xy": b.get("sensor_origin_xy"),
            "has_lidar": bool(b.get("has_lidar")),
            "fixed": bool(b.get("manually_modified")),
        } for b in boxes if b["sample_token"] in poses],
        "reference_ego_poses": {t: poses[t] for t in {b["sample_token"] for b in boxes}
                                if t in poses},
        "box_fitting_params": params,
    }
    response = inference_client.rerun_track_smoother(payload)
    results = {r["id"]: r for r in response["boxes"]}

    by_id = {b["id"]: b for b in boxes}
    updated: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for box_id, r in results.items():
        box = by_id[box_id]
        if box.get("manually_modified"):
            updated[box_id] = {**box, "manual_track_id": r["global_track_id"]}
        else:
            updated[box_id] = {**box, "manual_track_id": r["global_track_id"],
                               "center_ego": r["center_ego"], "size_wlh": r["size_wlh"],
                               "yaw_ego": r["yaw_ego"]}
        # Track Smoother タブの表示用（推論パイプラインの fit_metrics と同じ形）
        records[box_id] = {
            "motion_correction": r.get("motion_correction"),
            "motion_corrected": (box_geometry(box) if box.get("manually_modified")
                                 else r.get("motion_corrected")),
        }

    # 手修正のボックスを含むトラックは、最後に手修正した箱の寸法に揃える
    tracks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for box in updated.values():
        tracks[box["manual_track_id"]].append(box)
    manual_size_tracks = 0
    for track_boxes in tracks.values():
        edited = [b for b in track_boxes if b.get("manually_modified")]
        if not edited:
            continue
        manual_size_tracks += 1
        size = list(max(edited, key=lambda b: b["updated_at"])["size_wlh"])
        for box in track_boxes:
            if not box.get("manually_modified"):
                box |= _resize_like(box, size)

    def changed(box: dict[str, Any]) -> bool:
        old = by_id[box["id"]]
        if box["manual_track_id"] != old["manual_track_id"]:
            return True
        moved = max(abs(float(a) - float(b)) for a, b in zip(box["center_ego"], old["center_ego"]))
        resized = max(abs(float(a) - float(b)) for a, b in zip(box["size_wlh"], old["size_wlh"]))
        dyaw = abs((float(box["yaw_ego"]) - float(old["yaw_ego"] or 0.0) + np.pi)
                   % (2 * np.pi) - np.pi)
        return moved > _MOVE_EPS or resized > _SIZE_EPS or dyaw > 1e-4

    num_changed = sum(changed(b) for b in updated.values())
    with session_scope() as session:
        repo = DepthBoxFittingManualRepository(session)
        for box_id, box in updated.items():
            if box.get("manually_modified"):
                repo.update_box(box_id, {"manual_track_id": box["manual_track_id"],
                                         "track_smoother_record": records[box_id]},
                                touch=False)
                continue
            repo.update_box(box_id, {
                "manual_track_id": box["manual_track_id"],
                "center_ego": [round(float(v), 3) for v in box["center_ego"]],
                "size_wlh": [round(float(v), 3) for v in box["size_wlh"]],
                "yaw_ego": round(float(box["yaw_ego"]), 5),
                "track_smoother_record": records[box_id],
            })
        _materialize(session, dataset_id, scene_token)
        # 編集日時（_materialize で記録）より後にする。これより後の編集で結果が古くなる
        repo.update_scene_state(
            dataset_id, scene_token, track_smoother_ran_at=datetime.now(timezone.utc),
            track_smoother_diagnostics=response.get("diagnostics") or {})

    stats = {
        "num_boxes": len(updated),
        # 位置・角度・寸法・トラック ID のどれかが実際に変わったボックスの数
        "num_changed": num_changed,
        "num_tracks_before": len({b["manual_track_id"] for b in boxes}),
        "num_tracks_after": len(tracks),
        "num_position_corrected": sum(r["position_corrected"] for r in results.values()),
        "num_yaw_corrected": sum(r["yaw_corrected"] for r in results.values()),
        "num_size_corrected": sum(r["size_corrected"] for r in results.values()),
        "num_manual_size_tracks": manual_size_tracks,
        "diagnostics": response.get("diagnostics") or {},
    }
    logger.info("reran track smoother on boxfitting manual of scene %s: %s", scene_token,
                {k: v for k, v in stats.items() if k != "diagnostics"})
    return stats


# ── source='manual' のアノテーション ─────────────────────────────────────────

def materialize(dataset_id: str, scene_token: str) -> int:
    """シーンの source='manual' のアノテーションを manual ボックスから作り直す."""
    with session_scope() as session:
        return _materialize(session, dataset_id, scene_token)


def _materialize(session, dataset_id: str, scene_token: str) -> int:
    """作り直しの本体（呼び出し側のトランザクション内で行う）. 作成数を返す.

    manual_track_id ごとに Instance を 1 つ作り、prev/next チェーンを張る。
    ボックスは sample の基準 ego 座標なので、基準 ego 姿勢で global へ移す。
    """
    repo = DepthBoxFittingManualRepository(session)
    # ボックスを変える操作はすべてここを通るので、編集日時もここで記録する
    repo.touch_scene(dataset_id, scene_token)
    repo.delete_manual_annotations(scene_token)
    boxes_by_sample = repo.list_boxes(dataset_id, scene_token)
    if not any(boxes_by_sample.values()):
        return 0

    samples = SceneRepository(session).list_samples(scene_token)
    order = {s["token"]: s["sample_idx"] for s in samples}
    frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
    reference_poses = _reference_ego_poses(frames)
    categories = {
        name: token for token, name in session.execute(
            select(Category.token, Category.name).where(Category.dataset_id == dataset_id)
        )
    }

    tracks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for boxes in boxes_by_sample.values():
        for box in boxes:
            tracks[box["manual_track_id"]].append(box)

    instance_tokens: list[str] = []
    created = 0
    for track_id, boxes in tracks.items():
        # トラック内のラベルは揃える前提だが、ずれていれば多数決にする
        label = Counter(b["label"] for b in boxes).most_common(1)[0][0]
        category_token = categories.get(label_to_nusc_category(label) or "")
        if category_token is None:
            logger.warning("category not found for label %r; manual track %s skipped",
                           label, track_id)
            continue
        instance_token = str(uuid.uuid4())
        session.add(Instance(
            token=instance_token, dataset_id=dataset_id,
            category_token=category_token, nbr_annotations=0, source=SOURCE_MANUAL,
        ))
        instance_tokens.append(instance_token)
        for box in sorted(boxes, key=lambda b: order.get(b["sample_token"], 0)):
            pose = reference_poses.get(box["sample_token"])
            if pose is None:
                continue
            center_global = transform_ego_to_global(
                np.asarray(box["center_ego"], dtype=np.float64).reshape(1, 3),
                pose["translation"], pose["rotation"],
            )[0]
            rotation_global = normalize_quaternion(quaternion_multiply(
                normalize_quaternion(pose["rotation"]),
                yaw_to_quaternion(box["yaw_ego"] or 0.0),
            ))
            session.add(SampleAnnotation(
                token=str(uuid.uuid4()), dataset_id=dataset_id,
                sample_token=box["sample_token"], instance_token=instance_token,
                translation=center_global.tolist(), rotation=rotation_global.tolist(),
                size=list(box["size_wlh"]),
                num_lidar_pts=int(box.get("num_points_lidar") or 0), num_radar_pts=0,
                source=SOURCE_MANUAL,
                manually_modified=bool(box.get("manually_modified")),
            ))
            created += 1
    session.flush()
    _update_instance_chains(session, instance_tokens)
    return created
