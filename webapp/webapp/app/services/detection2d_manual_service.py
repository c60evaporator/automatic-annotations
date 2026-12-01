"""manual 編集した 2D ボックスの作成・編集・取り込み.

manual は推論 run とは独立に、フレーム（1 カメラ画像）単位で 1 件だけ持つ。
run から作るときは、run の sample_interval で選ばれる全カメラ画像についてフレーム行を作り、
検出 0 件の画像も「ボックス 0 個の manual フレーム」として残す。
"""
from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import read_only_session, session_scope
from app.models.ann_intermediate import (
    MANUAL_STATUS_AUTO_ANNOTATED,
    MANUAL_STATUS_REVIEWED,
    MANUAL_STATUSES,
    RUN_STATUS_SUCCEEDED,
)
from app.repositories.detection2d import Detection2DRepository
from app.repositories.detection2d_manual import Detection2DManualRepository
from app.repositories.scene import SceneRepository
from app.repositories.sensor import SensorRepository
from app.services.sample_service import select_interval_camera_frames

logger = get_logger(__name__)


# ── 対象フレームの計算 ────────────────────────────────────────────────────────

def _interval_frame_tokens(session, scene_token: str, sample_interval: int) -> list[str]:
    samples = SceneRepository(session).list_samples(scene_token)
    frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
    return [f["token"] for f in select_interval_camera_frames(samples, frames, sample_interval)]


def interval_frame_tokens(scene_token: str, sample_interval: int) -> list[str]:
    """sample_interval で選ばれる全カメラ画像の sample_data_token."""
    with read_only_session() as session:
        return _interval_frame_tokens(session, scene_token, sample_interval)


def _run_boxes_by_frame(session, params_id: str, scene_token: str) -> dict[str, list[dict]]:
    """run のボックスを、run の対象フレーム全体（検出 0 件は空リスト）で返す."""
    det_repo = Detection2DRepository(session)
    run = det_repo.get_run(params_id)
    if run is None:
        raise ValueError(f"Detection2D run が見つかりません: {params_id}")
    if run["status"] != RUN_STATUS_SUCCEEDED:
        raise ValueError(f"成功していない run からは取り込めません: {params_id}")
    if run["scene_token"] != scene_token:
        raise ValueError("別シーンの run です")
    tokens = _interval_frame_tokens(session, scene_token, run["sample_interval"])
    # 論理削除されたボックスは持ち込まない（list_boxes_by_run の既定）
    boxes = det_repo.list_boxes_by_run(params_id)
    return {t: boxes.get(t, []) for t in tokens}


# ── 参照 ──────────────────────────────────────────────────────────────────────

def has_manual(dataset_id: str, scene_token: str) -> bool:
    return bool(list_frames(dataset_id, scene_token))


def list_frames(dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
    with read_only_session() as session:
        return Detection2DManualRepository(session).list_frames(dataset_id, scene_token)


def summarize(dataset_id: str, scene_token: str) -> dict[str, Any]:
    """シーンの manual の件数（UI の一覧表示用）."""
    frames = list_frames(dataset_id, scene_token)
    by_status = {s: 0 for s in MANUAL_STATUSES}
    for f in frames:
        by_status[f["status"]] = by_status.get(f["status"], 0) + 1
    return {
        "nbr_frames": len(frames),
        "nbr_boxes": sum(f["nbr_boxes"] for f in frames),
        "by_status": by_status,
        "updated_at": max((f["updated_at"] for f in frames), default=None),
    }


def load_boxes(
    dataset_id: str,
    scene_token: str,
    *,
    statuses: tuple[str, ...] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """manual ボックスを {sample_data_token: [box, ...]} で返す（0 個のフレームも含む）."""
    with read_only_session() as session:
        return Detection2DManualRepository(session).list_boxes(
            dataset_id, scene_token, statuses=statuses
        )


def count_tracking_runs_using_manual(dataset_id: str, scene_token: str) -> int:
    with read_only_session() as session:
        return Detection2DManualRepository(session).count_tracking_runs_using_manual(
            dataset_id, scene_token
        )


# ── run からの作成・取り込み ──────────────────────────────────────────────────

def create_from_run(dataset_id: str, scene_token: str, params_id: str) -> tuple[int, int]:
    """run のボックスから manual を作る（manual が無いシーンでのみ）.

    Returns:
        (作成したフレーム数, 作成したボックス数)
    """
    with session_scope() as session:
        repo = Detection2DManualRepository(session)
        if repo.list_frames(dataset_id, scene_token):
            raise ValueError("このシーンには既に manual があります")
        boxes_by_frame = _run_boxes_by_frame(session, params_id, scene_token)
        counts = repo.create_frames(
            dataset_id, scene_token, boxes_by_frame, source_params_id=params_id
        )
    logger.info("created manual from run %s: %d frames, %d boxes", params_id, *counts)
    return counts


def _fill_plan(session, dataset_id: str, scene_token: str, params_id: str, replace_auto: bool):
    repo = Detection2DManualRepository(session)
    run_boxes = _run_boxes_by_frame(session, params_id, scene_token)
    existing = {f["sample_data_token"]: f for f in repo.list_frames(dataset_id, scene_token)}
    add = {t: b for t, b in run_boxes.items() if t not in existing}
    replace = {
        t: b for t, b in run_boxes.items()
        if replace_auto and t in existing
        and existing[t]["status"] == MANUAL_STATUS_AUTO_ANNOTATED
    }
    replace_frame_ids = [existing[t]["id"] for t in replace]
    return add, replace, replace_frame_ids


def plan_fill(
    dataset_id: str, scene_token: str, params_id: str, *, replace_auto: bool
) -> dict[str, int]:
    """Fill From Run で追加・置き換えされる件数を見積もる."""
    with read_only_session() as session:
        add, replace, _ = _fill_plan(session, dataset_id, scene_token, params_id, replace_auto)
    return {
        "add_frames": len(add),
        "add_boxes": sum(len(b) for b in add.values()),
        "replace_frames": len(replace),
        "replace_boxes": sum(len(b) for b in replace.values()),
    }


def fill_from_run(
    dataset_id: str, scene_token: str, params_id: str, *, replace_auto: bool
) -> dict[str, int]:
    """manual が無いフレームを run のボックスで埋める.

    replace_auto=True なら、auto-annotated のフレームも run のボックスで置き換える
    （reviewed / approved のフレームは触らない）。
    """
    with session_scope() as session:
        repo = Detection2DManualRepository(session)
        add, replace, replace_frame_ids = _fill_plan(
            session, dataset_id, scene_token, params_id, replace_auto
        )
        # 置き換えは「消して作り直す」。1 フレーム 1 行の制約を保つため先に消す
        repo.delete_frames(replace_frame_ids)
        frames, boxes = repo.create_frames(
            dataset_id, scene_token, {**add, **replace}, source_params_id=params_id
        )
    result = {
        "add_frames": len(add),
        "replace_frames": len(replace),
        "frames": frames,
        "boxes": boxes,
    }
    logger.info("filled manual from run %s: %s", params_id, result)
    return result


def delete_scene(dataset_id: str, scene_token: str) -> int:
    """シーンの manual をすべて削除する. 削除したフレーム数を返す."""
    with session_scope() as session:
        return Detection2DManualRepository(session).delete_scene(dataset_id, scene_token)


# ── 編集 ──────────────────────────────────────────────────────────────────────

def _require_frame(repo: Detection2DManualRepository, sample_data_token: str) -> dict[str, Any]:
    frame = repo.get_frame_by_sample_data(sample_data_token)
    if frame is None:
        raise ValueError(f"manual フレームがありません: {sample_data_token}")
    return frame


def create_box(sample_data_token: str, box: dict[str, Any]) -> str:
    """manual フレームにボックスを追加し、作成した id を返す."""
    with session_scope() as session:
        repo = Detection2DManualRepository(session)
        frame = _require_frame(repo, sample_data_token)
        return repo.create_box(frame["dataset_id"], frame["id"], box)


def update_box(box_id: str, box: dict[str, Any]) -> bool:
    with session_scope() as session:
        return Detection2DManualRepository(session).update_box(box_id, box)


def delete_box(box_id: str) -> bool:
    with session_scope() as session:
        return Detection2DManualRepository(session).delete_box(box_id)


def set_frame_status(sample_data_token: str, status: str) -> None:
    """フレームの確認状態を変える（Mark / Unmark Reviewed）."""
    if status not in MANUAL_STATUSES:
        raise ValueError(f"不明な status: {status}")
    with session_scope() as session:
        repo = Detection2DManualRepository(session)
        frame = _require_frame(repo, sample_data_token)
        repo.set_frame_status(frame["id"], status)


def mark_frames_reviewed(sample_data_tokens: list[str]) -> int:
    """auto-annotated のフレームをまとめて reviewed にする（approved は触らない）. 更新数を返す."""
    with session_scope() as session:
        n = Detection2DManualRepository(session).promote_frames(
            sample_data_tokens,
            from_status=MANUAL_STATUS_AUTO_ANNOTATED,
            to_status=MANUAL_STATUS_REVIEWED,
        )
    logger.info("marked %d manual frames reviewed", n)
    return n


# ── Add BBox の初期サイズ ─────────────────────────────────────────────────────

def default_box(
    label: str, image_width: int, image_height: int
) -> dict[str, Any]:
    """画像中央に置く、ラベルの想定サイズのボックスを返す.

    高さ = 物体高さ × MANUAL_BOX_SIZE_RATIO、
    幅 = (長さ + 幅) / 2 × MANUAL_BOX_SIZE_RATIO。画像に収まるよう切り詰める。
    """
    settings = get_settings()
    length, width, height = settings.DEFAULT_BOX_SIZES.get(
        label, settings.MANUAL_BOX_FALLBACK_SIZE
    )
    ratio = settings.MANUAL_BOX_SIZE_RATIO
    box_w = min(max(4, round((length + width) / 2 * ratio)), image_width)
    box_h = min(max(4, round(height * ratio)), image_height)
    xmin = (image_width - box_w) // 2
    ymin = (image_height - box_h) // 2
    return {
        "xmin": xmin, "ymin": ymin,
        "xmax": xmin + box_w, "ymax": ymin + box_h,
        "label": label,
    }
