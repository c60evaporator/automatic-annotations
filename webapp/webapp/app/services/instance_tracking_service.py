"""Instance Tracking run の保存と読み出し（webapp 側の書き込み主体）.

Detection2D と同じ形に揃えてある:
  - ジョブ完了時に 1 トランザクションでまとめて保存
  - 追加（履歴保持）＋ 上限プルーニング
  - キャンセル・失敗も status 付きで残す
"""
from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import read_only_session, session_scope
from app.models.ann_intermediate import (
    BOX_PROMPT_SOURCE_MANUAL,
    BOX_PROMPT_SOURCE_RUN,
    BOX_PROMPT_SOURCE_RUN_PRIORITIZED,
    BOX_PROMPT_SOURCES,
    MANUAL_STATUSES_CONFIRMED,
    RUN_STATUS_CANCELLED,
    RUN_STATUS_FAILED,
    RUN_STATUS_SUCCEEDED,
)
from app.repositories.detection2d import Detection2DRepository
from app.repositories.detection2d_manual import Detection2DManualRepository
from app.repositories.scene import SceneRepository
from app.repositories.instance_tracking import InstanceTrackingRepository
from app.repositories.sensor import SensorRepository
from app.services.sample_service import select_interval_camera_frames
from app.services.sweep_service import select_tracking_frames

logger = get_logger(__name__)

_JOB_STATUS_MAP = {
    "succeeded": RUN_STATUS_SUCCEEDED,
    "failed": RUN_STATUS_FAILED,
    "cancelled": RUN_STATUS_CANCELLED,
}


# ── プロンプトの合成 ──────────────────────────────────────────────────────────

def _target_frame_tokens(session, scene_token: str, sample_interval: int) -> list[str]:
    samples = SceneRepository(session).list_samples(scene_token)
    frames = SensorRepository(session).list_frames_by_scene(scene_token, keyframe_only=True)
    return [f["token"] for f in select_interval_camera_frames(samples, frames, sample_interval)]


def _compose_prompt_boxes(
    session,
    dataset_id: str,
    scene_token: str,
    *,
    box_prompt_source: str,
    detection_run_id: str | None,
    sample_interval: int | None,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """プロンプトに使うボックスを出所に応じて合成する.

    - run             : run のボックスのみ（間隔は run のもの）
    - run_prioritized : run の対象フレームのうち、確定済み（reviewed / approved）の
                        manual フレームは manual のボックス、それ以外は run のボックス
    - manual          : 指定間隔の対象フレームすべてで manual のボックス
                        （manual フレームが欠けていればエラー）

    Returns:
        ({sample_data_token: [box, ...]}, sample_interval)。box["id"] は
        detection_2ds か detection_2d_manual_boxes の id。
    """
    if box_prompt_source not in BOX_PROMPT_SOURCES:
        raise ValueError(f"不明な box_prompt_source: {box_prompt_source}")
    manual_repo = Detection2DManualRepository(session)

    if box_prompt_source == BOX_PROMPT_SOURCE_MANUAL:
        if not sample_interval or sample_interval < 1:
            raise ValueError("manual をプロンプトにするには sample_interval が必要です")
        tokens = _target_frame_tokens(session, scene_token, sample_interval)
        manual = manual_repo.list_boxes(dataset_id, scene_token, sample_data_tokens=tokens)
        missing = [t for t in tokens if t not in manual]
        if missing:
            raise ValueError(
                f"manual フレームが無い対象フレームがあります: {len(missing)} 件"
            )
        return manual, int(sample_interval)

    det_repo = Detection2DRepository(session)
    det_run = det_repo.get_run(detection_run_id) if detection_run_id else None
    if det_run is None:
        raise ValueError(f"Detection2D run が見つかりません: {detection_run_id}")
    interval = int(det_run["sample_interval"])
    boxes_by_frame = det_repo.list_boxes_by_run(detection_run_id)

    if box_prompt_source == BOX_PROMPT_SOURCE_RUN_PRIORITIZED:
        # run の対象フレームに限る。対象外のフレームにプロンプトを足しても
        # 推論サーバーはその間隔でしか区間を作らないため
        tokens = _target_frame_tokens(session, scene_token, interval)
        manual = manual_repo.list_boxes(
            dataset_id, scene_token,
            statuses=MANUAL_STATUSES_CONFIRMED, sample_data_tokens=tokens,
        )
        boxes_by_frame = {**boxes_by_frame, **manual}
    return boxes_by_frame, interval


def check_manual_coverage(
    dataset_id: str, scene_token: str, sample_interval: int
) -> tuple[int, int]:
    """manual のみでトラッキングする場合の対象フレーム数と、manual が欠けている数."""
    with read_only_session() as session:
        tokens = _target_frame_tokens(session, scene_token, sample_interval)
        frames = {
            f["sample_data_token"]
            for f in Detection2DManualRepository(session).list_frames(dataset_id, scene_token)
        }
    return len(tokens), sum(1 for t in tokens if t not in frames)


def load_prompt_boxes(
    dataset_id: str,
    scene_token: str,
    *,
    box_prompt_source: str,
    detection_run_id: str | None,
    sample_interval: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """プロンプトに使った（使う）ボックスを返す（表示用）.

    出所のデータが欠けていても表示は続けたいので、合成できなければ空を返す。
    """
    with read_only_session() as session:
        try:
            boxes, _ = _compose_prompt_boxes(
                session, dataset_id, scene_token,
                box_prompt_source=box_prompt_source,
                detection_run_id=detection_run_id,
                sample_interval=sample_interval,
            )
        except ValueError as exc:
            logger.info("prompt boxes unavailable: %s", exc)
            return {}
    return boxes


# ── リクエストの組み立て ──────────────────────────────────────────────────────

def build_tracking_payload(
    dataset_id: str,
    scene_token: str,
    dataroot: str,
    *,
    detection_run_id: str | None,
    box_prompt_source: str = BOX_PROMPT_SOURCE_RUN,
    sample_interval: int | None = None,
    num_sweeps: int,
    iou_threshold: float,
    iou_method: str,
    iou_label_match: str,
    track_id_inheritance: str,
    miss_detection_merge: bool = False,
    miss_detection_merge_iou_threshold: float = 0.5,
    mask_score_threshold: float = 0.5,
    stub_delay_sec: float | None = None,
) -> dict[str, Any]:
    """推論サーバーへ送るリクエストを組み立てる.

    プロンプトは box_prompt_source に応じて run / manual のボックスを合成したもの
    （_compose_prompt_boxes）。sample_interval は run のもの、
    manual のみの場合は引数で指定した値になる。

    manual のボックスの id も detection_2d_id 欄に入れて送る。
    推論サーバーはこの値をそのまま返すだけなので、保存時に振り分ける。
    """
    settings = get_settings()

    with read_only_session() as session:
        boxes_by_frame, prompt_interval = _compose_prompt_boxes(
            session, dataset_id, scene_token,
            box_prompt_source=box_prompt_source,
            detection_run_id=detection_run_id,
            sample_interval=sample_interval,
        )

        # sweep を含む全フレームを取り、そこから使うものを選ぶ
        all_frames = SensorRepository(session).list_frames_by_scene(
            scene_token, keyframe_only=False
        )

    frames = select_tracking_frames(all_frames, num_sweeps)

    prompts = [
        {
            "sample_data_token": sample_data_token,
            "xmin": box["xmin"], "ymin": box["ymin"],
            "xmax": box["xmax"], "ymax": box["ymax"],
            "label": box["label"],
            "score": box.get("score"),
            "detection_2d_id": box.get("id"),
        }
        for sample_data_token, boxes in boxes_by_frame.items()
        for box in boxes
    ]

    return {
        "dataroot": dataroot,
        "frames": [
            {
                "sample_data_token": f["token"],
                "sample_token": f["sample_token"],
                "filename": f["filename"],
                "channel": f["channel"],
                "sample_idx": f.get("sample_idx", 0),
                "is_key_frame": f["is_key_frame"],
                "timestamp": f["timestamp"],
                "width": f["width"],
                "height": f["height"],
            }
            for f in frames
        ],
        "prompts": prompts,
        "sample_interval": prompt_interval,
        "num_sweeps": num_sweeps,
        "iou_threshold": iou_threshold,
        "iou_method": iou_method,
        "iou_label_match": iou_label_match,
        "track_id_inheritance": track_id_inheritance,
        "miss_detection_merge": miss_detection_merge,
        "miss_detection_merge_iou_threshold": miss_detection_merge_iou_threshold,
        # ラベル体系は webapp 側の設定なので、解決済みのものを渡す
        "label_to_category_group": dict(settings.LABEL_TO_CATEGORY_GROUP),
        "mask_score_threshold": mask_score_threshold,
        "stub_delay_sec": stub_delay_sec,
    }


# ── 保存 ──────────────────────────────────────────────────────────────────────

def _split_manual_prompt_ids(
    session, instances_by_frame: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    """detection_2d_id 欄に入って返ってきた manual ボックスの id を manual_box_id へ移す.

    id は UUID なので、manual テーブルに存在するかで出所を判定できる。
    """
    ids = {
        inst.get("detection_2d_id")
        for insts in instances_by_frame.values() for inst in insts
    }
    manual_ids = Detection2DManualRepository(session).existing_box_ids(ids - {None})
    if not manual_ids:
        return instances_by_frame
    out: dict[str, list[dict[str, Any]]] = {}
    for token, insts in instances_by_frame.items():
        out[token] = []
        for inst in insts:
            if inst.get("detection_2d_id") in manual_ids:
                inst = {**inst, "manual_box_id": inst["detection_2d_id"], "detection_2d_id": None}
            out[token].append(inst)
    return out


def save_tracking_run(
    dataset_id: str,
    scene_token: str,
    *,
    job: dict[str, Any],
    instances_by_frame: dict[str, list[dict[str, Any]]],
    detection_run_id: str | None,
    sample_interval: int,
    box_prompt_source: str = BOX_PROMPT_SOURCE_RUN,
    num_sweeps: int,
    iou_threshold: float,
    iou_method: str,
    iou_label_match: str,
    track_id_inheritance: str,
    miss_detection_merge: bool = False,
    miss_detection_merge_iou_threshold: float = 0.5,
    mask_score_threshold: float = 0.5,
    model_name: str = "",
) -> str:
    """完了したジョブの結果を 1 run として保存する."""
    settings = get_settings()
    status = _JOB_STATUS_MAP.get(job.get("status", ""), RUN_STATUS_FAILED)

    num_tracks = len({
        inst["track_id"]
        for insts in instances_by_frame.values()
        for inst in insts
    })

    with session_scope() as session:
        repo = InstanceTrackingRepository(session)
        if box_prompt_source != BOX_PROMPT_SOURCE_RUN:
            instances_by_frame = _split_manual_prompt_ids(session, instances_by_frame)
        params_id = repo.create_run(
            dataset_id, scene_token,
            detection_2d_params_id=(
                None if box_prompt_source == BOX_PROMPT_SOURCE_MANUAL else detection_run_id
            ),
            box_prompt_source=box_prompt_source,
            model_name=model_name or settings.TRACKING_MODEL_NAME,
            sample_interval=sample_interval,
            num_sweeps=num_sweeps,
            mask_score_threshold=mask_score_threshold,
            new_track_iou_threshold=iou_threshold,
            iou_method=iou_method,
            iou_label_match=iou_label_match,
            track_id_inheritance=track_id_inheritance,
            miss_detection_merge=miss_detection_merge,
            miss_detection_merge_iou_threshold=miss_detection_merge_iou_threshold,
            status=status,
        )
        saved = repo.save_instances(params_id, dataset_id, instances_by_frame)
        repo.finish_run(
            params_id,
            status=status,
            num_inferences=int(job.get("processed", 0)),
            num_tracks=(job.get("result") or {}).get("num_tracks", num_tracks),
            inference_time=(job.get("result") or {}).get("inference_time"),
        )
        pruned = repo.prune_runs(
            dataset_id, scene_token, keep=settings.TRACKING_MAX_RUNS_PER_SCENE
        )

    logger.info(
        "saved tracking run %s: %d instances, status=%s, pruned=%d",
        params_id, saved, status, len(pruned),
    )
    return params_id


# ── 読み出し ──────────────────────────────────────────────────────────────────

def resolve_display_run(dataset_id: str, scene_token: str) -> tuple[str | None, str]:
    with read_only_session() as session:
        return InstanceTrackingRepository(session).resolve_display_run(
            dataset_id, scene_token
        )


def load_run_instances(
    params_id: str, *, include_mask: bool = True
) -> dict[str, list[dict[str, Any]]]:
    with read_only_session() as session:
        return InstanceTrackingRepository(session).list_instances_by_run(
            params_id, include_mask=include_mask
        )


def list_runs(dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
    with read_only_session() as session:
        return InstanceTrackingRepository(session).list_runs(dataset_id, scene_token)


def get_run(params_id: str) -> dict[str, Any] | None:
    with read_only_session() as session:
        return InstanceTrackingRepository(session).get_run(params_id)


def list_track_ids(params_id: str) -> list[dict[str, Any]]:
    with read_only_session() as session:
        return InstanceTrackingRepository(session).list_track_ids(params_id)


def list_prompt_runs(dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
    """Box Prompt に選べる Detection2D run の一覧."""
    with read_only_session() as session:
        return InstanceTrackingRepository(session).list_detection_runs_for_prompt(
            dataset_id, scene_token
        )


def delete_run(params_id: str) -> None:
    with session_scope() as session:
        InstanceTrackingRepository(session).delete_run(params_id)
