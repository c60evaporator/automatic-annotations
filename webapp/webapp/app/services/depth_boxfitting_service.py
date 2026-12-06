"""深度推定＋Box Fitting run の保存と読み出し（webapp 側の書き込み主体）.

Detection2D / Instance Tracking と同じ形に揃えてある:
  - ジョブ完了時に 1 トランザクションでまとめて保存
  - 追加（履歴保持）＋ 上限プルーニング
  - キャンセル・失敗も status 付きで残す

このステップ固有の事情が 2 つある:
  1. 深度マップと LiDAR 点群を DERIVED_ROOT にファイルとして持つため、
     run 削除時にディレクトリごと消す必要がある（DB の CASCADE では消えない）
  2. 成功したフィッティングを SampleAnnotation（global 座標）へ起こす
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import read_only_session, session_scope
from app.models.ann_intermediate import (
    RUN_STATUS_CANCELLED,
    RUN_STATUS_FAILED,
    RUN_STATUS_SUCCEEDED,
)
from app.models.annotation import SOURCE_AUTO, Category, Instance, SampleAnnotation
from app.models.scene import Sample
from app.models.sensor import SampleData
from app.repositories.depth_boxfitting import DepthBoxFittingRepository
from app.repositories.instance_tracking import InstanceTrackingRepository
from app.repositories.sensor import SensorRepository
from app.services.geometry.pointcloud import transform_ego_to_global
from app.services.geometry.transform import (
    normalize_quaternion,
    quaternion_multiply,
    yaw_to_quaternion,
)
from app.services.label_service import label_to_nusc_category
from app.services.sweep_service import select_lidar_sweeps

logger = get_logger(__name__)

_JOB_STATUS_MAP = {
    "succeeded": RUN_STATUS_SUCCEEDED,
    "failed": RUN_STATUS_FAILED,
    "cancelled": RUN_STATUS_CANCELLED,
}


def run_derived_dir(params_id: str) -> Path:
    """run の派生ファイル置き場.

    深度マップと LiDAR 点群を run ごとのディレクトリにまとめる。
    こうしておくと、削除が 1 回の rmtree で済む。
    """
    return get_settings().DERIVED_ROOT / "boxfitting" / params_id


# ── リクエストの組み立て ──────────────────────────────────────────────────────

def build_boxfitting_payload(
    dataset_id: str,
    scene_token: str,
    dataroot: str,
    *,
    params_id: str,
    tracking_run_id: str,
    use_lidar: bool,
    num_lidar_sweeps: int,
    mask_params: dict[str, Any],
    depth_params: dict[str, Any],
    lidar_params: dict[str, Any],
    box_fitting_params: dict[str, Any] | None = None,
    merge_params: dict[str, Any] | None = None,
    depth_model: str | None = None,
    stub_delay_sec: float | None = None,
) -> dict[str, Any]:
    """推論サーバーへ送るリクエストを組み立てる.

    深度推定は全 sample × 全カメラのキーフレームが対象。
    LiDAR は sample ごとに 1 件（LIDAR_TOP のキーフレーム）。
    """
    settings = get_settings()

    with read_only_session() as session:
        tracking_repo = InstanceTrackingRepository(session)
        tracking_run = tracking_repo.get_run(tracking_run_id)
        if tracking_run is None:
            raise ValueError(
                f"Instance Tracking run が見つかりません: {tracking_run_id}"
            )
        instances_by_frame = tracking_repo.list_instances_by_run(
            tracking_run_id, include_mask=True
        )
        sensor_repo = SensorRepository(session)
        frames = sensor_repo.list_frames_by_scene(scene_token, keyframe_only=True)
        # LiDAR は sweep も要る（キーフレームだけでは統合できない）
        all_frames = sensor_repo.list_frames_by_scene(scene_token, keyframe_only=False)

    camera_frames = [f for f in frames if f["modality"] == "camera"]
    lidar_frames = [f for f in frames if f["modality"] == "lidar"]

    # sample ごとの基準 ego_pose。カメラごとに sample_data の時刻が違うため、
    # 点群の「ego 座標」の基準もカメラ間でずれる。ここへ揃えて比較できるようにする。
    # 基準センサーが無い sample は変換しない（カメラ自身の ego 座標のまま）
    reference_ego_poses = {
        f["sample_token"]: f["ego_pose"]
        for f in frames
        if f["channel"] == settings.EGO_REFERENCE_CHANNEL and f["ego_pose"]
    }
    missing = {f["sample_token"] for f in camera_frames} - set(reference_ego_poses)
    if missing:
        logger.warning(
            "基準センサー %s のフレームが無い sample が %d 件あります"
            "（その sample はカメラ間の座標系が揃いません）",
            settings.EGO_REFERENCE_CHANNEL, len(missing),
        )
    # sample ごとに直近 num_lidar_sweeps 件（末尾がキーフレーム）
    sweeps_by_sample = select_lidar_sweeps(all_frames, num_lidar_sweeps)

    def frame_payload(frame: dict[str, Any]) -> dict[str, Any]:
        return {
            "sample_data_token": frame["token"],
            "sample_token": frame["sample_token"],
            "filename": frame["filename"],
            "channel": frame["channel"],
            "sample_idx": frame.get("sample_idx", 0),
            "timestamp": frame["timestamp"],
            "is_key_frame": frame.get("is_key_frame", True),
            "width": frame["width"],
            "height": frame["height"],
            "ego_pose": frame["ego_pose"],
            "calibrated_sensor": frame["calibrated_sensor"],
        }

    # トラッキングのインスタンス（マスクの供給元）。
    # 区間境界には prompt / propagated の 2 件があるので prompt を優先する
    from app.streamlit.components.instance_tracking_viewer import preferred_instances

    instances_payload = [
        {
            "instance_tracking_2d_id": inst["id"],
            "sample_data_token": token,
            "track_id": inst["track_id"],
            "label": inst["label"],
            "mask_rle": inst["mask_rle"],
        }
        for token, insts in instances_by_frame.items()
        for inst in preferred_instances(insts)
    ]

    return {
        "dataroot": dataroot,
        "camera_frames": [frame_payload(f) for f in camera_frames],
        "lidar_frames": [frame_payload(f) for f in lidar_frames],
        "lidar_sweeps": [
            frame_payload(f)
            for group in sweeps_by_sample.values() for f in group
        ],
        "instances": instances_payload,
        "use_lidar": use_lidar,
        "num_lidar_sweeps": num_lidar_sweeps,
        "depth_model": depth_model or settings.DEFAULT_DEPTH_ESTIMATION_MODEL,
        "mask_params": mask_params,
        "depth_params": depth_params,
        "lidar_params": lidar_params,
        "box_fitting_params": box_fitting_params or {},
        # ROR の nb_points にかけるラベルごとの倍率（設定のスナップショット）
        "nb_points_ratio": dict(settings.NB_POINTS_RATIO),
        # 自車の反射を落とすための車体範囲（ego 座標）
        "ego_box": {
            "x": list(settings.EGO_BOX_X_RANGE),
            "y": list(settings.EGO_BOX_Y_RANGE),
            "z": list(settings.EGO_BOX_Z_RANGE),
        },
        # sample ごとの基準 ego_pose。カメラ間で点群の座標系を揃えるのに使う
        "reference_ego_poses": reference_ego_poses,
        # カメラ跨ぎの結合。空なら結合しない
        "merge_params": merge_params or {},
        # LiDAR を基準に深度点群を補正する方式（use_lidar のときだけ効く）。
        # lidar_params に入れて run に記録し、後から見返せるようにしている
        "depth_correction_method": (lidar_params or {}).get("depth_correction"),
        "label_to_category_group": dict(settings.LABEL_TO_CATEGORY_GROUP),
        # 保存する点群の上限（間引き後）。推論サーバー側で間引いて返す
        "stored_points_max": settings.BOXFIT_STORED_POINTS_MAX,
        # 派生ファイルの出力先（推論サーバーも /derived を共有マウントしている）。
        # run を先に作って id を確定させてから投げるので、
        # 推論サーバーは run 専用のディレクトリへ直接書ける
        "params_id": params_id,
        "output_dir": f"boxfitting/{params_id}",
        "depth_downscale": settings.DEPTH_MAP_DOWNSCALE,
        "stub_delay_sec": stub_delay_sec,
    }


# ── 保存 ──────────────────────────────────────────────────────────────────────

def create_pending_run(
    dataset_id: str,
    scene_token: str,
    *,
    tracking_run_id: str,
    use_lidar: bool,
    num_lidar_sweeps: int,
    mask_params: dict[str, Any],
    depth_params: dict[str, Any],
    lidar_params: dict[str, Any],
    box_fitting_params: dict[str, Any] | None = None,
    merge_params: dict[str, Any] | None = None,
    model_name: str = "",
) -> str:
    """推論を投げる前に run を作成して id を返す（status='running'）.

    深度マップと LiDAR 点群は推論サーバーが DERIVED_ROOT へ直接書くため、
    書き込み先ディレクトリ名になる params_id を先に確定させる必要がある。
    完了後に finalize_run() で結果と最終状態を書き込む。
    """
    settings = get_settings()
    with session_scope() as session:
        return DepthBoxFittingRepository(session).create_run(
            dataset_id, scene_token,
            instance_tracking_2d_params_id=tracking_run_id,
            model_name=model_name or settings.DEFAULT_DEPTH_ESTIMATION_MODEL,
            use_lidar=use_lidar,
            num_lidar_sweeps=num_lidar_sweeps,
            mask_params=mask_params,
            depth_params=depth_params,
            lidar_params=lidar_params,
            box_fitting_params=box_fitting_params,
            merge_params=merge_params,
        )


def finalize_run(
    dataset_id: str,
    scene_token: str,
    params_id: str,
    *,
    job: dict[str, Any],
    depth_estimations: list[dict[str, Any]],
    lidar_pointclouds: list[dict[str, Any]],
    box_fittings: list[dict[str, Any]],
) -> int:
    """完了したジョブの結果を、作成済みの run へ書き込む.

    Returns:
        生成した SampleAnnotation の件数。
    """
    status = _JOB_STATUS_MAP.get(job.get("status", ""), RUN_STATUS_FAILED)

    with session_scope() as session:
        repo = DepthBoxFittingRepository(session)
        n_depth = repo.save_depth_estimations(params_id, dataset_id, depth_estimations)
        n_lidar = repo.save_lidar_pointclouds(params_id, dataset_id, lidar_pointclouds)
        n_box = repo.save_box_fittings(params_id, dataset_id, box_fittings)
        repo.finish_run(
            params_id,
            status=status,
            num_inferences=int(job.get("processed", 0)),
            num_boxes=sum(
                # ボックスの結合でまとめられた行は、結合前のボックスを持つが数えない
                1 for b in box_fittings
                if b.get("center_ego") is not None and b.get("is_primary", True)
            ),
            inference_time=(job.get("result") or {}).get("inference_time"),
            # 結合の診断情報。結合しなかった run では None のまま
            merge_diagnostics=(job.get("result") or {}).get("merge_diagnostics"),
            box_merge_diagnostics=(job.get("result") or {}).get("box_merge_diagnostics"),
            track_smoother_diagnostics=(job.get("result") or {}).get(
                "track_smoother_diagnostics"),
        )

    logger.info(
        "finalized boxfitting run %s: depth=%d lidar=%d box=%d status=%s",
        params_id, n_depth, n_lidar, n_box, status,
    )

    created = 0
    if status == RUN_STATUS_SUCCEEDED:
        created = materialize_annotations(dataset_id, params_id)
        logger.info("materialized %d annotations for run %s", created, params_id)

    pruned = prune_runs(dataset_id, scene_token)
    if pruned:
        logger.info("pruned %d old runs", len(pruned))
    return created


# ── SampleAnnotation の生成 ───────────────────────────────────────────────────

def materialize_annotations(dataset_id: str, params_id: str) -> int:
    """成功したフィッティングを SampleAnnotation（global 座標）へ起こす.

    Box Fitting の結果は ego 座標なので、フレームの ego_pose を使って
    global へ変換する。track_id はカメラを跨がないため、
    同じ物体が複数カメラに写ると別々の Instance になる（重複を許容する方針）。

    Returns:
        作成した SampleAnnotation の件数。
    """
    with session_scope() as session:
        repo = DepthBoxFittingRepository(session)
        fittings = repo.list_unlinked_fittings(params_id)
        if not fittings:
            return 0

        # 必要な参照をまとめて引く
        tokens = {f["sample_data_token"] for f in fittings}
        frame_rows = session.execute(
            _frame_lookup_stmt(list(tokens))
        ).mappings().all()
        frames = {r["token"]: dict(r) for r in frame_rows}

        categories = {
            name: token for token, name in session.execute(
                _category_lookup_stmt(dataset_id)
            )
        }

        # 物体 1 つにつき Instance を 1 つ作る。
        #
        # 鍵は **global_track_id**（カメラ跨ぎで結合した後のトラック）。
        # track_id はカメラ内でのみ一意なので、同じ物体が複数カメラに
        # 写ると別トラックになる。それを束ねた ID を使う。
        #
        # 結合を行っていない run（global_track_id が無い）では
        # (channel, track_id) に落とす。こちらも channel は必須で、
        # 抜くと別カメラの別物体が同じ Instance にまとまってしまう
        instance_tokens: dict[str, str] = {}
        # (box_fitting_id, annotation_token) を溜めておき、flush 後にまとめて更新する。
        # sessionmaker は autoflush=False なので、add した直後に Core の UPDATE を
        # 流すと参照先の行がまだ INSERT されておらず FK 違反になる
        links: list[tuple[str, str]] = []
        created = 0

        for fit in sorted(
            fittings, key=lambda f: frames.get(f["sample_data_token"], {}).get("timestamp", 0)
        ):
            frame = frames.get(fit["sample_data_token"])
            if frame is None:
                continue

            category_name = label_to_nusc_category(fit["label"])
            category_token = categories.get(category_name or "")
            if category_token is None:
                # データセットに無いカテゴリは 3D ボックスにできない
                logger.warning(
                    "category not found for label %r (-> %r); skipped",
                    fit["label"], category_name,
                )
                continue

            key = _instance_key(fit, frame)
            if key not in instance_tokens:
                token = str(uuid.uuid4())
                session.add(Instance(
                    token=token, dataset_id=dataset_id,
                    category_token=category_token, nbr_annotations=0,
                    source=SOURCE_AUTO,
                ))
                instance_tokens[key] = token

            center_global = transform_ego_to_global(
                np.asarray(fit["center_ego"], dtype=np.float64).reshape(1, 3),
                frame["ego_translation"], frame["ego_rotation"],
            )[0]
            # ego 座標の yaw を global の回転へ合成する
            rotation_global = normalize_quaternion(quaternion_multiply(
                normalize_quaternion(frame["ego_rotation"]),
                yaw_to_quaternion(fit["yaw_ego"] or 0.0),
            ))

            annotation_token = str(uuid.uuid4())
            session.add(SampleAnnotation(
                token=annotation_token, dataset_id=dataset_id,
                sample_token=frame["sample_token"],
                instance_token=instance_tokens[key],
                translation=center_global.tolist(),
                rotation=rotation_global.tolist(),
                size=fit["size_wlh"],
                num_lidar_pts=int(fit.get("num_points_lidar") or 0),
                num_radar_pts=0,
                source=SOURCE_AUTO,
                depth_estimation_params_id=params_id,
                score=fit.get("fitting_score"),
            ))
            links.append((fit["id"], annotation_token))
            created += 1

        # ここで Instance と SampleAnnotation が INSERT される
        session.flush()
        for box_fitting_id, annotation_token in links:
            repo.link_annotation(box_fitting_id, annotation_token)
        _update_instance_chains(session, list(instance_tokens.values()))

    return created


def _frame_lookup_stmt(tokens: list[str]):
    from sqlalchemy import select

    from app.models.sensor import CalibratedSensor, EgoPose, Sensor

    return (
        select(
            SampleData.token,
            SampleData.sample_token,
            SampleData.timestamp,
            Sensor.channel,
            EgoPose.translation.label("ego_translation"),
            EgoPose.rotation.label("ego_rotation"),
        )
        .join(CalibratedSensor,
              CalibratedSensor.token == SampleData.calibrated_sensor_token)
        .join(Sensor, Sensor.token == CalibratedSensor.sensor_token)
        .join(EgoPose, EgoPose.token == SampleData.ego_pose_token)
        .where(SampleData.token.in_(tokens))
    )


def _category_lookup_stmt(dataset_id: str):
    from sqlalchemy import select

    return select(Category.token, Category.name).where(
        Category.dataset_id == dataset_id
    )


def _instance_key(fit: dict[str, Any], frame: dict[str, Any]) -> str:
    """Instance をまとめる鍵を返す.

    カメラ跨ぎの結合を行った run では global_track_id を使い、
    行っていない run では (channel, track_id) に落とす。
    """
    global_track_id = fit.get("global_track_id")
    if global_track_id:
        return f"g:{global_track_id}"
    return f"c:{frame['channel']}:{fit['track_id']}"


def _update_instance_chains(session, instance_tokens: list[str]) -> None:
    """Instance の prev/next チェーンと件数を埋める.

    nuScenes 形式でエクスポートするとき、first/last/nbr が揃っていないと
    devkit 側の想定から外れる。
    """
    from sqlalchemy import select, update

    for instance_token in instance_tokens:
        rows = session.execute(
            select(SampleAnnotation.token)
            .join(Sample, Sample.token == SampleAnnotation.sample_token)
            .where(SampleAnnotation.instance_token == instance_token)
            .order_by(Sample.timestamp)
        ).scalars().all()
        if not rows:
            continue
        for index, token in enumerate(rows):
            session.execute(
                update(SampleAnnotation.__table__)
                .where(SampleAnnotation.__table__.c.token == token)
                .values(
                    prev=rows[index - 1] if index > 0 else None,
                    next=rows[index + 1] if index + 1 < len(rows) else None,
                )
            )
        session.execute(
            update(Instance.__table__)
            .where(Instance.__table__.c.token == instance_token)
            .values(
                nbr_annotations=len(rows),
                first_annotation_token=rows[0],
                last_annotation_token=rows[-1],
            )
        )


# ── 読み出し ──────────────────────────────────────────────────────────────────

def resolve_display_run(dataset_id: str, scene_token: str) -> tuple[str | None, str]:
    with read_only_session() as session:
        return DepthBoxFittingRepository(session).resolve_display_run(
            dataset_id, scene_token
        )


def get_run(params_id: str) -> dict[str, Any] | None:
    with read_only_session() as session:
        return DepthBoxFittingRepository(session).get_run(params_id)


def list_runs(dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
    with read_only_session() as session:
        return DepthBoxFittingRepository(session).list_runs(dataset_id, scene_token)


def list_input_tracking_runs(
    dataset_id: str, scene_token: str
) -> list[dict[str, Any]]:
    with read_only_session() as session:
        return DepthBoxFittingRepository(session).list_tracking_runs_for_input(
            dataset_id, scene_token
        )


def load_depth_estimations(params_id: str) -> dict[str, dict[str, Any]]:
    with read_only_session() as session:
        return DepthBoxFittingRepository(session).list_depth_estimations_by_run(
            params_id
        )


def load_lidar_pointclouds(params_id: str) -> dict[str, dict[str, Any]]:
    with read_only_session() as session:
        return DepthBoxFittingRepository(session).list_lidar_pointclouds_by_run(
            params_id
        )


def load_box_fittings(
    params_id: str,
    *,
    sample_data_tokens: list[str] | None = None,
    include_points: bool = False,
    include_mask: bool = False,
    include_hull: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    with read_only_session() as session:
        return DepthBoxFittingRepository(session).list_box_fittings_by_run(
            params_id,
            sample_data_tokens=sample_data_tokens,
            include_points=include_points,
            include_mask=include_mask,
            include_hull=include_hull,
        )


# ── 再フィルタ（パラメータ調整用）────────────────────────────────────────────

def refilter_sample(
    dataset_id: str,
    scene_token: str,
    params_id: str,
    sample_token: str,
    *,
    depth_params: dict[str, Any],
    lidar_params: dict[str, Any] | None = None,
    channels: list[str] | None = None,
    lshape_params: dict[str, Any] | None = None,
    distance_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """1 sample のインスタンス点群を、新しいパラメータで作り直す.

    保存済みの深度マップとクロージング後マスクから再生成するため、
    パイプライン全体を回し直す必要がない。

    Args:
        channels: 対象カメラ。None なら全カメラ。
            表示中のカメラだけに絞ると応答が速くなる

    Returns:
        {instance_tracking_2d_id ではなく BoxFitting3D.id: 結果} の dict。
        結果は num_points_raw / num_points_kept / points_raw_ego /
        points_filtered_ego を持つ。

    NOTE: 結果は DB に書かない。run の記録は「実行時のパラメータで得た点群」
    であるべきで、調整中の値で上書きすると来歴が壊れる。
    調整後の値で本番 run を回せば、その値が depth_params として記録される。
    """
    from app.services.inference_client import refilter_boxfitting

    settings = get_settings()

    with read_only_session() as session:
        repo = DepthBoxFittingRepository(session)
        depth_info = repo.list_depth_estimations_by_run(params_id)
        run = repo.get_run(params_id) or {}
        run_depth_params = run.get("depth_params") or {}
        run_lidar_params = run.get("lidar_params") or {}
        # LiDAR は sample 単位。再フィルタでも同じ .npz を使う
        lidar_info = repo.list_lidar_pointclouds_by_run(params_id)
        frames = SensorRepository(session).list_frames_by_sample(
            sample_token, keyframe_only=True
        )
        tokens = [
            f["token"] for f in frames
            if f["modality"] == "camera"
            and (channels is None or f["channel"] in channels)
        ]
        fittings = repo.list_box_fittings_by_run(
            params_id, sample_data_tokens=tokens, include_mask=True
        )

    frame_by_token = {f["token"]: f for f in frames}
    # 基準センサーの ego_pose。LiDAR 点をカメラへ投影するときの時刻合わせに使う。
    # frames はこの sample のキーフレームなので、基準センサーの行が 1 つある
    reference_ego_pose = next(
        (f["ego_pose"] for f in frames
         if f["channel"] == settings.EGO_REFERENCE_CHANNEL and f.get("ego_pose")),
        None,
    )
    # この sample の LiDAR キーフレーム（L 字フィルタで LiDAR の位置に使う）
    lidar_frame = next((f for f in frames if f["modality"] == "lidar"), None)
    payload_frames = []
    # {box_fitting_id: 推論時の点数}
    stored_counts: dict[str, dict[str, Any]] = {}
    for token, items in fittings.items():
        info = depth_info.get(token)
        frame = frame_by_token.get(token)
        if not info or not info.get("depth_path") or frame is None:
            continue
        instances = [
            {
                "id": fit["id"],
                "track_id": fit.get("track_id"),
                # **推論時に使われたラベル**を渡す。box_fittings.label は
                # カメラ間結合の多数決で書き換わることがあり、
                # そのまま使うと NB_POINTS_RATIO の倍率がずれて
                # 推論時と違う結果になる
                "label": fit.get("tracking_label") or fit.get("label"),
                "mask_rle_closed": fit["mask_rle_closed"],
                # 推論時の小物体判定。ROR / DBSCAN の倍率を同じ対象にかける
                "is_small_mask": bool(fit.get("is_small_mask")),
            }
            for fit in items if fit.get("mask_rle_closed")
        ]
        # 推論時の点数。再フィルタ結果と突き合わせて差分の原因を切り分ける
        for fit in items:
            lshape = fit.get("lshape_filter") or {}
            distance = fit.get("distance_filter") or {}
            stored_counts[fit["id"]] = {
                # **表示用の属性は推論時（DB）の値で上書きする。**
                # 再フィルタはカメラ間結合をやり直さないので、結果には
                # global_track_id が無く、label も結合前（Instance Tracking）の
                # ものになっている。Instance Color の Global Track / Label が
                # 保存済みの点群の表示と一致するよう、結合後の値を付ける
                # （計算には結合前のラベルを使っており、ここは表示だけ）
                "global_track_id": fit.get("global_track_id"),
                "hull_merged_track_id": fit.get("hull_merged_track_id"),
                "box_merged_track_id": fit.get("box_merged_track_id"),
                "label": fit.get("label"),
                "tracking_label": fit.get("tracking_label"),
                "stored_raw": fit.get("num_points_depth"),
                "stored_kept": fit.get("num_points_depth_kept"),
                "stored_lidar_raw": fit.get("num_points_lidar"),
                "stored_lidar_kept": fit.get("num_points_lidar_kept"),
                # L 字フィルタで落とした点数（推論時）
                "stored_lshape_depth": (lshape.get("depth") or {}).get("num_removed", 0),
                "stored_lshape_lidar": (lshape.get("lidar") or {}).get("num_removed", 0),
                # 距離フィルタで落とした点数（推論時）
                "stored_distance_depth": (distance.get("depth") or {}).get("num_removed", 0),
                "stored_distance_lidar": (distance.get("lidar") or {}).get("num_removed", 0),
            }
        if not instances:
            continue
        lidar = lidar_info.get(frame["sample_token"]) or {}
        payload_frames.append({
            "depth_path": info["depth_path"],
            "calibrated_sensor": frame["calibrated_sensor"],
            "width": frame["width"],
            "height": frame["height"],
            "instances": instances,
            # LiDAR 側を作り直すのに要る。投影の時刻合わせに姿勢も渡す
            "lidar_path": lidar.get("pointcloud_path"),
            "ego_pose": frame.get("ego_pose"),
            "reference_ego_pose": reference_ego_pose,
            # L 字フィルタで LiDAR 点の「手前」を決めるのに使う
            "lidar_calibrated_sensor": (lidar_frame or {}).get("calibrated_sensor"),
            "lidar_ego_pose": (lidar_frame or {}).get("ego_pose"),
        })

    if not payload_frames:
        return {}

    # max_depth は Filter Params のスライダーに無いので、run の設定から補う。
    # 補わないと推論時と違う範囲の点群になり、密度が変わって
    # 外れ値除去の結果がずれる
    depth_params = dict(depth_params)
    if "max_depth" not in depth_params and run_depth_params.get("max_depth"):
        depth_params["max_depth"] = run_depth_params["max_depth"]
    # 小物体の倍率も Filter Params に無いので run から補う。
    # 補わないと、推論時に残った小物体の点が Apply で消える
    if "small_mask_nb_points_ratio" not in depth_params:
        depth_params["small_mask_nb_points_ratio"] = float(
            run_depth_params.get("small_mask_nb_points_ratio", 1.0)
        )
    # L 字フィルタの設定も Filter Params に無いので run から補う
    # （深度・LiDAR それぞれの lshape_* と、共通の box_fitting_params["lshape"]）
    lidar_params = dict(lidar_params or {})
    for target, source in ((depth_params, run_depth_params),
                           (lidar_params, run_lidar_params)):
        for key, value in source.items():
            if key.startswith("lshape_") and key not in target:
                target[key] = value
    # 深度補正の対応の取り方も Filter Params に無いので run から補う
    for key in ("min_correspondences", "correspondence_radius"):
        if key not in lidar_params and key in run_lidar_params:
            lidar_params[key] = run_lidar_params[key]
    # L 字フィルタの共通設定。Filter Params で指定されていればそれを、
    # 無ければ run の設定を使う
    run_boxfit = run.get("box_fitting_params") or {}
    if lshape_params is None:
        lshape_params = run_boxfit.get("lshape") or {}
    # 距離フィルタも同様。Filter Params に無いキー（対象ラベル・想定サイズ）は
    # run から補う。距離フィルタ導入前の run は対象ラベルが無いので適用しない
    distance_params = {
        **(run_boxfit.get("distance_filter") or {}),
        **(distance_params or {}),
    }
    # 想定サイズは run の値。導入前の run（box_sizes が無い）は config の値
    distance_params.setdefault(
        "box_sizes",
        run_boxfit.get("box_sizes") or {
            k: [float(x) for x in v] for k, v in settings.DEFAULT_BOX_SIZES.items()
        },
    )

    response = refilter_boxfitting({
        "frames": payload_frames,
        "depth_params": depth_params,
        # LiDAR 側は深度とは別のパラメータで作り直す
        "lidar_params": lidar_params or {},
        "min_lidar_points": int((lidar_params or {}).get("min_points", 0)),
        # 補正方式と「深度を使わない閾値」は Filter Params に無いので
        # run の設定から補う。補わないと推論時と違う点群になる
        "depth_correction_method": run_lidar_params.get("depth_correction"),
        "max_lidar_points_for_depth": int(
            (lidar_params or {}).get(
                "max_points_for_depth",
                run_lidar_params.get("max_points_for_depth", 0),
            )
        ),
        "nb_points_ratio": dict(settings.NB_POINTS_RATIO),
        "stored_points_max": settings.BOXFIT_STORED_POINTS_MAX,
        "lshape_params": lshape_params,
        "distance_params": distance_params,
    })
    logger.info(
        "refiltered %d instances in %.2fs",
        len(response.get("instances", [])), response.get("elapsed_sec", 0.0),
    )
    return {
        item["id"]: {**item, **stored_counts.get(item["id"], {})}
        for item in response.get("instances", [])
    }


# ── 削除 ──────────────────────────────────────────────────────────────────────

def delete_run(params_id: str) -> None:
    """run を削除する（DB 行と派生ファイルの両方）.

    ファイルを消し忘れると DERIVED_ROOT が肥大し続ける。
    1 run で深度マップ約 140MB + LiDAR 約 140MB あるため影響が大きい。
    """
    # manual から参照されていれば DB 側で例外になるので、ファイルは DB の削除後に消す
    with session_scope() as session:
        DepthBoxFittingRepository(session).delete_run(params_id)
    _remove_derived_files(params_id)


def prune_runs(dataset_id: str, scene_token: str, keep: int | None = None) -> list[str]:
    """古い run を削除する（派生ファイルも消す）."""
    settings = get_settings()
    keep = settings.DEPTH_MAX_RUNS_PER_SCENE if keep is None else keep
    with session_scope() as session:
        targets = DepthBoxFittingRepository(session).prune_runs(
            dataset_id, scene_token, keep=keep
        )
    for params_id in targets:
        _remove_derived_files(params_id)
    return targets


def _remove_derived_files(params_id: str) -> None:
    directory = run_derived_dir(params_id)
    if not directory.exists():
        return
    try:
        shutil.rmtree(directory)
        logger.info("removed derived files: %s", directory)
    except OSError as exc:  # noqa: BLE001
        # ファイルが消せなくても DB 側の整合は保ちたいので、警告に留める
        logger.warning("failed to remove derived files %s: %s", directory, exc)
