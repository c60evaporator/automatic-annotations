"""Depth Estimation & Box Fitting のエンドポイント.

Detection2D / Instance Tracking と同じジョブ方式に揃えてある。

## 処理の流れ

  1. 深度推定    カメラを外側、sample を内側にループ
                 （姿勢付きモデルは同一カメラの連続フレームをウィンドウで推定）
  2. LiDAR 統合  sample ごと。use_lidar に関係なく常に実行する
                 （UI が比較用に生 LiDAR と地面を表示できるようにする）
  3. Box Fitting インスタンスごと（パス 2 で結合・当てはめ・向きの再推定・寸法補正）

## 進捗

段階で粒度が違うので、total は 3 段階の合計にする。
どの段階かは message で示す。
"""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core import models as model_registry
from app.core.config import get_settings
from app.core.jobs import Job, JobManager, get_job_manager
from app.core.logging import get_logger
from app.schemas.depth_boxfitting import (
    BoxFittingRequest,
    JobResponse,
    RefilterRequest,
    RefilterResponse,
    TrackSmootherRequest,
    TrackSmootherResponse,
)
from app.services.sliding_window import create_sliding_windows

logger = get_logger(__name__)

router = APIRouter(prefix="/depth-boxfitting", tags=["Depth Estimation & Box Fitting"])

KIND = "depth_boxfitting"


def _run_boxfitting(req: BoxFittingRequest, job: Job) -> dict:
    """ジョブ本体（ワーカースレッドで実行される）."""
    settings = get_settings()
    output_dir = settings.DERIVED_ROOT / req.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    # 画像の実体はデータセットのマウント下にある
    dataroot = settings.DATA_ROOT / req.dataroot

    total = len(req.camera_frames) + len(req.lidar_frames) + len(req.instances)
    job.set_progress(0, total, "モデルを準備中...")

    # カメラ跨ぎの結合を行うか。**当てはめは結合の有無に関わらずパス 2 で行う。**
    # 結合しない場合も (カメラ, track_id) をグローバルトラックにして、
    # トラック単位の寸法補正を同じ流れで行うため
    merge_enabled = bool(req.merge_params)
    entries_by_sample: dict[str, list[dict[str, Any]]] = {}

    done = 0
    started_all = time.perf_counter()
    depth_results: list[dict[str, Any]] = []
    lidar_results: list[dict[str, Any]] = []
    # {sample_token: LiDAR .npz のパス}。インスタンスごとの抽出で使う
    lidar_paths: dict[str, Any] = {}
    box_results: list[dict[str, Any]] = []

    mask_params = req.mask_params or {}
    depth_params = req.depth_params or {}
    # 深度の上限。これ以遠は点群にしない（遠方は誤差が大きく、
    # 入れるとクラスタリングが引きずられる）
    max_depth = depth_params.get("max_depth", settings.DEPTH_MAX_DISTANCE)

    with model_registry.use_gpu("depth_anything") as pipeline:
        # --- 1. 深度推定（カメラ外側）-----------------------------------
        pipeline.set_depth_model(req.depth_model or settings.DEFAULT_DEPTH_MODEL)

        by_channel: dict[str, list[Any]] = defaultdict(list)
        for frame in req.camera_frames:
            by_channel[frame.channel].append(frame)

        def add_depth_results(results: list[dict[str, Any]], channel: str) -> None:
            nonlocal done
            for result in results:
                depth_results.append(result)
                job.append_partial({"kind": "depth", "data": result})
                done += 1
                job.set_progress(done, message=f"深度推定 {channel}")

        def depth_error_result(frame: Any, exc: Exception) -> dict[str, Any]:
            # 失敗したフレームだけ error を持たせ、全体は止めない
            logger.warning("depth estimation failed for %s: %s", frame.filename, exc)
            return {
                "sample_data_token": frame.sample_data_token,
                "depth_path": "", "depth_width": 0, "depth_height": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }

        for channel, frames in by_channel.items():
            frames = sorted(frames, key=lambda f: f.timestamp)

            # 姿勢付きモデル: 同一カメラの連続フレームをウィンドウでまとめて推定
            if pipeline.pose_conditioned:
                window_ranges, used_ranges = create_sliding_windows(
                    len(frames),
                    int(depth_params["window_size"]),
                    int(depth_params["stride"]),
                )
                for (start, end), used_range in zip(window_ranges, used_ranges, strict=True):
                    if job.cancel_requested():
                        break
                    window_frames = frames[start:end]
                    try:
                        results = pipeline.estimate_depth_window(
                            [frame.model_dump() for frame in window_frames],
                            output_dir, used_range,
                            dataroot=dataroot, downscale=req.depth_downscale,
                        )
                    except Exception as exc:  # noqa: BLE001
                        results = [
                            depth_error_result(frame, exc)
                            for frame in window_frames[used_range[0]:used_range[1]]
                        ]
                    add_depth_results(results, channel)
                continue

            # 単眼モデル: フレームごとに推定
            for frame in frames:
                if job.cancel_requested():
                    break
                try:
                    result = pipeline.estimate_depth(
                        frame.model_dump(), output_dir,
                        dataroot=dataroot,
                        downscale=req.depth_downscale,
                        stub_delay_sec=req.stub_delay_sec,
                    )
                except Exception as exc:  # noqa: BLE001
                    result = depth_error_result(frame, exc)
                add_depth_results([result], channel)

        # --- 2. LiDAR の統合と地面除去 ----------------------------------
        # sweep は sample ごとにまとめ、時刻順（末尾がキーフレーム）にする
        sweeps_by_sample: dict[str, list[Any]] = defaultdict(list)
        for sweep in req.lidar_sweeps:
            sweeps_by_sample[sweep.sample_token].append(sweep)
        for group in sweeps_by_sample.values():
            group.sort(key=lambda f: f.timestamp)

        for frame in sorted(req.lidar_frames, key=lambda f: f.timestamp):
            if job.cancel_requested():
                break
            try:
                group = sweeps_by_sample.get(frame.sample_token) or [frame]
                result = pipeline.load_lidar(
                    frame.model_dump(), output_dir,
                    dataroot=dataroot,
                    sweeps=[f.model_dump() for f in group],
                    num_sweeps=req.num_lidar_sweeps,
                    # 自車の反射を落とす（インスタンス抽出より前に行う）
                    ego_box=req.ego_box,
                    stub_delay_sec=req.stub_delay_sec,
                )
            except NotImplementedError as exc:
                # LiDAR 未実装のまま use_lidar=False で回す場合は正常系。
                # 結果を残さず、UI 側は「ファイル無し」として扱う
                logger.info("lidar skipped for %s: %s", frame.sample_token, exc)
                done += 1
                job.set_progress(done, message="LiDAR スキップ")
                continue
            except Exception as exc:  # noqa: BLE001
                logger.warning("lidar loading failed for %s: %s",
                               frame.sample_token, exc)
                result = {
                    "sample_token": frame.sample_token,
                    "sample_data_token": frame.sample_data_token,
                    "pointcloud_path": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            lidar_results.append(result)
            # インスタンスごとの LiDAR 点群を作るのに使う。
            # pointcloud_path は DERIVED_ROOT からの相対パスで返る
            if result.get("pointcloud_path"):
                lidar_paths[frame.sample_token] = (
                    settings.DERIVED_ROOT / result["pointcloud_path"]
                )
            job.append_partial({"kind": "lidar", "data": result})
            done += 1
            job.set_progress(done, message="LiDAR 統合")

        # --- 3. マスク処理とインスタンス点群・Box Fitting ----------------
        # フレーム単位でまとめて渡す。深度マップと空マスクを
        # 1 フレームにつき 1 回だけ読めば済むようにするため
        instances_by_frame: dict[str, list[Any]] = defaultdict(list)
        for instance in req.instances:
            instances_by_frame[instance.sample_data_token].append(instance)

        depth_by_token = {d["sample_data_token"]: d for d in depth_results}
        frame_by_token = {f.sample_data_token: f for f in req.camera_frames}
        # sample ごとの LiDAR の位置（基準 ego 座標の XY）。
        # L 字フィルタで LiDAR 点の「手前」を決めるのに使う。
        # sweep を統合した点群でも、キーフレーム時の位置で代表させる
        # （BEV の方位がわずかにずれるだけで、判定への影響は小さい）
        from app.services.lshape_filter import sensor_origin_xy

        lidar_origins = {
            f.sample_token: sensor_origin_xy(
                f.calibrated_sensor, f.ego_pose,
                (req.reference_ego_poses or {}).get(f.sample_token),
            )
            for f in req.lidar_frames
            if (f.calibrated_sensor or {}).get("translation")
        }

        for token, frame_instances in instances_by_frame.items():
            if job.cancel_requested():
                break
            depth_result = depth_by_token.get(token)
            frame = frame_by_token.get(token)
            payloads = [i.model_dump() for i in frame_instances]

            if depth_result is None or depth_result.get("error") or frame is None:
                # 深度が無いフレームのインスタンスは、理由を残して飛ばす
                results = [{
                    "instance_tracking_2d_id": i["instance_tracking_2d_id"],
                    "sample_data_token": i["sample_data_token"],
                    "track_id": str(i["track_id"]), "label": i["label"],
                    "status": "no_points",
                } for i in payloads]
            else:
                try:
                    results = pipeline.process_frame_instances(
                        payloads, depth_result, output_dir,
                        frame=frame.model_dump(),
                        mask_params=mask_params,
                        depth_params=req.depth_params or {},
                        use_lidar=req.use_lidar,
                        stored_points_max=req.stored_points_max,
                        max_depth=max_depth,
                        nb_points_ratio=req.nb_points_ratio,
                        box_fitting_params=req.box_fitting_params,
                        reference_ego_poses=req.reference_ego_poses,
                        lidar_params=req.lidar_params,
                        # そのサンプルの LiDAR。load_lidar が保存したもの
                        lidar_path=lidar_paths.get(frame.sample_token),
                        # 下限は lidar_params.min_points で渡ってくる
                        min_lidar_points=int(
                            (req.lidar_params or {}).get("min_points", 0)
                        ),
                        # LiDAR が十分なら深度点群を使わない
                        max_lidar_points_for_depth=int(
                            (req.lidar_params or {}).get("max_points_for_depth", 0)
                        ),
                        # LiDAR を基準に深度点群を補正し、混ぜて当てはめる
                        depth_correction_method=(
                            req.depth_correction_method if req.use_lidar else None
                        ),
                        # 当てはめはパス 2（グローバルトラックを決めてから）
                        fit_boxes=False,
                        lidar_origin_xy=lidar_origins.get(frame.sample_token),
                        stub_delay_sec=req.stub_delay_sec,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("instance processing failed for %s: %s", token, exc)
                    results = [{
                        "instance_tracking_2d_id": i["instance_tracking_2d_id"],
                        "sample_data_token": i["sample_data_token"],
                        "track_id": str(i["track_id"]), "label": i["label"],
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    } for i in payloads]

            for result in results:
                box_results.append(result)
                # グローバルトラックの判定にカメラ名が必要。パイプラインの
                # 戻り値には含まれないので、ここで付ける（API へは出さない）
                result["_channel"] = frame.channel
                # 当てはめ後に確定してから UI へ流す
                entries_by_sample.setdefault(
                    frame.sample_token, []
                ).append(result)
            done += len(payloads)
            job.set_progress(done, message="インスタンス点群")

    # --- パス 2: グローバルトラックを決めて（結合して）から当てはめる ------
    merge_stats: dict[str, Any] = {}
    orientation_stats: dict[str, int] = {}
    if not job.cancel_requested():
        from app.services.inter_cam_merge import merge_and_fit

        job.set_progress(
            done, message="カメラ間の結合" if merge_enabled else "ボックスの当てはめ"
        )
        try:
            from app.services.box_orientation_inference import orient_fitted_groups
            from app.services.lidar_ops import load_ground_points

            mask_by_instance = {i.instance_tracking_2d_id: i.mask_rle for i in req.instances}
            camera_frames = {f.sample_data_token: f.model_dump() for f in req.camera_frames}

            def orient_boxes(groups: list[dict[str, Any]]) -> None:
                # 深度モデルは解放済み（use_gpu の外）。向き推定モデルを載せ替えて推定する
                orientation_stats.update(orient_fitted_groups(
                    groups,
                    box_fitting_params=req.box_fitting_params,
                    frame_by_token=camera_frames,
                    mask_by_instance=mask_by_instance,
                    reference_ego_poses=req.reference_ego_poses,
                    dataroot=dataroot,
                    cancelled=job.cancel_requested,
                    on_model=lambda model: job.set_progress(
                        done, message=f"向き推定（{model}）"),
                ))

            merge_stats = merge_and_fit(
                entries_by_sample,
                merge_params=req.merge_params,
                box_fitting_params=req.box_fitting_params or {},
                label_to_category_group=req.label_to_category_group,
                # 底面推定用の地面点（load_lidar が保存した .npz から読む）
                ground_loader=lambda sample: load_ground_points(
                    lidar_paths.get(sample)
                ),
                use_lidar=req.use_lidar,
                merge_enabled=merge_enabled,
                orient_boxes=orient_boxes,
                reference_ego_poses=req.reference_ego_poses,
            )
        except Exception as exc:  # noqa: BLE001
            # 結合に失敗しても点群は残す（当てはめだけ諦める）
            logger.exception("inter-camera merge failed")
            merge_stats = {"error": f"{type(exc).__name__}: {exc}"}
    # 中断した場合も含め、内部用のキーは API へ出さない
    # （numpy を含むうえ、表示に使わない）
    for result in box_results:
        result.pop("_summary", None)
        result.pop("_channel", None)
        job.append_partial({"kind": "box", "data": result})

    return {
        "num_depth_frames": len(depth_results),
        "num_lidar_frames": len(lidar_results),
        "num_box_fittings": len(box_results),
        "num_fitted": sum(1 for b in box_results if b.get("status") == "fitted"),
        "num_merged_groups": merge_stats.get("num_groups", 0) if merge_enabled else 0,
        "num_merged_instances": merge_stats.get("num_merged", 0),
        # 結合後の点数が下限に届かず当てはめを飛ばしたフレーム数
        "num_too_few_points": merge_stats.get("num_too_few_points", 0),
        # AI モデルで向きを推定してボックスへ反映した数
        "num_orientation_applied": orientation_stats.get("num_applied", 0),
        # 「なぜ結合されなかったか」を後から確認するための記録
        # 結合しない場合は照合していないので出さない
        "merge_diagnostics": (
            merge_stats.get("diagnostics") if merge_enabled else None
        ),
        "box_merge_diagnostics": (
            merge_stats.get("box_diagnostics") if merge_enabled else None
        ),
        # ボックスの規定長と向きによる結合で、別のボックスへまとめた数
        "num_box_merged_boxes": merge_stats.get("num_box_merged_boxes", 0),
        # 動き（静止 / カルマンスムーザー）に応じた補正の診断情報
        "track_smoother_diagnostics": merge_stats.get("track_smoother_diagnostics"),
        "inference_time": round(time.perf_counter() - started_all, 3),
        "depth_estimations": depth_results,
        "lidar_pointclouds": lidar_results,
        "box_fittings": box_results,
    }


@router.post("/jobs", response_model=JobResponse, status_code=202)
def create_boxfitting_job(
    req: BoxFittingRequest,
    jobs: JobManager = Depends(get_job_manager),
) -> JobResponse:
    """Depth Estimation & Box Fitting ジョブを登録する."""
    job = jobs.submit(KIND, lambda j: _run_boxfitting(req, j))
    return JobResponse(**job.to_dict(since=0))


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_boxfitting_job(
    job_id: str,
    since: int = Query(0, ge=0, description="受け取り済みの部分結果の件数"),
    jobs: JobManager = Depends(get_job_manager),
) -> JobResponse:
    job = jobs.get(job_id)
    if job is None or job.kind != KIND:
        raise HTTPException(status_code=404, detail="ジョブが見つかりません")
    return JobResponse(**job.to_dict(since=since))


@router.delete("/jobs/{job_id}", response_model=JobResponse)
def cancel_boxfitting_job(
    job_id: str, jobs: JobManager = Depends(get_job_manager)
) -> JobResponse:
    job = jobs.get(job_id)
    if job is None or job.kind != KIND:
        raise HTTPException(status_code=404, detail="ジョブが見つかりません")
    jobs.cancel(job_id)
    return JobResponse(**job.to_dict())


@router.get("/jobs", response_model=list[JobResponse])
def list_boxfitting_jobs(
    jobs: JobManager = Depends(get_job_manager),
) -> list[JobResponse]:
    return [JobResponse(**j.to_dict()) for j in jobs.list(KIND)]


@router.post("/refilter", response_model=RefilterResponse)
def refilter_instances(req: RefilterRequest) -> RefilterResponse:
    """保存済みの深度マップから点群を作り直し、新しいパラメータで再フィルタする.

    ジョブにせず同期で返す。1 sample・6 カメラで 1 秒弱に収まるため、
    ポーリングを挟むと UI が煩雑になるだけになる。

    **モデルはロードしない。** ROR / DBSCAN に DA3 は不要で、
    model_registry を経由すると調整のたびに VRAM を占有してしまう。
    """
    from app.services.refilter import refilter

    settings = get_settings()
    frames = [f.model_dump() for f in req.frames]
    try:
        results, elapsed = refilter(
            settings.DERIVED_ROOT, frames,
            depth_params=req.depth_params,
            nb_points_ratio=req.nb_points_ratio,
            lidar_params=req.lidar_params,
            min_lidar_points=req.min_lidar_points,
            depth_correction_method=req.depth_correction_method,
            max_lidar_points_for_depth=req.max_lidar_points_for_depth,
            stored_points_max=req.stored_points_max,
            lshape_params=req.lshape_params,
            distance_params=req.distance_params,
            # 推論本体と同じ読み方にする。depth_params を無視すると、
            # 点群の範囲が変わって外れ値除去の結果がずれる
            max_depth=(req.depth_params or {}).get(
                "max_depth",
                req.max_depth if req.max_depth is not None
                else settings.DEPTH_MAX_DISTANCE,
            ),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("refilter failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return RefilterResponse(instances=results, elapsed_sec=round(elapsed, 3))


@router.post("/track-smoother", response_model=TrackSmootherResponse)
def rerun_track_smoother(req: TrackSmootherRequest) -> TrackSmootherResponse:
    """manual のボックスに Track Smoother 以降の処理をやり直す（Rerun Track Smoother）.

    /refilter と同じく同期で返す（モデルを使わず、1 シーンで 1 秒未満）。
    """
    from app.services.manual_track_smoother import rerun_track_smoother as run

    started = time.perf_counter()
    try:
        result = run([b.model_dump() for b in req.boxes], req.reference_ego_poses,
                     req.box_fitting_params)
    except Exception as exc:  # noqa: BLE001
        logger.exception("track smoother rerun failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return TrackSmootherResponse(**result, elapsed_sec=round(time.perf_counter() - started, 3))


@router.get("/status")
def status() -> dict[str, str]:
    return {"kind": KIND, "implemented": "stub"}
