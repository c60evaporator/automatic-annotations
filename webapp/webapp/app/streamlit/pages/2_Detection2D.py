"""2D Object Detection ページ.

## 推論の起動方式

「Run Inference」でジョブを登録し、job_id だけを session_state に持つ。
推論はサーバー側で走り続けるので、スライダーを動かして再実行が入っても
推論は止まらない。

進捗表示は st.fragment(run_every=...) を使う。
フラグメントの中だけが定期的に再実行されるので、
パラメータ欄や画像グリッドを巻き込んで再描画せずに済む。
（ページ全体を st.rerun でループさせると、そのたびに
  画像の再デコードとテーブルの再構築が走って重い）

## manual 編集

manual 編集レコードがあれば、それを既定の表示対象にする（推論直後だけは推論結果）。
「manual編集」でページ全体を manual 編集モード（det2d_manual_mode.py）に切り替える。

## ボックスの見せ方

ラベル文字は画像に焼き込まない。1600x900 を2列で並べると潰れて読めない。
右側の凡例に色見本を出し、チェックで表示・非表示を切り替える。
"""
from __future__ import annotations

import streamlit as st

from app.core.config import get_settings
from app.services.camera_service import order_cameras
from app.services.inference_client import (
    InferenceServerError,
    cancel_detection2d_job,
    get_detection2d_job,
    is_available,
    submit_detection2d,
)
from app.services.label_service import (
    sublabel_groups,
    sublabel_to_label,
    label_groups,
    scaled_nms_same_class_ious,
    scaled_score_thresholds,
    validate_label_config,
)
from app.services.detection2d_service import (
    delete_run,
    get_run,
    resolve_display_run,
    save_detection_run,
)
from app.services import detection2d_manual_service as manual_svc
from app.models.ann_intermediate import RUN_STATUS_SUCCEEDED
from app.services.sample_service import get_skipped_sample_indices
from app.services.frame_image import get_keyframe_image
from app.services.depth_boxfitting_manual_service import manual_ref_block_message
from app.streamlit import state as S
from app.streamlit.det2d_manual_mode import render_manual_mode
from app.streamlit.components.sample_token import render_sample_token
from app.streamlit.components.det2d_viewer import (
    TEXT_MODES,
    count_by_label,
    labels_in_items,
    render_camera_comparison_grid,
    render_camera_grid,
    render_label_legend,
)
from app.streamlit.components.waypoint_viewer import render_scene_waypoint_view
from app.streamlit.data_access import (
    clear_caches,
    get_dataset,
    get_scene,
    list_detection_runs,
    list_frames_by_scene,
    list_gt_boxes_2d,
    list_samples,
    list_sensors,
    load_detection_run_boxes,
)

# シーン未選択ならここで描画を打ち切る
dataset_id, scene_token = S.require_scene()
dataset = get_dataset(dataset_id)
scene = get_scene(dataset_id, scene_token)
samples = list_samples(dataset_id, scene_token)
# 表示順は Settings.CAM_DISPLAY_ORDER で決める。
# DB からは channel 名の昇順（CAM_BACK が先頭）で返るため
cam_sensors = order_cameras(list_sensors(dataset_id, modality="camera"))
n_cameras = len(cam_sensors)
settings = get_settings()

st.subheader("2D Object Detection by Grounding DINO")

# ラベルを増やしたときの設定漏れ（閾値やカテゴリ変換の未定義）は
# 実行時まで気付きにくいので、ページ表示のタイミングで洗い出す
config_problems = validate_label_config()
if config_problems:
    with st.expander(f"⚠️ ラベル設定に {len(config_problems)} 件の問題があります"):
        for msg in config_problems:
            st.write("-", msg)

# manual 編集モード中は、通常の画面を出さずに編集画面だけを描く
if st.session_state.get(S.DET2D_MANUAL_MODE):
    render_manual_mode(dataset_id, scene_token, dataset, scene, samples, cam_sensors)
    S.render_selection_sidebar(dataset_name=dataset["name"], scene_name=scene["name"])
    st.stop()

# ジョブ状態は session_state に置く。
# job_id はシーンに紐づくので、シーンを変えたら state 側でクリアされる
JOB_ID = S.DET2D_JOB_ID
RESULTS = S.DET2D_RESULTS

# SigLIP2 の再判定で論理削除されたボックスを表示するか。
# **結果の読み込み条件に使うので、ウィジェットより前に解決する**
OPT_SHOW_DELETED, W_SHOW_DELETED = "det2d_show_deleted", "_w_det2d_show_deleted"
show_deleted = S.sticky_value(OPT_SHOW_DELETED, False)
# 表示中の結果が「どの設定で読まれたか」を覚えておく。
# 論理削除の除外は SQL 側で行うため、切り替えたら読み直す必要がある
RESULTS_SHOW_DELETED = "det2d_results_show_deleted"
PARTIAL_SINCE = S.DET2D_PARTIAL_SINCE
SAVED_JOB_ID = S.DET2D_SAVED_JOB_ID
VIEW_RUN_ID = S.DET2D_VIEW_RUN_ID

st.session_state.setdefault(PARTIAL_SINCE, 0)
MANUAL_VIEW = S.DET2D_VIEW_MANUAL


def _load_view(view_id: str, include_deleted: bool) -> dict:
    """表示対象（run または manual）のボックスを読む."""
    if view_id == MANUAL_VIEW:
        return manual_svc.load_boxes(dataset_id, scene_token)
    return load_detection_run_boxes(view_id, include_deleted)


manual_summary = manual_svc.summarize(dataset_id, scene_token)
has_manual = manual_summary["nbr_frames"] > 0

# --- 初期表示: DB に保存済みの manual / run から読み込む -----------------------
# manual があればそれを優先する。無ければ detection2d_service 側の優先順
# （トラッキングの参照先 → 最新の成功 run）。
# 推論を実行した後は、その結果をそのまま表示し続ける
if RESULTS not in st.session_state:
    run_id, reason = (MANUAL_VIEW, "manual") if has_manual else resolve_display_run(
        dataset_id, scene_token
    )
    if run_id:
        st.session_state[RESULTS] = _load_view(run_id, show_deleted)
        st.session_state[VIEW_RUN_ID] = run_id
    else:
        st.session_state[RESULTS] = {}
        st.session_state[VIEW_RUN_ID] = None
    st.session_state[RESULTS_SHOW_DELETED] = show_deleted

elif st.session_state.get(RESULTS_SHOW_DELETED) != show_deleted:
    # Show deleted を切り替えた。保持している結果は除外済みなので、
    # 表示中の run から読み直す（推論直後の未保存結果には効かない）
    view_run_id = st.session_state.get(VIEW_RUN_ID)
    if view_run_id:
        st.session_state[RESULTS] = _load_view(view_run_id, show_deleted)
    st.session_state[RESULTS_SHOW_DELETED] = show_deleted


param_col, map_col = st.columns([2, 1])

# ------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------
with param_col:
    # 既定は畳んでおく。カメラ画像を見るためのスクロール量を減らすのが目的。
    # 畳んでいてもウィジェットは生成されるので、値は保持される
    with st.expander("Inference Parameters", expanded=False):
        # 処理の適用順に並べる（検出 → 再判定 → 重複除去 → 0 件の救済）
        (det_tab, reclassify_tab, duplicate_tab, whole_image_tab) = st.tabs([
            "Detection2D", "Re-Classification",
            "Duplicate Suppression", "Whole-Image Fallback",
        ])
        with det_tab:
            sample_interval_col, score_threshold_col, nms_threshold_col = st.columns(3)

            with sample_interval_col:
                st.markdown("**Sample Interval**")
                sample_interval = st.number_input(
                    "Sample Interval", min_value=1, max_value=10,
                    value=settings.DET2D_DEFAULT_SAMPLE_INTERVAL, step=1,
                    label_visibility="collapsed",
                )
                sample_indices = get_skipped_sample_indices(len(samples), sample_interval)
                n_groups = len(label_groups())
                st.caption(f"{len(sample_indices)} samples: {sample_indices}")
                st.caption(
                    f"推論回数 = {len(sample_indices)} × {n_cameras} cam × {n_groups} grp "
                    f"= {len(sample_indices) * n_cameras * n_groups}"
                )

            with score_threshold_col:
                st.markdown("**Score Threshold**")
                score_threshold_ratio = st.slider(
                    "Ratio", key="score_threshold_ratio",
                    min_value=0.0, max_value=2.0, value=1.0, step=0.05,
                )
                # 閾値はカテゴリグループ単位（config の
                # DET2D_DEFAULT_SCORE_THRESHOLDS がグループ名をキーに持つ）
                score_thresholds = scaled_score_thresholds(score_threshold_ratio)
                st.table(score_thresholds, border="horizontal", width="content")

            with nms_threshold_col:
                st.markdown("**NMS Threshold**")
                nms_threshold_ratio = st.slider(
                    "Ratio", key="nms_threshold_ratio",
                    min_value=0.0, max_value=2.0, value=1.0, step=0.05,
                )
                nms_same = scaled_nms_same_class_ious(nms_threshold_ratio)
                nms_cross = min(
                    settings.DET2D_NMS_CROSS_CLASS_IOU * nms_threshold_ratio, 1.0
                )
                same_nms_col, cross_nms_col = st.columns([2, 1])
                with same_nms_col:
                    st.table(nms_same, border="horizontal", width="content")
                with cross_nms_col:
                    st.text(f"Cross-class NMS IOU: {nms_cross:.3f}")

        with reclassify_tab:
            reclassify_margin = st.slider(
                "Re-Classification Crop Margin", 0.0,
                settings.RECLASSIFICATION_CROP_MARGIN_RATIO_MAX,
                value=settings.DEFAULT_RECLASSIFICATION_CROP_MARGIN_RATIO, step=0.05,
                help=("SigLIP2 の再判定で切り出す範囲を、ボックスの幅・高さに対して"
                      "どれだけ広げるか。周囲が写らないと zero-shot 分類が当たらない"),
            )
            reclassify_delete_margin = st.slider(
                "Re-Classification Delete Margin", 0.0,
                settings.RECLASSIFICATION_DELETE_MARGIN_MAX,
                value=settings.DEFAULT_RECLASSIFICATION_DELETE_MARGIN, step=0.001,
                help=("「使わない」候補（RE_CLASSIFICATION_CANDIDATES の値が None）の最大スコアが、"
                      "残す候補の最大スコアをこの値より大きく上回ったときだけ削除する"
                      "（SigLIP2 の sigmoid スコアの差）。0 ならスコア最大の候補で決める"),
            )
            st.caption(
                "対象ラベル: "
                + ", ".join(settings.RE_CLASSIFICATION_CANDIDATES)
                + "（config の RE_CLASSIFICATION_CANDIDATES で指定）"
            )

        with duplicate_tab:
            ios_threshold = st.slider(
                "IoS Delete Threshold", 0.0,
                settings.DET2D_IOS_DELETE_THRESHOLD_MAX,
                value=settings.DET2D_IOS_DELETE_THRESHOLD, step=0.05,
                help=("同じラベルのボックスがほぼ内包関係にあるとき、片方を削除する。"
                      "IoU の NMS は大小差があると効かないため、IoS（小さい方の面積に"
                      "対する重なり率）で判定する。0 で無効"),
            )
            small = [l for l, d in settings.DET2D_IOS_DELETE_DIRECTION.items() if d == "small"]
            big = [l for l, d in settings.DET2D_IOS_DELETE_DIRECTION.items() if d == "big"]
            multi_big = [l for l, d in settings.DET2D_IOS_DELETE_DIRECTION.items() if d == "multi_big"]
            st.caption(
                f"小さい方を削除: {', '.join(small)} / 大きい方を削除: {', '.join(big)}"
                f" / 複数を内包する大きい方のみ削除: {', '.join(multi_big)}"
                "（config の DET2D_IOS_DELETE_DIRECTION で指定）"
            )

        with whole_image_tab:
            whole_cols = st.columns(2)
            with whole_cols[0]:
                whole_image_threshold = st.slider(
                    "Whole-Image Score Threshold", 0.0,
                    settings.WHOLE_IMAGE_SCORE_THRESHOLD_MAX,
                    # SigLIP のスコアは低めに出るので刻みを細かくする
                    value=settings.DEFAULT_WHOLE_IMAGE_SCORE_THRESHOLD, step=0.02,
                    help=("検出が 0 件のフレームで、画像全体を分類して救済する。"
                          "このスコア未満なら採用しない（論理削除として残るので、"
                          "Show deleted と Box text=Score で分布を確認できる）"),
                )
            with whole_cols[1]:
                whole_image_resize = st.slider(
                    "Whole-Image Resize Ratio", 0.1,
                    settings.WHOLE_IMAGE_RESIZE_RATIO_MAX,
                    value=settings.DEFAULT_WHOLE_IMAGE_RESIZE_RATIO, step=0.05,
                    help="分類へ渡す前の縮小率。元解像度のままでは前処理が重い",
                )
            positives = [
                k for k, v in settings.WHOLE_IMAGE_CANDIDATES.items() if v
            ]
            negatives = [
                k for k, v in settings.WHOLE_IMAGE_CANDIDATES.items() if not v
            ]
            st.caption(
                f"採用候補: {', '.join(positives)} / 除外候補: {', '.join(negatives)}"
                "（config の WHOLE_IMAGE_CANDIDATES で指定）"
            )

# ------------------------------------------------------------------
# Run / progress
# ------------------------------------------------------------------


def _build_payload() -> dict:
    """推論リクエストを組み立てる.

    対象フレームは webapp 側で決めて渡す。推論サーバーは DB を持たないので、
    「どの画像を処理するか」を知っているのはこちら側だけ。
    """
    selected_tokens = {samples[i]["token"]: i for i in sample_indices}
    cam_frames = list_frames_by_scene(dataset_id, scene_token)
    frames = [
        {
            "sample_data_token": f["token"],
            "sample_token": f["sample_token"],
            "filename": f["filename"],
            "channel": f["channel"],
            "width": f["width"],
            "height": f["height"],
            "sample_idx": selected_tokens[f["sample_token"]],
        }
        for f in cam_frames
        if f["modality"] == "camera" and f["sample_token"] in selected_tokens
    ]
    # 閾値はグループ単位でまとめて渡す。
    # 並列の dict を複数渡す形だと、キーの取りこぼしが実行時まで分からない
    groups = [
        {
            "name": name,
            # プロンプトにはサブラベルを渡す（呼び方の違いを列挙して
            # 見逃しを減らす）。畳み込みは推論サーバー側で行う
            "labels": sublabel_groups()[name],
            "score_threshold": score_thresholds.get(name, 0.3),
            "nms_same_class_iou": nms_same.get(name, 0.6),
        }
        for name, labels in label_groups().items()
    ]
    return {
        "dataroot": dataset["dataroot"],
        "frames": frames,
        "label_groups": groups,
        "nms_cross_class_iou": nms_cross,
        # サブラベル -> ラベルの逆引き（ラベル体系は webapp 側の設定）
        "sublabel_to_label": sublabel_to_label(),
        # SigLIP2 によるラベル再判定（設定のスナップショット）
        "re_classification_candidates": {
            label: dict(mapping)
            for label, mapping in settings.RE_CLASSIFICATION_CANDIDATES.items()
        },
        "reclassification_crop_margin_ratio": float(reclassify_margin),
        "reclassification_delete_margin": float(reclassify_delete_margin),
        # 内包関係の重複検出を落とす（IoU の NMS では合体できないケース）
        # 検出 0 件のフレームを画像全体の分類で救済する
        "whole_image_candidates": dict(settings.WHOLE_IMAGE_CANDIDATES),
        "whole_image_score_threshold": float(whole_image_threshold),
        "whole_image_resize_ratio": float(whole_image_resize),
        "ios_delete_threshold": float(ios_threshold),
        "ios_delete_direction": dict(settings.DET2D_IOS_DELETE_DIRECTION),
        "ios_multi_big_vertical_coverage": settings.DET2D_IOS_MULTI_BIG_VERTICAL_COVERAGE,
        "stub_delay_sec": settings.DET2D_STUB_DELAY_SEC,
    }


def _merge_partial(items: list[dict]) -> None:
    """部分結果を sample_data_token 単位で取り込む."""
    store = st.session_state[RESULTS]
    for item in items:
        store[item["sample_data_token"]] = item.get("boxes", [])


def _save_completed_job(job: dict) -> None:
    """完了したジョブを 1 run として DB に保存する.

    キャンセル・失敗した run も status 付きで残す。
    「実行したが失敗した」記録が消えると、同じ設定で何度も試すことになる。
    """
    try:
        params_id = save_detection_run(
            dataset_id, scene_token,
            job=job,
            boxes_by_frame=st.session_state[RESULTS],
            sample_interval=sample_interval,
            score_threshold=score_thresholds,
            nms_same_class_ious=nms_same,
            nms_cross_class_iou=nms_cross,
            model_name=settings.DET2D_MODEL_NAME,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"検出結果の保存に失敗しました: {exc}")
        return

    # 保存した run を「表示中の run」にし、DB から読み直す
    st.session_state[VIEW_RUN_ID] = params_id
    clear_caches()
    st.session_state[RESULTS] = load_detection_run_boxes(params_id, show_deleted)
    st.session_state[RESULTS_SHOW_DELETED] = show_deleted


with param_col:
    with st.container(border=True):
        # パラメータ欄を畳んでいても現在値が分かるようにしておく
        st.caption(
            f"interval={sample_interval} / "
            f"score×{score_threshold_ratio:g} / nms×{nms_threshold_ratio:g} / "
            f"{len(sample_indices)} samples × {n_cameras} cam × {n_groups} grp"
        )
        run_col, cancel_col, status_col = st.columns([1, 1, 3])

        with run_col:
            disabled = bool(st.session_state.get(JOB_ID))
            if st.button("Run Inference", type="primary", disabled=disabled):
                if not is_available():
                    st.error("推論サーバーに接続できません。")
                else:
                    try:
                        job = submit_detection2d(_build_payload())
                        S.set_selection(JOB_ID, job["job_id"])
                        st.session_state[RESULTS] = {}
                        st.session_state[PARTIAL_SINCE] = 0
                        st.rerun()
                    except InferenceServerError as exc:
                        st.error(str(exc))

        with cancel_col:
            if st.session_state.get(JOB_ID):
                if st.button("Cancel"):
                    try:
                        cancel_detection2d_job(st.session_state[JOB_ID])
                    except InferenceServerError as exc:
                        st.warning(str(exc))

        @st.fragment(run_every=1.0)
        def progress_area() -> None:
            """進捗表示。ここだけが1秒ごとに再実行される."""
            job_id = st.session_state.get(JOB_ID)
            if not job_id:
                done = len(st.session_state[RESULTS])
                if done:
                    st.caption(f"検出結果: {done} フレーム分を保持中")
                return

            try:
                job = get_detection2d_job(job_id, since=st.session_state[PARTIAL_SINCE])
            except InferenceServerError as exc:
                st.error(str(exc))
                return

            new = job.get("partial") or []
            if new:
                _merge_partial(new)
                st.session_state[PARTIAL_SINCE] += len(new)

            st.progress(
                min(job["progress"], 1.0),
                text=f"{job['processed']}/{job['total']}  {job['message']}",
            )
            st.caption(
                f"status={job['status']} / {job['elapsed_sec']:.1f}s / "
                f"完了フレーム {st.session_state[PARTIAL_SINCE]}"
            )

            if job["status"] in ("succeeded", "failed", "cancelled"):
                # 二重保存の防止。ポーリングは1秒ごとに走るため、
                # 完了を複数回検知しうる
                if st.session_state.get(SAVED_JOB_ID) != job_id:
                    st.session_state[SAVED_JOB_ID] = job_id
                    _save_completed_job(job)

                st.session_state.pop(JOB_ID, None)
                if job["status"] == "failed":
                    st.error(job.get("error") or "推論に失敗しました")
                # フラグメント外（画像グリッド）も更新するため全体を再実行する
                st.rerun()

        with status_col:
            progress_area()

# ------------------------------------------------------------------
# Saved runs
# ------------------------------------------------------------------
def _enter_manual_mode() -> None:
    st.session_state[S.DET2D_MANUAL_MODE] = True
    st.session_state.pop(S.DET2D_MANUAL_EDIT, None)
    st.session_state.pop(S.DET2D_MANUAL_SELECTED, None)


with param_col:
    runs = list_detection_runs(dataset_id, scene_token)
    if runs or has_manual:
        n_items = len(runs) + (1 if has_manual else 0)
        with st.expander(f"保存済みの推論結果（{n_items} 件）", expanded=False):
            current = st.session_state.get(VIEW_RUN_ID)

            def _manual_label() -> str:
                mark = "★ " if current == MANUAL_VIEW else ""
                by = manual_summary["by_status"]
                updated = manual_summary["updated_at"]
                updated_s = f"  更新 {updated.strftime('%m-%d %H:%M:%S')}" if updated else ""
                # manual は run と別物なので、色と絵文字で目立たせる
                return (f"{mark}:orange-background[**✏️ manual編集**]  "
                        f"{manual_summary['nbr_frames']} frames / "
                        f"{manual_summary['nbr_boxes']} boxes  "
                        f"reviewed {by.get('reviewed', 0) + by.get('approved', 0)}"
                        f"/{manual_summary['nbr_frames']}{updated_s}")

            def _run_label(run: dict) -> str:
                mark = "★ " if run["id"] == current else ""
                started = run["started_at"].strftime("%m-%d %H:%M:%S")
                refs = f" / tracking参照 {run['nbr_tracking_runs']}" if run["nbr_tracking_runs"] else ""
                return (f"{mark}{started}  [{run['status']}]  "
                        f"{run['nbr_boxes']} boxes  interval={run['sample_interval']}{refs}"
                        # tools/ の調査スクリプトに渡す ID
                        f"  run={run['id']}")

            options = ([MANUAL_VIEW] if has_manual else []) + [r["id"] for r in runs]
            labels = {r["id"]: _run_label(r) for r in runs}
            if has_manual:
                labels[MANUAL_VIEW] = _manual_label()
            # manual があればそれを既定の選択肢にする
            default_option = MANUAL_VIEW if has_manual else current
            selected_run = st.radio(
                "表示する run", options,
                index=options.index(default_option) if default_option in options else 0,
                format_func=lambda rid: labels[rid],
                # manual の有無で選択肢が変わる。キーを分けて、manual ができたら
                # 既定（manual）から選び直させる
                key=f"_w_det2d_run_select_{int(has_manual)}",
            )
            selected_is_manual = selected_run == MANUAL_VIEW
            target = None if selected_is_manual else next(
                r for r in runs if r["id"] == selected_run
            )

            show_col, manual_col, delete_col = st.columns(3)
            with show_col:
                if st.button("この run を表示", width="content",
                             disabled=selected_run == current):
                    st.session_state[VIEW_RUN_ID] = selected_run
                    st.session_state[RESULTS] = _load_view(selected_run, show_deleted)
                    st.session_state[RESULTS_SHOW_DELETED] = show_deleted
                    st.rerun()
            with manual_col:
                # manual 編集には、manual を選んでいるとき、または
                # manual が無いシーンで run を選んでいるときだけ入れる
                if selected_is_manual:
                    if st.button("manual編集", type="primary", width="content"):
                        _enter_manual_mode()
                        st.rerun()
                elif not has_manual:
                    running = bool(st.session_state.get(JOB_ID))
                    ok = target["status"] == RUN_STATUS_SUCCEEDED
                    if st.button(
                        "manual編集", width="content", disabled=running or not ok,
                        help=("選択中の run のボックスを manual に引き継いで編集を始める"
                              if ok else "成功した run からのみ manual を作れます"),
                    ):
                        try:
                            manual_svc.create_from_run(dataset_id, scene_token, selected_run)
                        except ValueError as exc:
                            st.error(str(exc))
                        else:
                            _enter_manual_mode()
                            st.rerun()
            with delete_col:
                # manual の削除は manual 編集モードの Delete Scene Boxes で行う
                if target is not None:
                    if target["nbr_tracking_runs"]:
                        # この run を消すと、参照している Instance Tracking の結果と
                        # そこから作られた 3D ボックスまで CASCADE で消える
                        st.warning(
                            f"この run は Instance Tracking {target['nbr_tracking_runs']} 件から"
                            "参照されています。削除すると連鎖して消えます。"
                        )
                    blocked = bool(target["nbr_manual_samples"])
                    if blocked:
                        st.info(manual_ref_block_message(target["nbr_manual_samples"]))
                    if st.button("削除", width="content", disabled=blocked):
                        delete_run(selected_run)
                        if current == selected_run:
                            st.session_state.pop(RESULTS, None)
                            st.session_state.pop(VIEW_RUN_ID, None)
                        clear_caches()
                        st.rerun()

# ------------------------------------------------------------------
# Sample selection (param_col の一番下)
# ------------------------------------------------------------------
with param_col:
    default_idx = sample_indices[len(sample_indices) // 2] if sample_indices else 0
    selected_sample_idx = st.select_slider(
        "Select Sample",
        options=sample_indices or [0],
        value=default_idx,
    )

# ------------------------------------------------------------------
# Scene map (map_col)
# ------------------------------------------------------------------
# 地図はスライダーの値だけに依存する。スライダーを先に読んでから描くので、
# プレースホルダを挟む必要がない（map_col は表示位置を決めるだけ）
with map_col:
    render_scene_waypoint_view(
        dataset_id, dataset["dataroot"], scene["token"],
        title=scene["name"],
        highlight_index=selected_sample_idx,
        height=320,
        show_sample_info=False,
    )

# ------------------------------------------------------------------
# Predicted bounding boxes view
# ------------------------------------------------------------------
st.divider()

view_col, opt_col = st.columns([8, 1])

# 凡例に件数を出すため、画像とボックスの取得を先に済ませる
selected_sample = samples[selected_sample_idx]
results = st.session_state[RESULTS]

# 表示オプションは正規キーに保存しておく。
# 「Run Inference」で st.rerun() が走ると、その下のウィジェットは
# その実行で生成されず、Streamlit に状態を破棄されてしまうため
OPT_SHOW_GT, W_SHOW_GT = "det2d_show_gt", "_w_det2d_show_gt"
OPT_MIN_SCORE,  W_MIN_SCORE  = "det2d_min_score",  "_w_det2d_min_score"
OPT_TEXT_MODE,  W_TEXT_MODE  = "det2d_text_mode",  "_w_det2d_text_mode"

# GT との並列表示。チェックすると 1 カメラ 1 行で左右に並べる
show_gt = S.sticky_value(OPT_SHOW_GT, False)


items = []
for sensor in cam_sensors:
    image, frame = get_keyframe_image(
        dataset_id, dataset["dataroot"], selected_sample["token"], sensor["token"]
    )
    token = frame["token"] if frame else None
    item = {
        "channel": sensor["channel"],
        "image": image,
        "boxes": results.get(token, []),
        "pending": token not in results,
    }
    if show_gt:
        # 3D→2D の投影はキャッシュされるので、再実行のたびには走らない
        item["gt_boxes"] = list_gt_boxes_2d(
            dataset_id, selected_sample["token"], sensor["token"]
        )
    items.append(item)

with opt_col:
    # 選択中の sample_token（調査時に DB と突き合わせるため）
    render_sample_token(selected_sample["token"])
    S.init_sticky(W_SHOW_GT, OPT_SHOW_GT, False)
    st.checkbox(
        "Compare with GT", key=W_SHOW_GT,
        on_change=S.sync_sticky, args=(W_SHOW_GT, OPT_SHOW_GT),
        help="1カメラ1行で、左に Ground truth・右に推論結果を並べる",
    )
    S.init_sticky(W_SHOW_DELETED, OPT_SHOW_DELETED, False)
    st.checkbox(
        "Show deleted", key=W_SHOW_DELETED,
        on_change=S.sync_sticky, args=(W_SHOW_DELETED, OPT_SHOW_DELETED),
        help=("SigLIP2 のラベル再判定で削除されたボックスも表示する。"
              "Box text が Label のときは \"deleted\" と表示される"),
    )
    S.init_sticky(W_MIN_SCORE, OPT_MIN_SCORE, 0.0)
    min_score = st.slider(
        "Min score", 0.0, 1.0, step=0.05, key=W_MIN_SCORE,
        on_change=S.sync_sticky, args=(W_MIN_SCORE, OPT_MIN_SCORE),
    )
    # 画像に重ねる文字。既定は None（枠だけ）。
    # 文字色は枠線と同じにするので、凡例の色と対応が付く
    S.init_sticky(W_TEXT_MODE, OPT_TEXT_MODE, TEXT_MODES[0])
    text_mode = st.radio(
        "Box text", TEXT_MODES, key=W_TEXT_MODE,
        on_change=S.sync_sticky, args=(W_TEXT_MODE, OPT_TEXT_MODE),
    )

    # ラベルは画像に焼き込まず、この凡例の色で判別する。
    # 表示するのは「いま選んでいる sample に出ているラベル」だけ。
    # GT を並べているときは GT 側のラベルも凡例に含める
    legend_source = items
    if show_gt:
        legend_source = [
            {**item, "boxes": (item.get("boxes") or []) + (item.get("gt_boxes") or [])}
            for item in items
        ]
    legend_labels = labels_in_items(legend_source, min_score=0.0)
    if legend_labels:
        enabled_labels = render_label_legend(
            legend_labels,
            counts=count_by_label(legend_source, min_score=0.0),
        )
    else:
        # 凡例が空でも、他 sample の結果を消さないよう None にする
        # （空集合を渡すと「全ラベル非表示」の意味になってしまう）
        enabled_labels = None
        st.caption("このサンプルには表示できるボックスがありません")

with view_col:
    if show_gt:
        render_camera_comparison_grid(
            items,
            min_score=min_score,
            enabled_labels=enabled_labels,
            text_mode=text_mode,
        )
    else:
        render_camera_grid(
            items,
            columns=2,
            min_score=min_score,
            enabled_labels=enabled_labels,
            text_mode=text_mode,
        )

S.render_selection_sidebar(dataset_name=dataset["name"], scene_name=scene["name"])
