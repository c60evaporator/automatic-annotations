"""Instance Tracking ページ.

構成は 2_Detection2D.py を踏襲している（パラメータ → 実行 → 保存済み run →
Sample スライダー → 地図 → 画像グリッド）。

Detection2D との違い:
  - プロンプトに使う Detection2D run を選ぶ
  - Sample スライダーは全 sample を選べる
    （トラッキングは interval の間の sample にも結果が出るため）
  - 表示はマスク中心。色分けを「ラベル」と「Track ID」で切り替えられる
"""
from __future__ import annotations

import streamlit as st

from app.core.config import get_settings
from app.models.ann_intermediate import (
    BOX_PROMPT_SOURCE_MANUAL,
    BOX_PROMPT_SOURCE_RUN,
    BOX_PROMPT_SOURCE_RUN_PRIORITIZED,
    IOU_LABEL_MATCHES,
    IOU_METHODS,
    TRACK_ID_INHERITANCE_FB,
    TRACK_ID_INHERITANCES,
)
from app.services.camera_service import order_cameras
from app.services.inference_client import (
    InferenceServerError,
    cancel_instance_tracking_job,
    get_instance_tracking_job,
    is_available,
    submit_instance_tracking,
)
from app.services.frame_image import get_keyframe_image
from app.services import detection2d_manual_service as manual_svc
from app.services.instance_tracking_service import (
    build_tracking_payload,
    check_manual_coverage,
    delete_run,
    load_prompt_boxes,
    resolve_display_run,
    save_tracking_run,
)
from app.services.sample_service import get_skipped_sample_indices
from app.services.depth_boxfitting_manual_service import manual_ref_block_message
from app.streamlit import state as S
from app.streamlit.components.sample_token import render_sample_token
from app.streamlit.components.det2d_viewer import render_label_legend
from app.streamlit.components.instance_tracking_viewer import (
    BOX_MODE_INSTANCE,
    BOX_MODE_PROMPT,
    BOX_MODES,
    ORIGIN_PROMPT,
    preferred_instances,
    ORIGIN_BACKWARD,
    ORIGIN_FORWARD,
    ORIGIN_PROPAGATED,
    render_instance_comparison_grid,
    split_by_origin,
    COLOR_MODE_LABEL,
    COLOR_MODE_TRACK,
    COLOR_MODES,
    INSTANCE_TEXT_MODES,
    TEXT_MODE_TRACK,
    color_for_track,
    legend_entries,
    render_instance_grid,
)
from app.streamlit.components.det2d_viewer import color_for as color_for_label
from app.streamlit.components.waypoint_viewer import render_scene_waypoint_view
from app.streamlit.data_access import (
    clear_caches,
    get_dataset,
    get_scene,
    list_prompt_detection_runs,
    list_samples,
    list_sensors,
    list_tracking_runs,
    load_detection_run_boxes,
    load_tracking_run_instances,
)

dataset_id, scene_token = S.require_scene()
dataset = get_dataset(dataset_id)
scene = get_scene(dataset_id, scene_token)
samples = list_samples(dataset_id, scene_token)
# 表示順は Settings.CAM_DISPLAY_ORDER で決める。
# DB からは channel 名の昇順（CAM_BACK が先頭）で返るため
cam_sensors = order_cameras(list_sensors(dataset_id, modality="camera"))
n_cameras = len(cam_sensors)
settings = get_settings()

st.subheader("Instance Tracking by SAM2")

JOB_ID = S.TRACKING_JOB_ID
RESULTS = S.TRACKING_RESULTS
PARTIAL_SINCE = S.TRACKING_PARTIAL_SINCE
SAVED_JOB_ID = S.TRACKING_SAVED_JOB_ID
VIEW_RUN_ID = S.TRACKING_VIEW_RUN_ID

st.session_state.setdefault(PARTIAL_SINCE, 0)

# 表示オプションは正規キーに退避する。
# 「Run Inference」の st.rerun() で、その下のウィジェットは生成されず
# 状態が破棄されるため
OPT_COMPARE, W_COMPARE = "tracking_compare", "_w_tracking_compare"
W_SAMPLE = "_w_tracking_sample"
OPT_BOX, W_BOX = "tracking_box_mode", "_w_tracking_box_mode"
OPT_COLOR, W_COLOR = "tracking_color_mode", "_w_tracking_color_mode"
OPT_TEXT, W_TEXT = "tracking_text_mode", "_w_tracking_text_mode"

# --- 初期表示: DB に保存済みの run から読み込む -------------------------------
if RESULTS not in st.session_state:
    run_id, _reason = resolve_display_run(dataset_id, scene_token)
    if run_id:
        st.session_state[RESULTS] = load_tracking_run_instances(run_id)
        st.session_state[VIEW_RUN_ID] = run_id
    else:
        st.session_state[RESULTS] = {}
        st.session_state[VIEW_RUN_ID] = None

# プロンプトに使える Detection2D run と manual
prompt_runs = list_prompt_detection_runs(dataset_id, scene_token)
manual_summary = manual_svc.summarize(dataset_id, scene_token)
has_manual = manual_summary["nbr_frames"] > 0
PROMPT_MANUAL = "__manual__"
if not prompt_runs and not has_manual:
    st.warning(
        "プロンプトに使える 2D 検出結果がありません。"
        "先に 2D Object Detection を実行してください。"
    )
    # st.page_link はページ未登録時に KeyError を投げるため、state 側の
    # ラッパーを通す（単体テストや構成変更で落とさないため）
    S.safe_page_link("pages/2_Detection2D.py", "2D Object Detection へ", "🔍")
    st.stop()

param_col, map_col = st.columns([2, 1])

# ------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------
with param_col:
    with st.expander("Inference Parameters", expanded=False):
        st.markdown("**Box Prompt**")

        def _prompt_label(run: dict) -> str:
            return (f"{run['started_at'].strftime('%m-%d %H:%M:%S')}  "
                    f"{run['nbr_boxes']} boxes  interval={run['sample_interval']}")

        prompt_ids = [r["id"] for r in prompt_runs]
        prompt_labels = {r["id"]: _prompt_label(r) for r in prompt_runs}
        if has_manual:
            n_confirmed = (manual_summary["by_status"].get("reviewed", 0)
                           + manual_summary["by_status"].get("approved", 0))
            prompt_ids = [PROMPT_MANUAL] + prompt_ids
            prompt_labels[PROMPT_MANUAL] = (
                f":orange-background[**✏️ manual**]  {manual_summary['nbr_frames']} frames  "
                f"{manual_summary['nbr_boxes']} boxes  reviewed={n_confirmed}"
            )
        # 既定は manual、無ければ started_at が最新の run（list は新しい順で返る）。
        # manual の有無で選択肢が変わるので、key を分けて既定に戻す
        selected_prompt_id = st.radio(
            "Box Prompt", prompt_ids, index=0,
            format_func=lambda rid: prompt_labels[rid],
            label_visibility="collapsed",
            key=f"_w_tracking_box_prompt_{int(has_manual)}",
        )
        use_manual_only = selected_prompt_id == PROMPT_MANUAL
        selected_prompt = (
            None if use_manual_only
            else next(r for r in prompt_runs if r["id"] == selected_prompt_id)
        )

        prioritize_manual = st.checkbox(
            "Prioritize Manual", value=True,
            disabled=use_manual_only or not has_manual,
            help=("run を選んでいるとき、reviewed / approved の manual フレームは "
                  "manual のボックスを、それ以外のフレームは run のボックスを使う"),
        )
        manual_missing = 0
        if use_manual_only:
            st.markdown("**Interval**")
            prompt_interval = int(st.number_input(
                "Interval", min_value=1,
                value=settings.DET2D_DEFAULT_SAMPLE_INTERVAL, step=1,
                label_visibility="collapsed",
                help="manual のボックスをプロンプトとして与える sample の間隔",
            ))
            n_target, manual_missing = check_manual_coverage(
                dataset_id, scene_token, prompt_interval
            )
            if manual_missing:
                st.warning(
                    f"対象 {n_target} 画像のうち {manual_missing} 画像に manual フレームが"
                    "ありません。Detection2D の manual 編集（Fill From Run）で埋めるか、"
                    "Interval を変えてください"
                )
            else:
                st.caption(f"対象 {n_target} 画像すべてに manual フレームがあります")
            box_prompt_source = BOX_PROMPT_SOURCE_MANUAL
            detection_run_id = None
        else:
            prompt_interval = selected_prompt["sample_interval"]
            box_prompt_source = (
                BOX_PROMPT_SOURCE_RUN_PRIORITIZED if has_manual and prioritize_manual
                else BOX_PROMPT_SOURCE_RUN
            )
            detection_run_id = selected_prompt_id

        # Box Prompt はタブの外（どの処理にも共通の入力）
        tracking_tab, inheritance_tab, miss_merge_tab = st.tabs(
            ["Instance Tracking", "Track ID Inheritance", "Miss Detection Track Merge"]
        )

        with tracking_tab:
            st.markdown("**Sweeps per Sample**")
            num_sweeps = st.number_input(
                "Sweeps per Sample",
                min_value=1,
                max_value=settings.CAM_FRAMES_PER_SAMPLE,
                value=settings.DEFAULT_TRACKING_NUM_SWEEPS,
                step=1, label_visibility="collapsed",
            )
            st.caption("1 ならキーフレームのみ。非キーフレームは伝播にのみ使う")

        with inheritance_tab:
            iou_col, match_col = st.columns(2)

            with iou_col:
                st.markdown("**IoU Threshold**")
                iou_threshold = st.slider(
                    "IoU Threshold", 0.0, 1.0,
                    value=settings.DEFAULT_TRACKING_IOU_THRESHOLD, step=0.05,
                    label_visibility="collapsed",
                )
                st.markdown("**IoU Method**")
                iou_method = st.selectbox(
                    "IoU Method", IOU_METHODS,
                    index=IOU_METHODS.index(settings.DEFAULT_TRACKING_IOU_METHOD),
                    label_visibility="collapsed",
                )

            with match_col:
                st.markdown("**IoU Label Match**")
                iou_label_match = st.selectbox(
                    "IoU Label Match", IOU_LABEL_MATCHES,
                    index=IOU_LABEL_MATCHES.index(
                        settings.DEFAULT_TRACKING_IOU_LABEL_MATCH
                    ),
                    label_visibility="collapsed",
                )
                st.caption(
                    "区間の境界で、伝播したインスタンスと"
                    "新しいプロンプトのインスタンスを照合する条件"
                )

                st.markdown("**Track ID Inheritance**")
                track_id_inheritance = st.radio(
                    "Track ID Inheritance", TRACK_ID_INHERITANCES,
                    index=TRACK_ID_INHERITANCES.index(
                        settings.DEFAULT_TRACK_ID_INHERITANCE
                    ) if settings.DEFAULT_TRACK_ID_INHERITANCE in TRACK_ID_INHERITANCES
                    else 0,
                    label_visibility="collapsed",
                    help=("continuous_id: Forward のみ。区間境界で次のプロンプトと照合。\n\n"
                          "forward_backward_matching: Forward と Backward を走らせ、"
                          "区間内で照合する。区間途中に現れたインスタンスを拾えるが、"
                          "推論時間は約 2 倍になる"),
                )

        with miss_merge_tab:
            is_fb = track_id_inheritance == TRACK_ID_INHERITANCE_FB
            miss_merge_enabled = st.checkbox(
                "Miss Detection Track Merge",
                value=settings.DEFAULT_MISS_DETECTION_MERGE,
                disabled=not is_fb,
                help=("Detection2D がキーフレームで検出を漏らすと、その前後でトラックが"
                      "途切れて別の track_id になる。前の区間で途切れた Forward と、"
                      "次の区間で新規に現れた Backward を、そのキーフレームのマスクで照合し、"
                      "ラベルが同じで Mask IoU が閾値以上なら同じ track_id にする"),
            )
            st.markdown("**Mask IoU Threshold**")
            miss_merge_iou = st.slider(
                "Mask IoU Threshold", 0.0, 1.0,
                value=settings.DEFAULT_MISS_DETECTION_MERGE_IOU_THRESHOLD, step=0.05,
                disabled=not (is_fb and miss_merge_enabled),
                label_visibility="collapsed",
            )
            if not is_fb:
                st.caption("Track ID Inheritance が forward_backward_matching のときのみ有効"
                           "（continuous_id には Backward の伝播が無いため）")
            else:
                st.caption("1 フレームだけで判定するため、ラベルは完全一致を要求する")
            # 無効化しても値は書き換えず、使用時に有効条件と AND を取る
            miss_detection_merge = bool(is_fb and miss_merge_enabled)

# ------------------------------------------------------------------
# Run / progress
# ------------------------------------------------------------------


def _merge_partial(items: list[dict]) -> None:
    """部分結果を取り込む.

    区間境界の sample は prompt と propagated の 2 件が別々に届く。
    フレーム単位で代入すると後から来たほうで上書きされてしまうので、
    由来をインスタンスに焼き込み、同じ由来のぶんだけ差し替える。
    """
    store = st.session_state[RESULTS]
    for item in items:
        token = item["sample_data_token"]
        origin = item.get("origin", ORIGIN_PROMPT)
        tagged = [
            {**inst, "origin": origin} for inst in item.get("instances", [])
        ]
        kept = [i for i in store.get(token, []) if i.get("origin") != origin]
        store[token] = kept + tagged


def _save_completed_job(job: dict) -> None:
    """完了したジョブを 1 run として DB に保存する."""
    try:
        params_id = save_tracking_run(
            dataset_id, scene_token,
            job=job,
            instances_by_frame=st.session_state[RESULTS],
            detection_run_id=detection_run_id,
            sample_interval=prompt_interval,
            box_prompt_source=box_prompt_source,
            num_sweeps=int(num_sweeps),
            iou_threshold=float(iou_threshold),
            iou_method=iou_method,
            iou_label_match=iou_label_match,
            track_id_inheritance=track_id_inheritance,
            miss_detection_merge=miss_detection_merge,
            miss_detection_merge_iou_threshold=float(miss_merge_iou),
            mask_score_threshold=settings.DEFAULT_TRACKING_MASK_SCORE_THRESHOLD,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"トラッキング結果の保存に失敗しました: {exc}")
        return

    st.session_state[VIEW_RUN_ID] = params_id
    clear_caches()
    st.session_state[RESULTS] = load_tracking_run_instances(params_id)


with param_col:
    with st.container(border=True):
        prompt_desc = {
            BOX_PROMPT_SOURCE_MANUAL: f"prompt=manual {manual_summary['nbr_boxes']} boxes",
            BOX_PROMPT_SOURCE_RUN_PRIORITIZED: (
                f"prompt={selected_prompt['nbr_boxes']} boxes + manual優先"
                if selected_prompt else ""
            ),
            BOX_PROMPT_SOURCE_RUN: (
                f"prompt={selected_prompt['nbr_boxes']} boxes" if selected_prompt else ""
            ),
        }[box_prompt_source]
        st.caption(
            f"{prompt_desc} / "
            f"interval={prompt_interval} / "
            f"sweeps={num_sweeps} / iou={iou_threshold:g} {iou_method} "
            f"{iou_label_match} / {track_id_inheritance}"
            + (f" / miss merge iou={miss_merge_iou:g}" if miss_detection_merge else "")
        )
        run_col, cancel_col, status_col = st.columns([1, 1, 3])

        with run_col:
            if st.button("Run Inference", type="primary",
                         disabled=bool(st.session_state.get(JOB_ID)) or manual_missing > 0):
                if not is_available():
                    st.error("推論サーバーに接続できません。")
                else:
                    try:
                        payload = build_tracking_payload(
                            dataset_id, scene_token, dataset["dataroot"],
                            detection_run_id=detection_run_id,
                            box_prompt_source=box_prompt_source,
                            sample_interval=prompt_interval,
                            num_sweeps=int(num_sweeps),
                            iou_threshold=float(iou_threshold),
                            iou_method=iou_method,
                            iou_label_match=iou_label_match,
                            track_id_inheritance=track_id_inheritance,
                            miss_detection_merge=miss_detection_merge,
                            miss_detection_merge_iou_threshold=float(miss_merge_iou),
                            mask_score_threshold=(
                                settings.DEFAULT_TRACKING_MASK_SCORE_THRESHOLD
                            ),
                            stub_delay_sec=settings.TRACKING_STUB_DELAY_SEC,
                        )
                        job = submit_instance_tracking(payload)
                        S.set_selection(JOB_ID, job["job_id"])
                        st.session_state[RESULTS] = {}
                        st.session_state[PARTIAL_SINCE] = 0
                        st.rerun()
                    except (InferenceServerError, ValueError) as exc:
                        st.error(str(exc))

        with cancel_col:
            if st.session_state.get(JOB_ID):
                if st.button("Cancel"):
                    try:
                        cancel_instance_tracking_job(st.session_state[JOB_ID])
                    except InferenceServerError as exc:
                        st.warning(str(exc))

        @st.fragment(run_every=1.0)
        def progress_area() -> None:
            job_id = st.session_state.get(JOB_ID)
            if not job_id:
                done = len(st.session_state[RESULTS])
                if done:
                    st.caption(f"トラッキング結果: {done} フレーム分を保持中")
                return

            try:
                job = get_instance_tracking_job(
                    job_id, since=st.session_state[PARTIAL_SINCE]
                )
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
                # 二重保存の防止（ポーリングは1秒ごとに走る）
                if st.session_state.get(SAVED_JOB_ID) != job_id:
                    st.session_state[SAVED_JOB_ID] = job_id
                    _save_completed_job(job)
                st.session_state.pop(JOB_ID, None)
                if job["status"] == "failed":
                    st.error(job.get("error") or "推論に失敗しました")
                st.rerun()

        with status_col:
            progress_area()

# ------------------------------------------------------------------
# Saved runs
# ------------------------------------------------------------------
with param_col:
    runs = list_tracking_runs(dataset_id, scene_token)
    if runs:
        with st.expander(f"保存済みの推論結果（{len(runs)} 件）", expanded=False):
            current = st.session_state.get(VIEW_RUN_ID)

            def _run_label(run: dict) -> str:
                mark = "★ " if run["id"] == current else ""
                started = run["started_at"].strftime("%m-%d %H:%M:%S")
                refs = (f" / depth参照 {run['nbr_depth_runs']}"
                        if run["nbr_depth_runs"] else "")
                # 方式は表示名が長いので短縮する
                method = ("fwd+bwd"
                          if run["track_id_inheritance"] == TRACK_ID_INHERITANCE_FB
                          else "fwd")
                if run.get("miss_detection_merge"):
                    method += "+miss"
                prompt = {
                    BOX_PROMPT_SOURCE_MANUAL: "  prompt=manual",
                    BOX_PROMPT_SOURCE_RUN_PRIORITIZED: "  prompt=run+manual優先",
                }.get(run.get("box_prompt_source"), "")
                return (f"{mark}{started}  [{run['status']}]  "
                        f"{run['nbr_instances']} inst / {run['num_tracks']} tracks  "
                        f"sweeps={run['num_sweeps']} {method}{prompt}{refs}"
                        # tools/ の調査スクリプトに渡す ID
                        f"  run={run['id']}")

            options = [r["id"] for r in runs]
            labels = {r["id"]: _run_label(r) for r in runs}
            selected_run = st.radio(
                "表示する run", options,
                index=options.index(current) if current in options else 0,
                format_func=lambda rid: labels[rid],
                key="_w_tracking_run_select",
            )
            show_col, delete_col = st.columns(2)
            with show_col:
                if st.button("この run を表示", width="content",
                             disabled=selected_run == current):
                    st.session_state[VIEW_RUN_ID] = selected_run
                    st.session_state[RESULTS] = load_tracking_run_instances(
                        selected_run
                    )
                    st.rerun()
            with delete_col:
                target = next(r for r in runs if r["id"] == selected_run)
                if target["nbr_depth_runs"]:
                    st.warning(
                        f"この run は Depth Estimation {target['nbr_depth_runs']} 件から"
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
# 表示中の run の sample_interval。プロンプトを与えた sample を復元するのに使う
view_run_info = next(
    (r for r in list_tracking_runs(dataset_id, scene_token)
     if r["id"] == st.session_state.get(VIEW_RUN_ID)),
    None,
)
display_interval = (
    view_run_info["sample_interval"] if view_run_info
    else prompt_interval
)
# プロンプトを与えた sample（＝伝播と推論の両方が存在する sample）
interval_sample_indices = get_skipped_sample_indices(len(samples), display_interval)

# 比較表示で何を左右に並べるかは run の方式で決まる。
#   continuous_id             … 区間境界のみ propagated(左) / prompt(右)
#   forward_backward_matching … 全キーフレームで forward(左) / backward(右)
#
# compare_origins は (左に出す origin, 右に出す origin) の順。
# 時間方向と同じ並び（前向き＝左）にすると読み取りやすい
is_fb_run = bool(
    view_run_info
    and view_run_info.get("track_id_inheritance") == TRACK_ID_INHERITANCE_FB
)
compare_origins = (
    (ORIGIN_FORWARD, ORIGIN_BACKWARD) if is_fb_run
    else (ORIGIN_PROPAGATED, ORIGIN_PROMPT)
)
compare_labels = ("Forward", "Backward") if is_fb_run else ("Propagated", "Prompt")

# 比較表示のときは interval 対象の sample しか選べない。
# それ以外の sample には伝播結果しか無く、左右に並べる意味がないため
compare_propagation = S.sticky_value(OPT_COMPARE, False)

with param_col:
    # Detection2D と違い、既定では全 sample を選べる。
    # トラッキングは interval の間の sample にも結果が出るため
    # fb では全キーフレームで比較できるので、選択肢を絞る必要がない
    restrict_to_anchors = compare_propagation and not is_fb_run
    sample_options = (
        interval_sample_indices if restrict_to_anchors
        else list(range(len(samples)))
    ) or [0]
    # NOTE: key を付けずに毎回変わる value= を渡すと、Streamlit が
    # ウィジェットを別物とみなして選択が失われる。
    # key で同一性を固定し、初期値・範囲外の補正は session_state 側で行う
    if (W_SAMPLE not in st.session_state
            or st.session_state[W_SAMPLE] not in sample_options):
        # 比較表示の ON/OFF で選択肢が入れ替わるため、範囲外なら中央へ寄せる
        st.session_state[W_SAMPLE] = sample_options[len(sample_options) // 2]
    selected_sample_idx = st.select_slider(
        "Select Sample", options=sample_options, key=W_SAMPLE,
    )
    if restrict_to_anchors:
        st.caption("比較表示中のため、プロンプトを与えた sample のみ選択できます")

# ------------------------------------------------------------------
# Scene map (map_col)
# ------------------------------------------------------------------
with map_col:
    render_scene_waypoint_view(
        dataset_id, dataset["dataroot"], scene["token"],
        title=scene["name"],
        highlight_index=selected_sample_idx,
        height=320,
        show_sample_info=False,
    )

# ------------------------------------------------------------------
# Instance view
# ------------------------------------------------------------------
st.divider()

view_col, opt_col = st.columns([8, 1])

selected_sample = samples[selected_sample_idx]
results = st.session_state[RESULTS]

# 表示中の run が使ったプロンプト（Prompt 表示モード用）
view_run_id = st.session_state.get(VIEW_RUN_ID)
prompt_boxes_by_frame: dict[str, list[dict]] = {}
if view_run_id:
    run_info = next((r for r in runs if r["id"] == view_run_id), None)
    run_source = (run_info or {}).get("box_prompt_source") or BOX_PROMPT_SOURCE_RUN
    if run_info and run_source == BOX_PROMPT_SOURCE_RUN:
        if run_info.get("detection_2d_params_id"):
            prompt_boxes_by_frame = load_detection_run_boxes(
                run_info["detection_2d_params_id"]
            )
    elif run_info:
        # manual を使った run は、現在の manual から組み直す
        # （run の実行後に manual を編集していれば、その編集が反映される）
        prompt_boxes_by_frame = load_prompt_boxes(
            dataset_id, scene_token,
            box_prompt_source=run_source,
            detection_run_id=run_info.get("detection_2d_params_id"),
            sample_interval=run_info["sample_interval"],
        )

items = []
for sensor in cam_sensors:
    image, frame = get_keyframe_image(
        dataset_id, dataset["dataroot"], selected_sample["token"], sensor["token"]
    )
    token = frame["token"] if frame else None
    all_instances = results.get(token, [])
    # 比較対象を左右に分ける（方式によって由来が違う）
    prompt_instances, propagated_instances = split_by_origin(
        all_instances,
        left_origin=compare_origins[0], right_origin=compare_origins[1],
    )
    items.append({
        "channel": sensor["channel"],
        "image": image,
        # 通常表示は prompt を優先（検出器の出力そのものなので伝播より信頼できる）
        "instances": preferred_instances(all_instances),
        "prompt_instances": prompt_instances,
        "propagated_instances": propagated_instances,
        "prompt_boxes": prompt_boxes_by_frame.get(token, []),
        "pending": token not in results,
    })

# 比較できる sample。
#   continuous_id … prompt と propagated の両方があるのはアンカーのみ
#   fb            … 全キーフレームに forward と backward が入っている
can_compare = is_fb_run or selected_sample_idx in interval_sample_indices

with opt_col:
    # 選択中の sample_token（調査時に DB と突き合わせるため）
    render_sample_token(selected_sample["token"])
    # 前の区間からの伝播マスクと、今回の区間の推論マスクを左右に並べる。
    # 両方が存在するのはプロンプトを与えた sample だけなので、
    # それ以外を選んでいる間は操作できないようにする
    S.init_sticky(W_COMPARE, OPT_COMPARE, False)
    checked = st.checkbox(
        "Compare propagation", key=W_COMPARE, disabled=not can_compare,
        on_change=S.sync_sticky, args=(W_COMPARE, OPT_COMPARE),
        help=(f"{compare_labels[0]}（左）と {compare_labels[1]}（右）を"
              "並べて比較する。"
              + ("forward_backward_matching では全キーフレームで比較できる"
                 if is_fb_run else "プロンプトを与えた sample でのみ有効")),
    )
    # NOTE: 比較できない sample に移ったときに、ウィジェットの key へ
    # False を書き込んで自動解除してはいけない。
    # 書き込みとウィジェット状態が競合し、その後のチェック操作が
    # 反映されなくなる。使う側で can_compare と AND を取れば足りる。
    compare_propagation = checked and can_compare
    if not can_compare:
        st.caption("プロンプトを与えた sample を選ぶと比較できます")

    S.init_sticky(W_BOX, OPT_BOX, BOX_MODE_PROMPT)
    box_mode = st.radio(
        "Show boxes", BOX_MODES, key=W_BOX,
        on_change=S.sync_sticky, args=(W_BOX, OPT_BOX),
    )
    S.init_sticky(W_COLOR, OPT_COLOR, COLOR_MODE_LABEL)
    color_mode = st.radio(
        "Color", COLOR_MODES, key=W_COLOR,
        on_change=S.sync_sticky, args=(W_COLOR, OPT_COLOR),
    )
    S.init_sticky(W_TEXT, OPT_TEXT, TEXT_MODE_TRACK)
    text_mode = st.radio(
        "Instance text", INSTANCE_TEXT_MODES, key=W_TEXT,
        on_change=S.sync_sticky, args=(W_TEXT, OPT_TEXT),
    )

    # 凡例は Color の選択に合わせて、ラベル別か Track ID 別かが切り替わる。
    # キーの体系が変わるのでチェック状態も別管理にする（key_prefix を分ける）
    # 凡例は実際に描くインスタンスから作る。
    # 比較表示では左右の両方を対象にする
    legend_items = (
        [{**item, "instances": (item["prompt_instances"]
                                + item["propagated_instances"])}
         for item in items]
        if compare_propagation else items
    )
    keys, counts = legend_entries(legend_items, color_mode)
    if keys:
        enabled_keys = render_label_legend(
            keys,
            counts=counts,
            key_prefix=(
                "tracking_legend_track" if color_mode == COLOR_MODE_TRACK
                else "tracking_legend_label"
            ),
            color_fn=(
                color_for_track if color_mode == COLOR_MODE_TRACK
                else color_for_label
            ),
            header=("Track IDs" if color_mode == COLOR_MODE_TRACK else "Labels"),
        )
    else:
        enabled_keys = None
        st.caption("このサンプルには表示できるインスタンスがありません")

with view_col:
    if compare_propagation:
        render_instance_comparison_grid(
            items,
            color_mode=color_mode,
            box_mode=box_mode,
            text_mode=text_mode,
            enabled_keys=enabled_keys,
            left_label=compare_labels[0],
            right_label=compare_labels[1],
            # fb では Forward（左）が、そのフレームのプロンプトから
            # 伝播してきたマスク。枠はそちらへ描く
            prompt_side="left" if is_fb_run else "right",
        )
    else:
        render_instance_grid(
            items,
            columns=2,
            color_mode=color_mode,
            box_mode=box_mode,
            text_mode=text_mode,
            enabled_keys=enabled_keys,
        )

S.render_selection_sidebar(dataset_name=dataset["name"], scene_name=scene["name"])
