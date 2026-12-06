"""Detection2D ページの manual 編集モード.

通常画面の代わりにページ全体へ描く。DB への反映はボタン単位で即時に行う
（Save BBox / Delete BBox / Mark Reviewed / Mark All Samples Reviewed / Fill / Delete Scene Boxes）。

ボックス編集中は、フレームを移動する操作（スライダー・カメラ切り替え等）を無効にする。
Streamlit ではスライダーを動かした時点で再実行が走り、移動前に止められないため、
「未保存の編集があるまま移動する」こと自体をできなくして警告の代わりにしている。
"""
from __future__ import annotations

import base64
import io
from typing import Any

import streamlit as st
from streamlit.errors import StreamlitAPIException

from app.core.config import get_settings
from app.models.ann_intermediate import (
    MANUAL_STATUS_AUTO_ANNOTATED,
    MANUAL_STATUS_REVIEWED,
    MANUAL_STATUSES_CONFIRMED,
    RUN_STATUS_SUCCEEDED,
)
from app.services import detection2d_manual_service as manual_svc
from app.services.frame_image import get_keyframe_image
from app.services.label_service import all_labels
from app.streamlit import state as S
from app.streamlit.components.bbox_editor import (
    MODE_EDIT,
    MODE_SELECT,
    bbox_editor,
)
from app.streamlit.components.det2d_viewer import (
    color_for,
    draw_boxes,
    render_color_legend,
)
from app.streamlit.data_access import (
    clear_caches,
    list_detection_runs,
    list_frames_by_scene,
)

# 正規キー（ウィジェットが描画されない実行でも値を残す）
OPT_SAMPLE = "det2d_manual_sample_idx"
OPT_SHOW_ALL = "det2d_manual_show_all"
OPT_CAMERA = "det2d_manual_camera"
OPT_ADD_LABEL = "det2d_manual_add_label"
NONCE = "det2d_manual_nonce"
# ウィジェットキー
W_SAMPLE = "_w_det2d_manual_sample"
W_SHOW_ALL = "_w_det2d_manual_show_all"
W_CAMERA = "_w_det2d_manual_camera"
W_ADD_LABEL = "_w_det2d_manual_add_label"
W_FILL_RUN = "_w_det2d_manual_fill_run"
W_FILL_REPLACE = "_w_det2d_manual_fill_replace"
EDITOR_KEY = "det2d_manual_editor"


# ── 状態の小道具 ──────────────────────────────────────────────────────────────

def _edit() -> dict[str, Any] | None:
    return st.session_state.get(S.DET2D_MANUAL_EDIT)


def _next_nonce() -> int:
    st.session_state[NONCE] = st.session_state.get(NONCE, 0) + 1
    return st.session_state[NONCE]


def _sticky_choice(widget_key: str, canonical_key: str, options: list, default: Any) -> None:
    """選択肢が変わるウィジェットの値を、正規キーから復元する.

    Fill や削除で選択肢が変わり、保持していた値が無くなった場合は default に戻す。
    """
    value = st.session_state.get(canonical_key, default)
    if value not in options:
        value = default
    st.session_state[canonical_key] = value
    if st.session_state.get(widget_key) not in options:
        st.session_state[widget_key] = value


def _sync(widget_key: str, canonical_key: str) -> None:
    st.session_state[canonical_key] = st.session_state[widget_key]


def _result_value(result: Any, name: str) -> Any:
    """ComponentResult から値を取り出す（未設定なら None）."""
    try:
        return result[name]
    except (KeyError, TypeError):
        return getattr(result, name, None)


def _rerun_fragment() -> None:
    """フラグメントだけを再実行する.

    scope="fragment" はフラグメント自身の再実行中しか使えない
    （ページ全体の実行中に押されたボタンからは呼べない）ため、その場合は全体を再実行する。
    """
    try:
        st.rerun(scope="fragment")
    except StreamlitAPIException:
        st.rerun()


def exit_manual_mode() -> None:
    """通常画面に戻る. 表示中の結果は捨てて、manual を優先して読み直させる."""
    for key in (S.DET2D_MANUAL_MODE, S.DET2D_MANUAL_EDIT, S.DET2D_MANUAL_SELECTED,
                S.DET2D_RESULTS, S.DET2D_VIEW_RUN_ID):
        st.session_state.pop(key, None)
    clear_caches()


# ── 画像 ──────────────────────────────────────────────────────────────────────

@st.cache_data(max_entries=64, show_spinner=False)
def _image_data(
    dataset_id: str, dataroot: str, sample_token: str, sensor_token: str
) -> tuple[str | None, int, int, str | None]:
    """編集コンポーネントに渡す画像（data URL）とサイズ、sample_data_token."""
    image, frame = get_keyframe_image(dataset_id, dataroot, sample_token, sensor_token)
    if image is None:
        width = (frame or {}).get("width") or 1600
        height = (frame or {}).get("height") or 900
        return None, width, height, (frame or {}).get("token")
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return url, image.width, image.height, frame["token"]


def _status_icon(frame: dict[str, Any] | None) -> str:
    if frame is None:
        return "—"
    return "✅" if frame["status"] in MANUAL_STATUSES_CONFIRMED else "⬜"


def _with_colors(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**b, "color": color_for(b["label"])} for b in boxes]


def _count_labels(boxes: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for b in boxes:
        counts[b["label"]] = counts.get(b["label"], 0) + 1
    return counts


def _legend(boxes: list[dict[str, Any]]) -> None:
    counts = _count_labels(boxes)
    st.markdown("**Labels**")
    render_color_legend([l for l in all_labels() if l in counts]
                        + sorted(l for l in counts if l not in all_labels()), counts)


# ── ダイアログ ────────────────────────────────────────────────────────────────

@st.dialog("Delete Scene Boxes")
def _confirm_delete_scene(dataset_id: str, scene_token: str) -> None:
    st.write("シーン内の全てのmanualボックスを削除します。この操作は取り消しできません")
    n_tracking = manual_svc.count_tracking_runs_using_manual(dataset_id, scene_token)
    if n_tracking:
        st.warning(
            f"manual ボックスは Instance Tracking {n_tracking} 件の入力に使われています"
            "（削除後はその結果を再現できなくなります）"
        )
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("OK", type="primary", width="stretch"):
        manual_svc.delete_scene(dataset_id, scene_token)
        exit_manual_mode()
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


@st.dialog("Delete BBox")
def _confirm_delete_box(box_id: str, label: str) -> None:
    st.write(f"選択中のボックス（{label}）を削除します。")
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("Delete", type="primary", width="stretch"):
        manual_svc.delete_box(box_id)
        st.session_state.pop(S.DET2D_MANUAL_SELECTED, None)
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


@st.dialog("Mark All Samples Reviewed")
def _confirm_mark_all(channel: str, tokens: list[str]) -> None:
    st.write(
        f"{channel} の auto-annotated のフレーム {len(tokens)} 件を、すべて reviewed にします。"
    )
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("OK", type="primary", width="stretch"):
        manual_svc.mark_frames_reviewed(tokens)
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


# ── 上部（Fill / Delete / Exit・サンプル選択）──────────────────────────────

def _render_fill(dataset_id: str, scene_token: str, disabled: bool) -> None:
    runs = [r for r in list_detection_runs(dataset_id, scene_token)
            if r["status"] == RUN_STATUS_SUCCEEDED]
    with st.expander("Fill From Run", expanded=False):
        if not runs:
            st.caption("取り込める（成功した）run がありません")
            return
        labels = {
            r["id"]: (f"{r['started_at'].strftime('%m-%d %H:%M:%S')}  "
                      f"{r['nbr_boxes']} boxes  interval={r['sample_interval']}  run={r['id']}")
            for r in runs
        }
        run_id = st.radio(
            "取り込む run", list(labels), format_func=lambda rid: labels[rid],
            key=W_FILL_RUN, disabled=disabled,
        )
        replace = st.checkbox(
            "auto-annotatedのフレームも置き換える", key=W_FILL_REPLACE, disabled=disabled,
            help="reviewed / approved のフレームは置き換えません",
        )
        plan = manual_svc.plan_fill(dataset_id, scene_token, run_id, replace_auto=replace)
        n_frames = plan["add_frames"] + plan["replace_frames"]
        text = f"追加: {plan['add_frames']} フレーム（{plan['add_boxes']} ボックス）"
        if replace:
            text += f" / 置き換え: {plan['replace_frames']} フレーム（{plan['replace_boxes']} ボックス）"
        st.caption(text)
        if st.button("Fill", type="primary", disabled=disabled or n_frames == 0):
            result = manual_svc.fill_from_run(dataset_id, scene_token, run_id, replace_auto=replace)
            st.toast(f"{result['frames']} フレーム（{result['boxes']} ボックス）を取り込みました")
            st.rerun()


# ── 全カメラ表示 ──────────────────────────────────────────────────────────────

def _render_all_cameras(ctx: dict[str, Any], sample: dict[str, Any]) -> None:
    settings = get_settings()
    sensors = {s["channel"]: s for s in ctx["cam_sensors"]}
    view_col, opt_col = st.columns([7, 1])
    shown: list[dict[str, Any]] = []
    with view_col:
        for row in settings.MANUAL_CAM_GRID_ORDER:
            cols = st.columns(len(row))
            for col, channel in zip(cols, row):
                sensor = sensors.get(channel)
                if sensor is None:
                    continue
                image, frame = get_keyframe_image(
                    ctx["dataset_id"], ctx["dataroot"], sample["token"], sensor["token"]
                )
                token = frame["token"] if frame else None
                mframe = ctx["frames_by_token"].get(token)
                boxes = ctx["boxes"].get(token, [])
                shown.extend(boxes)
                with col:
                    caption = f"{_status_icon(mframe)} {channel}"
                    if image is None:
                        st.caption(f"{caption}（画像がありません）")
                    else:
                        st.image(draw_boxes(image, boxes), caption=caption, width="stretch")
    with opt_col:
        _legend(shown)


# ── 1 カメラの編集 ────────────────────────────────────────────────────────────

def _start_edit(sample_data_token: str, box_id: str | None, box: dict[str, Any],
                allow_redraw: bool) -> None:
    st.session_state[S.DET2D_MANUAL_EDIT] = {
        "sample_data_token": sample_data_token,
        "box_id": box_id,
        "box": {k: box[k] for k in ("xmin", "ymin", "xmax", "ymax", "label")},
        "nonce": _next_nonce(),
        "allow_redraw": allow_redraw,
    }


def _finish_edit(edit: dict[str, Any], geom: dict[str, Any], label: str) -> None:
    """編集中のボックスを DB に保存して編集を抜ける（既存なら Update、新規なら Create）."""
    box = {k: int(geom[k]) for k in ("xmin", "ymin", "xmax", "ymax")}
    box["label"] = label
    if box["xmax"] <= box["xmin"] or box["ymax"] <= box["ymin"]:
        st.error("ボックスの大きさが 0 です")
        return
    if edit["box_id"]:
        if not manual_svc.update_box(edit["box_id"], box):
            st.error("ボックスが見つかりません（削除された可能性があります）")
            return
        st.session_state[S.DET2D_MANUAL_SELECTED] = edit["box_id"]
    else:
        st.session_state[S.DET2D_MANUAL_SELECTED] = manual_svc.create_box(
            edit["sample_data_token"], box
        )
    st.session_state.pop(S.DET2D_MANUAL_EDIT, None)
    st.rerun()


def _cancel_edit() -> None:
    st.session_state.pop(S.DET2D_MANUAL_EDIT, None)
    st.rerun()


@st.fragment
def _render_single_camera(ctx: dict[str, Any], sample: dict[str, Any]) -> None:
    """1 カメラの編集画面. ボックスの選択はこのフラグメントの中だけで再実行する."""
    dataset_id, scene_token = ctx["dataset_id"], ctx["scene_token"]
    labels = all_labels()
    edit = _edit()
    in_edit = edit is not None

    # フラグメントの再実行でも最新を読む（選択・保存のたびに DB を正とする）
    frames_by_token = {f["sample_data_token"]: f for f in manual_svc.list_frames(dataset_id, scene_token)}
    channels = [s["channel"] for s in ctx["cam_sensors"]]
    sensor_of = {s["channel"]: s for s in ctx["cam_sensors"]}
    token_of = {
        f["channel"]: f["token"] for f in ctx["key_frames"]
        if f["sample_token"] == sample["token"]
    }

    view_col, opt_col = st.columns([7, 1])
    with view_col:
        _sticky_choice(W_CAMERA, OPT_CAMERA, channels, channels[0] if channels else None)
        channel = st.radio(
            "Camera", channels, key=W_CAMERA, horizontal=True, disabled=in_edit,
            format_func=lambda ch: f"{_status_icon(frames_by_token.get(token_of.get(ch)))} {ch}",
            on_change=_sync, args=(W_CAMERA, OPT_CAMERA),
            label_visibility="collapsed",
        )
        sensor = sensor_of[channel]
        image_url, width, height, token = _image_data(
            dataset_id, ctx["dataroot"], sample["token"], sensor["token"]
        )
        mframe = frames_by_token.get(token)
        boxes = manual_svc.load_boxes(dataset_id, scene_token).get(token, []) if mframe else []
        box_by_id = {b["id"]: b for b in boxes}

        selected_id = st.session_state.get(S.DET2D_MANUAL_SELECTED)
        if selected_id not in box_by_id:
            selected_id = None
        # 別フレームの編集が残っていたら（通常は起きない）破棄する
        if in_edit and edit["sample_data_token"] != token:
            st.session_state.pop(S.DET2D_MANUAL_EDIT, None)
            edit, in_edit = None, False

        edit_label_key = f"_w_det2d_manual_edit_label_{edit['nonce']}" if in_edit else None
        edit_box = None
        if in_edit:
            label = st.session_state.get(edit_label_key, edit["box"]["label"])
            edit_box = {**edit["box"], "label": label, "color": color_for(label)}

        # 選択中カメラで、まだ確認していない（auto-annotated の）フレーム
        camera_auto_tokens = [
            f["token"] for f in ctx["key_frames"]
            if f["channel"] == channel
            and frames_by_token.get(f["token"], {}).get("status") == MANUAL_STATUS_AUTO_ANNOTATED
        ]
        st.caption(
            f"{channel}  /  status: {mframe['status'] if mframe else 'manual フレームなし'}"
            f"  /  {len(boxes)} boxes"
        )
        result = bbox_editor(
            key=EDITOR_KEY,
            image_url=image_url,
            image_key=token or f"{sample['token']}:{channel}",
            width=width, height=height,
            boxes=_with_colors(boxes),
            mode=MODE_EDIT if in_edit else MODE_SELECT,
            selected_id=selected_id,
            edit_box=edit_box,
            edit_id=edit["box_id"] if in_edit else None,
            nonce=edit["nonce"] if in_edit else None,
            allow_redraw=bool(in_edit and edit.get("allow_redraw")),
        )

    # ── コンポーネントからの値 ──
    selected = _result_value(result, "select")
    if selected is not None and not in_edit:
        new_id = selected or None
        if new_id != selected_id:
            st.session_state[S.DET2D_MANUAL_SELECTED] = new_id
            _rerun_fragment()

    geom = edit["box"] if in_edit else None
    if in_edit:
        state_box = _result_value(result, "edit_box")
        if isinstance(state_box, dict) and state_box.get("nonce") == edit["nonce"]:
            geom = state_box
        action = _result_value(result, "action")
        if isinstance(action, dict) and action.get("nonce") == edit["nonce"]:
            if action.get("type") == "save":
                _finish_edit(edit, action.get("box") or geom, edit_box["label"])
            elif action.get("type") == "cancel":
                _cancel_edit()

    # ── 操作 ──
    with opt_col:
        if not in_edit:
            if st.button("Mark All Samples Reviewed", width="stretch",
                         disabled=not camera_auto_tokens,
                         help=f"{channel} の全 Sample の auto-annotated フレームを reviewed にする"):
                _confirm_mark_all(channel, camera_auto_tokens)
        if mframe is None:
            # 隠れている間はウィジェットキーを消す（再表示で正規キーから入れ直す）
            st.session_state.pop(W_ADD_LABEL, None)
            st.info("このカメラ画像には manual フレームがありません（Fill From Run で取り込めます）")
            return

        if not in_edit:
            if mframe["status"] in MANUAL_STATUSES_CONFIRMED:
                if st.button("Unmark Reviewed", width="stretch",
                             help="status を auto-annotated に戻す"):
                    manual_svc.set_frame_status(token, MANUAL_STATUS_AUTO_ANNOTATED)
                    _rerun_fragment()
            else:
                if st.button("Mark Reviewed", type="primary", width="stretch",
                             help="このカメラ画像のボックスを確認済みにする"):
                    manual_svc.set_frame_status(token, MANUAL_STATUS_REVIEWED)
                    _rerun_fragment()

            st.divider()
            if st.button("Edit BBox", width="stretch", disabled=selected_id is None):
                _start_edit(token, selected_id, box_by_id[selected_id], allow_redraw=False)
                st.rerun()
            if st.button("Delete BBox", width="stretch", disabled=selected_id is None):
                _confirm_delete_box(selected_id, box_by_id[selected_id]["label"])
            _sticky_choice(W_ADD_LABEL, OPT_ADD_LABEL, labels, labels[0])
            add_label = st.session_state[OPT_ADD_LABEL]
            if st.button("Add BBox", width="stretch"):
                _start_edit(token, None, manual_svc.default_box(add_label, width, height),
                            allow_redraw=True)
                st.rerun()
            st.radio("Label", labels, key=W_ADD_LABEL,
                     help="Add BBox で挿入するボックスのラベル",
                     on_change=_sync, args=(W_ADD_LABEL, OPT_ADD_LABEL))
            st.divider()
            _legend(boxes)
        else:
            # 編集中は Add 用の Label が隠れるので、ウィジェットキーを消しておく。
            # 残すと再表示時にフロントが先頭の選択肢を表示・送信してしまう
            st.session_state.pop(W_ADD_LABEL, None)
            st.markdown("**編集中**" + ("（新規）" if not edit["box_id"] else ""))
            st.radio("Label", labels, key=edit_label_key,
                     index=labels.index(edit["box"]["label"]) if edit["box"]["label"] in labels else 0)
            if st.button("Save BBox", type="primary", width="stretch"):
                _finish_edit(edit, geom, st.session_state[edit_label_key])
            if st.button("Cancel Edit", width="stretch"):
                _cancel_edit()
            st.caption(
                "内側ドラッグ: 移動 / ハンドル: リサイズ"
                + (" / 何もない場所をドラッグ: 描き直し" if edit.get("allow_redraw") else "")
                + " / 矢印キー: 1px（Shift: 10px）/ Enter: 保存 / Esc: キャンセル"
                " / ホイール: ズーム / 右ドラッグ: パン"
            )


# ── 入口 ──────────────────────────────────────────────────────────────────────

def render_manual_mode(
    dataset_id: str,
    scene_token: str,
    dataset: dict[str, Any],
    scene: dict[str, Any],
    samples: list[dict[str, Any]],
    cam_sensors: list[dict[str, Any]],
) -> None:
    """manual 編集モードの画面全体を描く."""
    in_edit = _edit() is not None

    st.markdown(":orange-background[**✏️ manual編集モード**]")
    if in_edit:
        st.warning("ボックスを編集中です。Save BBox か Cancel Edit を押すまで、"
                   "フレームの移動やシーン単位の操作はできません。")

    fill_col, delete_col, exit_col = st.columns([6, 1.5, 1.5])
    with fill_col:
        _render_fill(dataset_id, scene_token, disabled=in_edit)
    with delete_col:
        if st.button("Delete Scene Boxes", width="stretch", disabled=in_edit):
            _confirm_delete_scene(dataset_id, scene_token)
    with exit_col:
        if st.button("Exit Manual Edit", width="stretch", disabled=in_edit):
            exit_manual_mode()
            st.rerun()

    frames = manual_svc.list_frames(dataset_id, scene_token)
    if not frames:
        st.info("このシーンには manual フレームがありません。"
                "Fill From Run で run から取り込むか、Exit Manual Edit で戻ってください。")
        return

    key_frames = [f for f in list_frames_by_scene(dataset_id, scene_token)
                  if f["modality"] == "camera"]
    sample_idx_of = {s["token"]: i for i, s in enumerate(samples)}
    frame_sample = {f["token"]: f["sample_token"] for f in key_frames}
    sample_options = sorted({
        sample_idx_of[frame_sample[f["sample_data_token"]]]
        for f in frames if f["sample_data_token"] in frame_sample
    })

    slider_col, show_all_col, progress_col = st.columns([6, 1.5, 1.5])
    with slider_col:
        _sticky_choice(W_SAMPLE, OPT_SAMPLE, sample_options,
                       sample_options[len(sample_options) // 2])
        if len(sample_options) > 1:
            sample_idx = st.select_slider(
                "Select Sample", options=sample_options, key=W_SAMPLE, disabled=in_edit,
                on_change=_sync, args=(W_SAMPLE, OPT_SAMPLE),
            )
        else:
            sample_idx = sample_options[0]
            st.caption(f"Sample {sample_idx}")
    with show_all_col:
        st.session_state.setdefault(W_SHOW_ALL, st.session_state.get(OPT_SHOW_ALL, False))
        show_all = st.checkbox(
            "Show All Cameras", key=W_SHOW_ALL, disabled=in_edit,
            on_change=_sync, args=(W_SHOW_ALL, OPT_SHOW_ALL),
        )
    with progress_col:
        n_confirmed = sum(1 for f in frames if f["status"] in MANUAL_STATUSES_CONFIRMED)
        st.metric("Reviewed", f"{n_confirmed} / {len(frames)}")

    ctx = {
        "dataset_id": dataset_id,
        "scene_token": scene_token,
        "dataroot": dataset["dataroot"],
        "cam_sensors": cam_sensors,
        "key_frames": key_frames,
    }
    sample = samples[sample_idx]
    if show_all:
        ctx["frames_by_token"] = {f["sample_data_token"]: f for f in frames}
        ctx["boxes"] = manual_svc.load_boxes(dataset_id, scene_token)
        _render_all_cameras(ctx, sample)
    else:
        _render_single_camera(ctx, sample)
