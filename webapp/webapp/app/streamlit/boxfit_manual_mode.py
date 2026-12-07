"""Depth Boxfitting ページの manual 編集モード.

通常画面の代わりにページ全体へ描く。DB への反映はボタン単位で即時に行う
（Save BBox / Delete BBox / Delete Track / Add to Prev / Add to Next / Mark Reviewed /
Mark Scene Reviewed / Delete Scene Boxes）。
画面は左 1/4・中央 1/2・右 1/4 の 3 列 × 3 段で、中央の BEV を 6 カメラが
実際の向きの位置で囲む（左右の列の上段・下段は操作用）。ボックスはすべて manual のボックス
（トラックは manual_track_id）で、点群は引き継ぎ元の run の保存値を表示する。

ボックスはカメラ画像（投影した多角形）でも BEV（矩形）でもクリックで選べ、選択は全ビューで共有する。
編集中は Save BBox / Save to All Frames / Cancel Edit を押すまで、sample の移動やシーン単位の操作を無効にする
（Streamlit ではスライダーを動かした時点で再実行が走り、移動前に止められないため）。
"""
from __future__ import annotations

import base64
import io
import math
from collections import defaultdict
from typing import Any

import numpy as np
import streamlit as st

from app.core.config import get_settings
from app.models.ann_intermediate import (
    MANUAL_STATUS_AUTO_ANNOTATED,
    MANUAL_STATUS_REVIEWED,
    MANUAL_STATUSES_CONFIRMED,
)
from app.services import depth_boxfitting_manual_service as manual_svc
from app.services.frame_image import get_keyframe_image
from app.services.inference_client import InferenceServerError
from app.services.geometry.detection import BOX_EDGES
from app.services.gt_bev import rebase_boxes_to_ego
from app.services.label_service import all_labels
from app.streamlit import state as S
from app.streamlit.components.bev_box_editor import MODE_EDIT as BEV_MODE_EDIT
from app.streamlit.components.bev_box_editor import MODE_SELECT as BEV_MODE_SELECT
from app.streamlit.components.bev_box_editor import bev_box_editor
from app.streamlit.components.box3d_viewer import (
    COLOR_MODE_GLOBAL,
    TEXT_MODE_GLOBAL,
    box_corner_in_fov,
    project_box_to_image,
)
from app.streamlit.components.cam_box_picker import MODE_SELECT as CAM_MODE_SELECT
from app.streamlit.components.cam_box_picker import MODE_VIEW as CAM_MODE_VIEW
from app.streamlit.components.cam_box_picker import cam_box_picker
from app.streamlit.components.det2d_viewer import color_for as color_for_label
from app.streamlit.components.det2d_viewer import (
    enabled_legend_labels,
    forget_legend_widgets,
    render_label_legend,
)
from app.streamlit.components.instance_tracking_viewer import (
    COLOR_MODE_LABEL,
    TEXT_MODE_LABEL,
    color_for_track,
)
from app.streamlit.components.pointcloud_viewer import group_instance_points
from app.streamlit.data_access import (
    clear_caches,
    list_frames_by_scene,
    load_box_fittings,
)
from common.point_ops import downsample_to_max

# Instance Color / Instance Text の選択肢（Global Track は manual_track_id）
COLOR_MODES = (COLOR_MODE_LABEL, COLOR_MODE_GLOBAL)
TEXT_MODES = (TEXT_MODE_LABEL, TEXT_MODE_GLOBAL)
# 引き継ぎ元の run で、manual のどのボックスにも対応しない点群の凡例キー
UNASSIGNED_KEY = "-"
# カメラの配置（BEV は x=前方が右、y=左方が上なので、それを囲むように並べる）
CAM_TOP_ROW = ("CAM_BACK_LEFT", "CAM_FRONT_LEFT")
CAM_BOTTOM_ROW = ("CAM_BACK_RIGHT", "CAM_FRONT_RIGHT")
CAM_LEFT = "CAM_BACK"
CAM_RIGHT = "CAM_FRONT"
# BEV へ送る点数の上限（再実行のたびに送るので、表示に要る程度に抑える）
BEV_MAX_POINTS = 20_000
# カメラ画像を送るときの最大幅 [px]（1/4〜1/8 幅の列に出すので元解像度は要らない）
CAM_IMAGE_MAX_WIDTH = 960
# 新規ボックス（Add BBox）の描画用 id
NEW_BOX_ID = "__new__"

# 正規キー（ウィジェットが描画されない実行でも値を残す）
OPT_SAMPLE = "boxfit_manual_sample_idx"
OPT_COLOR = "boxfit_manual_color"
OPT_TEXT = "boxfit_manual_text"
OPT_DEPTH = "boxfit_manual_depth_instances"
OPT_ADD_LABEL = "boxfit_manual_add_label"
NONCE = "boxfit_manual_nonce"
LEGEND_PREFIX = "boxfit_manual_legend"
# ウィジェットキー
W_SAMPLE = "_w_boxfit_manual_sample"
W_COLOR = "_w_boxfit_manual_color"
W_TEXT = "_w_boxfit_manual_text"
W_DEPTH = "_w_boxfit_manual_depth_instances"
W_ADD_LABEL = "_w_boxfit_manual_add_label"
# 編集用 number_input（編集ごとに nonce を付けて作り直す）
EDIT_FIELDS = ("x", "y", "l", "w", "yaw", "bottom", "height")
BEV_KEY = "boxfit_manual_bev"
# 寸法の number_input の下限 [m]
MIN_SIZE_M = 0.05


# ── 状態の小道具 ──────────────────────────────────────────────────────────────

def _edit() -> dict[str, Any] | None:
    return st.session_state.get(S.BOXFIT_MANUAL_EDIT)


def _next_nonce() -> int:
    st.session_state[NONCE] = st.session_state.get(NONCE, 0) + 1
    return st.session_state[NONCE]


def _sticky_choice(widget_key: str, canonical_key: str, options: list, default: Any) -> None:
    """選択肢が変わるウィジェットの値を、正規キーから復元する."""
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


def exit_manual_mode() -> None:
    """通常画面に戻る."""
    for key in (S.BOXFIT_MANUAL_MODE, S.BOXFIT_MANUAL_EDIT, S.BOXFIT_MANUAL_SELECTED,
                S.BOXFIT_MANUAL_MERGE):
        st.session_state.pop(key, None)
    clear_caches()


def _status_icon(status: str | None) -> str:
    if status is None:
        return "—"
    return "✅" if status in MANUAL_STATUSES_CONFIRMED else "⬜"


def _color(box: dict[str, Any], color_mode: str) -> str:
    if color_mode == COLOR_MODE_GLOBAL:
        return color_for_track(str(box["manual_track_id"]))
    return color_for_label(str(box["label"]))


def _text(box: dict[str, Any], text_mode: str) -> str:
    if text_mode == TEXT_MODE_GLOBAL:
        return str(box["manual_track_id"])
    return str(box["label"])


def _wrap_deg(deg: float) -> float:
    """角度を (-180, 180] に収める."""
    deg = math.fmod(deg + 180.0, 360.0)
    if deg <= 0:
        deg += 360.0
    return round(deg - 180.0, 1)


# ── 編集状態 ──────────────────────────────────────────────────────────────────

def _edit_key(nonce: int, field: str) -> str:
    return f"_w_boxfit_manual_edit_{field}_{nonce}"


def _start_edit(sample_token: str, box_id: str | None, box: dict[str, Any]) -> None:
    """編集を始める. number_input の初期値は box（基準 ego 座標）から作る."""
    nonce = _next_nonce()
    width, length, height = (float(v) for v in box["size_wlh"])
    cx, cy, cz = (float(v) for v in box["center_ego"])
    initial = {
        "x": round(cx, 2), "y": round(cy, 2),
        "l": max(MIN_SIZE_M, round(length, 2)), "w": max(MIN_SIZE_M, round(width, 2)),
        "yaw": _wrap_deg(math.degrees(float(box.get("yaw_ego") or 0.0))),
        "bottom": round(cz - height / 2.0, 2), "height": max(MIN_SIZE_M, round(height, 2)),
    }
    for field, value in initial.items():
        st.session_state[_edit_key(nonce, field)] = value
    st.session_state[_edit_key(nonce, "label")] = box["label"]
    st.session_state[S.BOXFIT_MANUAL_EDIT] = {
        "sample_token": sample_token,
        "box_id": box_id,
        "manual_track_id": box.get("manual_track_id"),
        "label": box["label"],
        "nonce": nonce,
    }


def _edit_geometry(edit: dict[str, Any]) -> dict[str, Any]:
    """number_input の値から、編集中のボックス（基準 ego 座標）を組み立てる."""
    v = {f: float(st.session_state[_edit_key(edit["nonce"], f)]) for f in EDIT_FIELDS}
    return {
        "center_ego": [v["x"], v["y"], v["bottom"] + v["height"] / 2.0],
        "size_wlh": [v["w"], v["l"], v["height"]],
        "yaw_ego": math.radians(v["yaw"]),
    }


def _edit_label(edit: dict[str, Any]) -> str:
    return st.session_state.get(_edit_key(edit["nonce"], "label"), edit["label"])


def _clear_edit(edit: dict[str, Any]) -> None:
    for field in (*EDIT_FIELDS, "label"):
        st.session_state.pop(_edit_key(edit["nonce"], field), None)
    st.session_state.pop(S.BOXFIT_MANUAL_EDIT, None)


def _finish_edit(dataset_id: str, scene_token: str, edit: dict[str, Any]) -> None:
    """編集中のボックスを保存して編集を抜ける（既存なら Update、新規なら Create）."""
    try:
        result = manual_svc.save_box(
            dataset_id, scene_token, edit["sample_token"], edit["box_id"],
            _edit_geometry(edit), _edit_label(edit),
        )
    except ValueError as e:
        st.error(str(e))
        return
    st.session_state[S.BOXFIT_MANUAL_SELECTED] = result["box_id"]
    _clear_edit(edit)
    notes = []
    if result["num_resized"]:
        notes.append(f"同じトラックの {result['num_resized']} 個の寸法")
    if result["num_relabeled"]:
        notes.append(f"{result['num_relabeled']} 個のラベル")
    st.toast("保存しました" + (f"（{' / '.join(notes)}も更新）" if notes else ""))
    st.rerun()


def _add_to_adjacent(
    dataset_id: str, scene_token: str, selected: dict[str, Any], direction: str,
    sample_idx_of: dict[str, int],
) -> None:
    """Add to Prev / Add to Next: 箱を足し、その Sample へ移って足した箱を選択する."""
    try:
        result = manual_svc.add_to_adjacent(dataset_id, scene_token, selected["id"], direction)
    except ValueError as e:
        st.error(str(e))
        return
    st.session_state[S.BOXFIT_MANUAL_SELECTED] = result["box_id"]
    # スライダは描画済みなので、正規キーを書き換えてウィジェットキーを消す（次の実行で正規キーから復元）
    st.session_state[OPT_SAMPLE] = sample_idx_of[result["sample_token"]]
    st.session_state.pop(W_SAMPLE, None)
    how = {"interpolate": "前後のボックスから補間", "extrapolate": "位置を外挿",
           "copy": "同じ位置"}[result["method"]]
    st.toast(f"{'直前' if direction == manual_svc.ADJACENT_PREV else '直後'}の Sample に"
             f"ボックスを挿入しました（{how}）")
    st.rerun()


def _on_bev_edit() -> None:
    """BEV でドラッグを離したとき（再実行の前）に、その値を number_input へ書き込む.

    number_input は BEV より先に描くため、BEV の戻り値を見てからでは書き換えられない
    （描いた後のウィジェットのキーは変更できない）。コールバックなら再実行の前に走るので、
    この実行の全ビュー（カメラ画像・BEV・number_input）が同じ値で描かれる。
    """
    edit = _edit()
    try:
        value = st.session_state[BEV_KEY]["edit"]
    except (KeyError, TypeError):
        return
    if edit is None or not isinstance(value, dict) or value.get("nonce") != edit["nonce"]:
        return  # 終わった編集の値（キャンセル・保存の直後に届いたもの）は捨てる
    try:
        new = {
            "x": round(float(value["cx"]), 2), "y": round(float(value["cy"]), 2),
            "l": max(MIN_SIZE_M, round(float(value["l"]), 2)),
            "w": max(MIN_SIZE_M, round(float(value["w"]), 2)),
            "yaw": _wrap_deg(math.degrees(float(value["yaw"]))),
        }
    except (KeyError, TypeError, ValueError):
        return
    for field, v in new.items():
        st.session_state[_edit_key(edit["nonce"], field)] = v


def _cancel_edit(edit: dict[str, Any]) -> None:
    _clear_edit(edit)
    st.rerun()


# ── ダイアログ ────────────────────────────────────────────────────────────────

@st.dialog("Delete Scene Boxes")
def _confirm_delete_scene(dataset_id: str, scene_token: str) -> None:
    st.write("シーン内の全てのmanualボックスを削除します。この操作は取り消しできません")
    st.caption("source='manual' の 3D アノテーションも削除します（自動の run は残ります）")
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("OK", type="primary", width="stretch"):
        manual_svc.delete_scene(dataset_id, scene_token)
        exit_manual_mode()
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


@st.dialog("Mark Scene Reviewed")
def _confirm_mark_scene(dataset_id: str, scene_token: str, n_auto: int) -> None:
    st.write(f"このシーンの auto-annotated の Sample {n_auto} 件を、すべて reviewed にします。")
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("OK", type="primary", width="stretch"):
        manual_svc.mark_scene_reviewed(dataset_id, scene_token)
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


@st.dialog("Delete BBox")
def _confirm_delete_box(dataset_id: str, scene_token: str, box: dict[str, Any]) -> None:
    st.write(f"選択中のボックス（{box['label']} / track {box['manual_track_id']}）を、"
             "この Sample から削除します。")
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("Delete", type="primary", width="stretch"):
        manual_svc.delete_box(dataset_id, scene_token, box["id"])
        st.session_state.pop(S.BOXFIT_MANUAL_SELECTED, None)
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


@st.dialog("Save to All Frames")
def _confirm_save_all_frames(dataset_id: str, scene_token: str, edit: dict[str, Any]) -> None:
    track_id = edit["manual_track_id"]
    counts = manual_svc.track_counts(dataset_id, scene_token, track_id,
                                     exclude_box_id=edit["box_id"])
    st.write("このトラックを静止とみなし、編集したボックスのサイズ・位置・角度を全フレームに"
             f"適用します（トラック {track_id}、{counts['num_boxes']} フレーム）。"
             f"手修正済みの {counts['num_manual']} 個も上書きされます。")
    motion = manual_svc.track_motion_warning(dataset_id, scene_token, track_id)
    if motion is not None:
        source = "manual の Rerun Track Smoother" if motion["rerun"] else "引き継ぎ元の run の Track Smoother"
        speed = (f"、平滑化後の速度は最大 {motion['max_speed']:.1f} m/s"
                 if motion["max_speed"] is not None else "")
        stale = "（判定より後に編集があります）" if motion["stale"] else ""
        st.warning(f"最後の Track Smoother（{source}）は、このトラックを移動と判定しています"
                   f"（移動判定 {motion['num_moving']} / 全 {motion['num_boxes']} フレーム{speed}）"
                   f"{stale}。動いている物体なら、全フレームが同じ位置に固定されます。")
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("Apply anyway" if motion is not None else "Apply", type="primary",
                     width="stretch"):
        try:
            result = manual_svc.save_to_all_frames(
                dataset_id, scene_token, edit["sample_token"], edit["box_id"],
                _edit_geometry(edit), _edit_label(edit),
            )
        except ValueError as e:
            st.error(str(e))
            return
        st.session_state[S.BOXFIT_MANUAL_SELECTED] = result["box_id"]
        _clear_edit(edit)
        st.toast(f"トラック {track_id} の全フレーム（他 {result['num_applied']} 個、"
                 f"うち手修正済み {result['num_overwritten']} 個）に適用しました")
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


@st.dialog("Delete Track")
def _confirm_delete_track(dataset_id: str, scene_token: str, box: dict[str, Any]) -> None:
    track_id = box["manual_track_id"]
    n = manual_svc.count_track_boxes(dataset_id, scene_token, track_id)
    st.write(f"トラック {track_id}（{box['label']}）のボックスを、全 Sample から {n} 個削除します。")
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("Delete", type="primary", width="stretch"):
        manual_svc.delete_track(dataset_id, scene_token, track_id)
        st.session_state.pop(S.BOXFIT_MANUAL_SELECTED, None)
        if (st.session_state.get(S.BOXFIT_MANUAL_MERGE) or {}).get("manual_track_id") == track_id:
            st.session_state.pop(S.BOXFIT_MANUAL_MERGE, None)
        st.rerun()
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


# ── トラックの結合 ────────────────────────────────────────────────────────────

def _merge_flag(dataset_id: str, scene_token: str) -> dict[str, Any] | None:
    """Select for Merge で選んだトラック. 削除などで無くなっていたらフラグを下ろす."""
    flag = st.session_state.get(S.BOXFIT_MANUAL_MERGE)
    if not flag:
        return None
    if manual_svc.count_track_boxes(dataset_id, scene_token, flag["manual_track_id"]) == 0:
        st.session_state.pop(S.BOXFIT_MANUAL_MERGE, None)
        return None
    return flag


def _merge_with_selected(
    dataset_id: str, scene_token: str, flag: dict[str, Any], selected: dict[str, Any],
) -> None:
    """Merge with Selected: 別物体の疑いがあれば警告ダイアログを出し、無ければそのまま結合する."""
    try:
        warnings = manual_svc.merge_warnings(
            dataset_id, scene_token, flag["manual_track_id"], selected["manual_track_id"])
    except ValueError as e:
        st.error(str(e))
        return
    if (warnings["instance_conflicts"] or warnings["labels"] or warnings["distance"]):
        _confirm_merge(dataset_id, scene_token, flag, selected, warnings)
    else:
        _apply_merge(dataset_id, scene_token, flag, selected)


@st.dialog("Merge with Selected", width="large")
def _confirm_merge(
    dataset_id: str, scene_token: str, flag: dict[str, Any], selected: dict[str, Any],
    warnings: dict[str, Any],
) -> None:
    st.write(f"track `{flag['manual_track_id']}`（{flag['label']}）に track "
             f"`{selected['manual_track_id']}`（{selected['label']}）を結合しようとしています。"
             "別の物体の可能性があります。")
    conflicts = warnings["instance_conflicts"]
    if conflicts:
        n_samples = len({c["sample_token"] for c in conflicts})
        st.warning(f"同じ Sample・同じカメラに、それぞれのトラックのインスタンスマスクがあります"
                   f"（{n_samples} Sample・{len(conflicts)} 件）")
        st.dataframe(
            [{"Sample": c["sample_idx"], "Camera": c["channel"],
              f"track {flag['manual_track_id']}": ", ".join(map(str, c["target"])),
              f"track {selected['manual_track_id']}": ", ".join(map(str, c["other"]))}
             for c in conflicts],
            hide_index=True, width="stretch", height=min(35 * (len(conflicts) + 1) + 3, 250))
        st.caption("トラック列の値は Instance Tracking の track_id")
    if warnings["labels"]:
        a, b = warnings["labels"]
        st.warning(f"ラベルが違います（{a} / {b}）。結合後は点数の多い方のラベルに揃えます")
    d = warnings["distance"]
    if d:
        where = (f"同じ Sample {d['target_sample_idx']}" if d["same_sample"]
                 else f"Sample {d['target_sample_idx']} と {d['other_sample_idx']}"
                      f"（{d['dt']:.1f} 秒差）")
        st.warning(f"位置が離れています: {where} で {d['distance']:.1f} m（上限 {d['limit']:.1f} m）")
    ok_col, cancel_col = st.columns(2)
    if ok_col.button("Apply anyway", type="primary", width="stretch"):
        _apply_merge(dataset_id, scene_token, flag, selected)
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()


def _apply_merge(
    dataset_id: str, scene_token: str, flag: dict[str, Any], selected: dict[str, Any],
) -> None:
    """選択中のボックスのトラックを、Select for Merge のトラックへ結合する."""
    try:
        result = manual_svc.merge_tracks(
            dataset_id, scene_token, flag["manual_track_id"], selected["manual_track_id"])
    except ValueError as e:
        st.error(str(e))
        return
    st.session_state.pop(S.BOXFIT_MANUAL_MERGE, None)
    # 合体で選択中の行が消えることがあるので、結合後のトラックのこの sample の箱を選び直す
    token = selected["sample_token"]
    st.session_state[S.BOXFIT_MANUAL_SELECTED] = next(
        (b["id"] for b in manual_svc.load_boxes(dataset_id, scene_token, sample_tokens=[token])
         .get(token, []) if b["manual_track_id"] == flag["manual_track_id"]), None)
    size = "手修正の寸法" if result["size_source"] == "manual" else "寸法補正"
    st.toast(f"track {flag['manual_track_id']} に結合しました（{result['num_boxes']} 個、"
             f"合体 {result['num_combined']} Sample、ラベル {result['label']}、{size}）")
    st.rerun()


def _rerun_track_smoother(dataset_id: str, scene_token: str) -> None:
    """manual の全ボックスに Track Smoother 以降の処理をやり直す（推論サーバーの同期 API）."""
    try:
        with st.spinner("Track Smoother を実行中..."):
            result = manual_svc.rerun_track_smoother(dataset_id, scene_token)
    except (ValueError, InferenceServerError) as e:
        st.error(f"Rerun Track Smoother に失敗しました: {e}")
        return
    linked = result["num_tracks_before"] - result["num_tracks_after"]
    st.toast(f"Track Smoother を再実行しました（{result['num_boxes']} 個中 "
             f"{result['num_changed']} 個を更新、トラック結合 {linked} 件、"
             f"手修正の寸法に揃えたトラック {result['num_manual_size_tracks']} 本）")
    st.rerun()


def _render_depth_checkbox() -> None:
    """Depth Instances チェックボックス（編集中も通常時も同じキーで描く）。"""
    S.init_sticky(W_DEPTH, OPT_DEPTH, True)
    st.checkbox("Depth Instances", key=W_DEPTH,
                on_change=S.sync_sticky, args=(W_DEPTH, OPT_DEPTH),
                help="オフにすると BEV に LiDAR 点群だけを表示する")


def _render_merge_controls(
    dataset_id: str, scene_token: str, flag: dict[str, Any] | None,
    selected: dict[str, Any] | None,
) -> None:
    """右下段: Select for Merge / Merge with Selected / Cancel Merge."""
    if st.button("Select for Merge", width="stretch",
                 disabled=selected is None or flag is not None,
                 help="選択中のボックスのトラックを結合先にする（結合後のトラック ID になる）"):
        st.session_state[S.BOXFIT_MANUAL_MERGE] = {
            "manual_track_id": selected["manual_track_id"], "label": selected["label"]}
        st.rerun()
    can_merge = (flag is not None and selected is not None
                 and selected["manual_track_id"] != flag["manual_track_id"])
    merge_col, cancel_col = st.columns(2)
    if merge_col.button("Merge with Selected", type="primary", width="stretch",
                        disabled=not can_merge,
                        help="選択中のボックスのトラックを、Select for Merge のトラックへ結合する"):
        _merge_with_selected(dataset_id, scene_token, flag, selected)
    if cancel_col.button("Cancel Merge", width="stretch", disabled=flag is None):
        st.session_state.pop(S.BOXFIT_MANUAL_MERGE, None)
        st.rerun()
    if flag is not None:
        st.caption(f"結合先: track `{flag['manual_track_id']}`（{flag['label']}）。"
                   "結合するトラックのボックスを選んで Merge with Selected")


# ── カメラ ────────────────────────────────────────────────────────────────────

@st.cache_data(max_entries=64, show_spinner=False)
def _image_data(
    dataset_id: str, dataroot: str, sample_token: str, sensor_token: str
) -> tuple[str | None, int, int]:
    """コンポーネントに渡す画像（縮小した data URL）と、元画像のサイズ."""
    image, frame = get_keyframe_image(dataset_id, dataroot, sample_token, sensor_token)
    if image is None:
        return None, (frame or {}).get("width") or 1600, (frame or {}).get("height") or 900
    width, height = image.size
    small = image.convert("RGB")
    if width > CAM_IMAGE_MAX_WIDTH:
        small = small.resize((CAM_IMAGE_MAX_WIDTH, round(height * CAM_IMAGE_MAX_WIDTH / width)))
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), width, height


def _render_camera(
    ctx: dict[str, Any], channel: str, boxes: list[dict[str, Any]], *, edit_id: str | None,
) -> str | None:
    """1 カメラの画像に、manual ボックスを 3D で重ねる. クリックで選んだ id を返す."""
    sensor = ctx["sensors"].get(channel)
    frame = ctx["frames_by_channel"].get(channel)
    if sensor is None or frame is None:
        st.caption(f"{channel}（フレームがありません）")
        return None
    image_url, width, height = _image_data(
        ctx["dataset_id"], ctx["dataroot"], ctx["sample_token"], sensor["token"])
    calib = frame["calibrated_sensor"]
    camera_xyz = np.asarray(calib["translation"][:3], dtype=float)
    items = []
    # 基準 ego 座標からこのカメラの ego 座標へ移し、一部でも写るボックスを描く
    for box in rebase_boxes_to_ego(boxes, ctx["reference_ego_pose"], frame.get("ego_pose")):
        if not box_corner_in_fov(box, calib, width, height):
            continue
        projected = project_box_to_image(box, calib, width, height)
        items.append({
            "id": box["id"],
            "corners": [list(projected[i]) if i in projected else None for i in range(8)],
            "depth": float(np.linalg.norm(np.asarray(box["center_ego"], dtype=float) - camera_xyz)),
            "color": box["_color"],
            "text": box["_text"],
        })
    result = cam_box_picker(
        key=f"boxfit_manual_cam_{channel}",
        image_url=image_url,
        image_key=f"{ctx['sample_token']}:{channel}",
        width=width, height=height,
        boxes=items, edges=BOX_EDGES,
        caption=f"{channel}  {len(items)} boxes",
        mode=CAM_MODE_VIEW if edit_id else CAM_MODE_SELECT,
        selected_id=ctx["selected_id"],
        merge_id=ctx["merge_id"],
        edit_id=edit_id,
    )
    return _result_value(result, "select")


# ── BEV ───────────────────────────────────────────────────────────────────────

def _bev_groups(
    ctx: dict[str, Any], boxes: list[dict[str, Any]], source_run_id: str | None,
    *, color_mode: str, enabled_labels: set[str], show_depth: bool,
) -> list[dict[str, Any]]:
    """引き継ぎ元の run の点群を、manual のトラックの色で返す（{color, points}）.

    show_depth が False なら LiDAR 点群だけを返す（Depth は位置精度が低いので、
    ボックスの位置が正しいかを LiDAR だけで確かめられるようにする）。
    """
    if not source_run_id:
        return []
    fittings = load_box_fittings(source_run_id, ctx["frame_tokens"], include_points=True)
    flat = [f for items in fittings.values() for f in items]
    # 点群は run の global_track_id で持っているので、それを引き継いだ manual の
    # トラックへ対応づけて色を揃える（結合などでトラックが変わっても追従する）
    gid_of_row = {f["id"]: str(f.get("global_track_id") or f["track_id"]) for f in flat}
    box_of_gid = {
        gid_of_row[b["source_box_fitting_id"]]: b
        for b in boxes if b.get("source_box_fitting_id") in gid_of_row
    }

    def owner(fit: dict[str, Any]) -> dict[str, Any] | None:
        return box_of_gid.get(str(fit.get("global_track_id") or fit["track_id"]))

    def key_fn(fit: dict[str, Any]) -> str:
        box = owner(fit)
        if color_mode == COLOR_MODE_GLOBAL:
            return str(box["manual_track_id"]) if box else UNASSIGNED_KEY
        return str(box["label"] if box else fit["label"])

    def color_fn(key: str) -> str:
        if key == UNASSIGNED_KEY:
            return "#999999"
        return color_for_track(key) if color_mode == COLOR_MODE_GLOBAL \
            else color_for_label(key)

    # 当てはめに実際に使った点群（深度は補正後。深度を使わなかった行は LiDAR だけ）
    shown = [
        {**f, "_depth": (f.get("points_depth_corrected_ego") or f.get("points_depth_ego"))
         if f.get("depth_used", True) else None}
        for f in flat
        if str((owner(f) or f)["label"]) in enabled_labels
    ]
    groups: list[dict[str, Any]] = []
    for points_key in (("_depth", "points_lidar_ego") if show_depth else ("points_lidar_ego",)):
        groups += group_instance_points(
            shown, color_mode=color_mode, points_key=points_key,
            key_fn=key_fn, color_fn=color_fn)
    return groups


def _render_bev(
    ctx: dict[str, Any], boxes: list[dict[str, Any]], groups: list[dict[str, Any]],
    *, edit_box: dict[str, Any] | None, edit_id: str | None, edit_nonce: int | None,
) -> str | None:
    """BEV に点群と manual ボックスを重ねる. クリックで選んだ id を返す."""
    total = sum(len(g["points"]) for g in groups) or 1
    payload = []
    for g in groups:
        points = np.asarray(g["points"], dtype=float)
        if points.shape[0] == 0:
            continue
        limit = max(1, int(BEV_MAX_POINTS * points.shape[0] / total))
        xy = np.round(downsample_to_max(points, limit)[:, :2], 2)
        payload.append({"color": g["color"], "xy": xy.ravel().tolist()})

    def bev(b: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": b["id"], "cx": float(b["center_ego"][0]), "cy": float(b["center_ego"][1]),
            "w": float(b["size_wlh"][0]), "l": float(b["size_wlh"][1]),
            "yaw": float(b.get("yaw_ego") or 0.0), "color": b["_color"], "text": b["_text"],
        }

    range_xy = [np.asarray(g["points"], dtype=float)[:, :2] for g in groups if len(g["points"])]
    range_xy += [np.asarray([b["center_ego"][:2] for b in boxes], dtype=float)] if boxes else []
    range_xy.append(np.zeros((1, 2)))  # 自車も入れる
    xy = np.concatenate(range_xy)
    margin = 3.0
    fit_range = (float(xy[:, 0].min() - margin), float(xy[:, 0].max() + margin),
                 float(xy[:, 1].min() - margin), float(xy[:, 1].max() + margin))

    result = bev_box_editor(
        key=BEV_KEY,
        view_key=ctx["sample_token"],
        height=get_settings().MANUAL_BEV_HEIGHT_PX,
        groups=payload,
        boxes=[bev(b) for b in boxes],
        fit_range=fit_range,
        mode=BEV_MODE_EDIT if edit_box else BEV_MODE_SELECT,
        selected_id=ctx["selected_id"],
        merge_id=ctx["merge_id"],
        edit_id=edit_id,
        edit_box=bev(edit_box) if edit_box else None,
        edit_nonce=edit_nonce,
        on_edit=_on_bev_edit,
    )
    if not ctx.get("source_run_id"):
        st.caption("引き継ぎ元の run が削除されているため、点群は表示できません")
    return _result_value(result, "select")


# ── 操作列 ────────────────────────────────────────────────────────────────────

def _render_edit_inputs(edit: dict[str, Any]) -> None:
    """左上段: 編集中のボックスの number_input（基準 ego 座標、yaw は度）."""
    nonce = edit["nonce"]
    st.markdown("**BBox（基準 ego 座標）**")
    st.caption("x: 前方 / y: 左方 [m]、yaw: 度")
    # 上段の高さを抑えるため、x・y・yaw を 1 行に並べる
    x_col, y_col, yaw_col = st.columns(3)
    x_col.number_input("x [m]", key=_edit_key(nonce, "x"), step=0.05, format="%.2f")
    y_col.number_input("y [m]", key=_edit_key(nonce, "y"), step=0.05, format="%.2f")
    yaw_col.number_input("yaw [deg]", key=_edit_key(nonce, "yaw"), step=1.0, format="%.1f")
    l_col, w_col = st.columns(2)
    l_col.number_input("l [m]", key=_edit_key(nonce, "l"), min_value=MIN_SIZE_M, step=0.05,
                       format="%.2f")
    w_col.number_input("w [m]", key=_edit_key(nonce, "w"), min_value=MIN_SIZE_M, step=0.05,
                       format="%.2f")
    b_col, h_col = st.columns(2)
    b_col.number_input("bottom z [m]", key=_edit_key(nonce, "bottom"), step=0.05,
                       format="%.2f")
    h_col.number_input("height [m]", key=_edit_key(nonce, "height"), min_value=MIN_SIZE_M,
                       step=0.05, format="%.2f")


def _render_review_buttons(
    dataset_id: str, scene_token: str, sample: dict[str, Any],
    msample: dict[str, Any], manual_samples: dict[str, dict[str, Any]],
) -> None:
    """左上段: Mark Reviewed（Unmark Reviewed）/ Mark Scene Reviewed（編集中は出さない）."""
    n_auto = sum(1 for s in manual_samples.values()
                 if s["status"] == MANUAL_STATUS_AUTO_ANNOTATED)
    # 文字が切れにくいよう、Mark Reviewed : Mark Scene Reviewed = 2 : 3
    mark_col, scene_col = st.columns([2, 3])
    if msample["status"] in MANUAL_STATUSES_CONFIRMED:
        if mark_col.button("Unmark Reviewed", width="stretch",
                           help="status を auto-annotated に戻す"):
            manual_svc.set_sample_status(sample["token"], MANUAL_STATUS_AUTO_ANNOTATED)
            st.rerun()
    else:
        if mark_col.button("Mark Reviewed", type="primary", width="stretch",
                           help="この Sample のボックスを確認済みにする"):
            manual_svc.set_sample_status(sample["token"], MANUAL_STATUS_REVIEWED)
            st.rerun()
    if scene_col.button("Mark Scene Reviewed", width="stretch", disabled=not n_auto,
                        help="このシーンの全 Sample の auto-annotated を reviewed にする"):
        _confirm_mark_scene(dataset_id, scene_token, n_auto)


def _render_selected_info(dataset_id: str, scene_token: str, box: dict[str, Any] | None) -> None:
    """左上段（編集していないとき）: 選択中のボックスの値."""
    if box is None:
        st.caption("カメラ画像か BEV のボックスをクリックすると選択できます")
        return
    width, length, height = box["size_wlh"]
    cx, cy, cz = box["center_ego"]
    st.markdown(f"**選択中**: {box['label']} / track `{box['manual_track_id']}`"
                + ("  ✏️" if box.get("manually_modified") else ""))
    st.caption(
        f"x {cx:.2f} / y {cy:.2f} m  ·  l {length:.2f} / w {width:.2f} m  ·  "
        f"yaw {_wrap_deg(math.degrees(box.get('yaw_ego') or 0.0))}°  ·  "
        f"bottom {cz - height / 2:.2f} / height {height:.2f} m  ·  "
        f"{box.get('num_points') or 0} pts"
    )
    instances = manual_svc.box_source_instances(dataset_id, scene_token, box)
    by_camera: dict[str, list[int]] = defaultdict(list)
    for channel, track_id in instances:
        by_camera[channel].append(track_id)
    st.caption("由来カメラ: " + ("、".join(
        f"{channel}（track {', '.join(map(str, tids))}）" for channel, tids in by_camera.items())
        if by_camera else "なし（インスタンスマスク由来でないボックス）"))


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
    settings = get_settings()
    labels = all_labels()
    edit = _edit()
    in_edit = edit is not None

    st.markdown(":orange-background[**✏️ manual編集モード**]")
    if in_edit:
        st.warning("ボックスを編集中です。Save BBox か Cancel Edit を押すまで、"
                   "Sample の移動やシーン単位の操作はできません。")

    manual_samples = {s["sample_token"]: s for s in
                      manual_svc.list_samples(dataset_id, scene_token)}
    sample_idx_of = {s["token"]: i for i, s in enumerate(samples)}
    sample_options = sorted(sample_idx_of[t] for t in manual_samples if t in sample_idx_of)

    slider_col, progress_col, delete_col, exit_col = st.columns([6, 1, 1.5, 1.5])
    with delete_col:
        if st.button("Delete Scene Boxes", width="stretch", disabled=in_edit):
            _confirm_delete_scene(dataset_id, scene_token)
    with exit_col:
        if st.button("Exit Manual Edit", width="stretch", disabled=in_edit):
            exit_manual_mode()
            st.rerun()
    if not sample_options:
        with slider_col:
            st.info("このシーンには manual がありません。Exit Manual Edit で戻ってください。")
        return

    with slider_col:
        # 選択中の Sample の status はスライダの上に出す（値はスライダの後で決まる）
        status_area = st.empty()
        _sticky_choice(W_SAMPLE, OPT_SAMPLE, sample_options,
                       sample_options[len(sample_options) // 2])
        if len(sample_options) > 1:
            sample_idx = st.select_slider(
                "Select Sample", options=sample_options, key=W_SAMPLE, disabled=in_edit,
                on_change=_sync, args=(W_SAMPLE, OPT_SAMPLE),
            )
        else:
            sample_idx = sample_options[0]
    sample = samples[sample_idx]
    msample = manual_samples[sample["token"]]
    status_area.caption(
        f"Sample {sample_idx}  /  status: {_status_icon(msample['status'])} "
        f"{msample['status']}  /  {msample['nbr_boxes']} boxes"
    )
    with progress_col:
        n_confirmed = sum(1 for s in manual_samples.values()
                          if s["status"] in MANUAL_STATUSES_CONFIRMED)
        st.metric("Reviewed", f"{n_confirmed} / {len(manual_samples)}")

    # 別 sample の編集が残っていたら（通常は起きない）破棄する
    if in_edit and edit["sample_token"] != sample["token"]:
        _clear_edit(edit)
        edit, in_edit = None, False

    boxes = manual_svc.load_boxes(
        dataset_id, scene_token, sample_tokens=[sample["token"]]
    ).get(sample["token"], [])
    box_by_id = {b["id"]: b for b in boxes}
    selected_id = st.session_state.get(S.BOXFIT_MANUAL_SELECTED)
    if selected_id not in box_by_id:
        selected_id = None
    selected = box_by_id.get(selected_id)
    merge_flag = _merge_flag(dataset_id, scene_token)
    # 結合先のトラックの、この sample のボックス（強調表示する。無ければ None）
    merge_id = next((b["id"] for b in boxes if merge_flag
                     and b["manual_track_id"] == merge_flag["manual_track_id"]), None)

    # 左 1/4・中央 1/2・右 1/4 を 3 段に分ける。段ごとに columns を作り、
    # 中段（CAM_BACK / BEV / CAM_FRONT）の位置を左右でそろえる
    top_left, top_center, top_right = st.columns([1, 2, 1])
    mid_left, mid_center, mid_right = st.columns([1, 2, 1], vertical_alignment="center")
    _bottom_left, bottom_center, bottom_right = st.columns([1, 2, 1])  # 左下段は空

    # ── 左上段: レビュー状態と選択中のボックスの値（編集中は number_input だけ）──
    with top_left:
        if in_edit:
            _render_edit_inputs(edit)
        else:
            _render_review_buttons(dataset_id, scene_token, sample, msample, manual_samples)
            _render_selected_info(dataset_id, scene_token, selected)

    # ── 右上段: ボックスの操作 ──
    with top_right:
        if not in_edit:
            if st.button("Delete Track", width="stretch", disabled=selected is None,
                         help="選択中のボックスのトラックを、全 Sample から削除する"):
                _confirm_delete_track(dataset_id, scene_token, selected)
            # 上段の高さを抑えるため、2 つずつ横に並べる
            edit_col, delete_col = st.columns(2)
            if edit_col.button("Edit BBox", width="stretch", disabled=selected is None):
                _start_edit(sample["token"], selected_id, selected)
                st.rerun()
            if delete_col.button("Delete BBox", width="stretch", disabled=selected is None):
                _confirm_delete_box(dataset_id, scene_token, selected)
            if st.session_state.get(OPT_ADD_LABEL) not in labels:
                st.session_state[OPT_ADD_LABEL] = labels[0]
            S.init_sticky(W_ADD_LABEL, OPT_ADD_LABEL, labels[0])
            add_col, label_col = st.columns(2, vertical_alignment="center")
            if add_col.button("Add BBox", width="stretch",
                              help="右の Label のボックスを新しいトラックとして自車前方に挿入する"):
                _start_edit(sample["token"], None,
                            manual_svc.default_box(st.session_state[OPT_ADD_LABEL], boxes))
                st.rerun()
            # ボタンと高さを揃えるため、ラベル名は出さない（Add BBox で挿入するラベル）
            label_col.selectbox("Label", labels, key=W_ADD_LABEL,
                                label_visibility="collapsed",
                                on_change=S.sync_sticky, args=(W_ADD_LABEL, OPT_ADD_LABEL))
            # 選択中の箱のトラックに、直前・直後の Sample の箱を足す（その Sample に移って選択する）
            targets = (manual_svc.adjacent_targets(dataset_id, scene_token, sample["token"],
                                                   selected["manual_track_id"])
                       if selected is not None else {})
            prev_col, next_col = st.columns(2)
            for col, direction, label in (
                (prev_col, manual_svc.ADJACENT_PREV, "Add to Prev"),
                (next_col, manual_svc.ADJACENT_NEXT, "Add to Next"),
            ):
                if col.button(label, width="stretch", disabled=not targets.get(direction),
                              help=("選択中のボックスと同じトラック・寸法のボックスを"
                                    + ("直前" if direction == manual_svc.ADJACENT_PREV else "直後")
                                    + "の Sample に挿入する（位置・角度は前後のボックスから補間）")):
                    _add_to_adjacent(dataset_id, scene_token, selected, direction, sample_idx_of)
        else:
            st.markdown("**編集中**" + ("（新規トラック）" if not edit["box_id"]
                                       else f"（track `{edit['manual_track_id']}`）"))
            save_col, all_col = st.columns(2)
            if save_col.button("Save BBox", type="primary", width="stretch",
                               help="寸法・ラベルの変更は同じトラックの全 Sample にも適用する"):
                _finish_edit(dataset_id, scene_token, edit)
            if all_col.button("Save to All Frames", width="stretch",
                              disabled=not edit["box_id"],
                              help="トラックを静止とみなし、編集したボックスのサイズ・位置・角度を"
                                   "トラックの全 Sample に適用する（新規トラックでは無効）"):
                _confirm_save_all_frames(dataset_id, scene_token, edit)
            label_col, cancel_col = st.columns(2, vertical_alignment="center")
            # config に無いラベルのボックスでも、そのラベルを選択肢に残す
            options = labels if edit["label"] in labels else [*labels, edit["label"]]
            # ボタンと高さを揃えるため、ラベル名は出さない
            label_col.selectbox("Label", options, key=_edit_key(edit["nonce"], "label"),
                                label_visibility="collapsed",
                                help="Save BBox で、同じトラックの全 Sample のラベルも変更する")
            if cancel_col.button("Cancel Edit", width="stretch"):
                _cancel_edit(edit)

    # ── 右下段: 表示オプション（編集中は Depth Instances だけ出す）──
    if not in_edit:
        with bottom_right:
            _render_merge_controls(dataset_id, scene_token, merge_flag, selected)
            if st.button("Rerun Track Smoother", width="stretch",
                         help="シーン全体のボックスで、平滑化・静止判定・トラックの結合と補正・"
                              "結合したトラックの寸法補正をやり直す（手修正のボックスは変えない。"
                              "パラメータは引き継ぎ元の run のもの）"):
                _rerun_track_smoother(dataset_id, scene_token)
            st.divider()
            _render_depth_checkbox()
            S.init_sticky(W_COLOR, OPT_COLOR, COLOR_MODE_LABEL)
            st.radio("Instance Color", COLOR_MODES, key=W_COLOR, horizontal=True,
                     on_change=S.sync_sticky, args=(W_COLOR, OPT_COLOR))
            S.init_sticky(W_TEXT, OPT_TEXT, TEXT_MODE_GLOBAL)
            st.radio("Instance Text", TEXT_MODES, key=W_TEXT, horizontal=True,
                     on_change=S.sync_sticky, args=(W_TEXT, OPT_TEXT))
            counts: dict[str, int] = {}
            for b in boxes:
                counts[b["label"]] = counts.get(b["label"], 0) + 1
            enabled_labels = render_label_legend(
                labels, counts=counts, key_prefix=LEGEND_PREFIX)
    else:
        # Depth Instances は点群の位置精度を見ながら編集するため、編集中も出す
        with bottom_right:
            _render_depth_checkbox()
        # 編集中に描かないウィジェットは、キーを消しておく（値は正規キーに残る）。
        # キーを残したまま再表示すると、フロントエンドは捨てた状態の代わりに既定値
        # （凡例は未チェック、ラジオ・プルダウンは先頭）で表示し、次の操作でその値を
        # 送り返す（凡例が全て外れてボックスが消える）。消しておけば再表示の実行で
        # 正規キーから初期値を入れ直し、フロントエンドへ送れる
        for key in (W_COLOR, W_TEXT, W_ADD_LABEL):
            st.session_state.pop(key, None)
        forget_legend_widgets(labels, LEGEND_PREFIX)
        enabled_labels = enabled_legend_labels(labels, LEGEND_PREFIX)
    color_mode = S.sticky_value(OPT_COLOR, COLOR_MODE_LABEL)
    text_mode = S.sticky_value(OPT_TEXT, TEXT_MODE_GLOBAL)

    # ── 描画するボックス（編集中はその値で差し替える）──
    edit_id: str | None = None
    edit_box: dict[str, Any] | None = None
    if in_edit:
        edit_id = edit["box_id"] or NEW_BOX_ID
        edit_box = {
            "id": edit_id,
            "manual_track_id": edit["manual_track_id"] or "new",
            "label": _edit_label(edit),
            **_edit_geometry(edit),
        }
    drawn = [b for b in boxes if b["label"] in enabled_labels and b["id"] != edit_id]
    if edit_box is not None:
        drawn.append(edit_box)
    for b in drawn:
        b["_color"] = _color(b, color_mode)
        b["_text"] = _text(b, text_mode)

    # ── 表示（BEV を中心に、カメラを実際の向きの位置へ）──
    key_frames = [f for f in list_frames_by_scene(dataset_id, scene_token)
                  if f["sample_token"] == sample["token"]]
    camera_frames = [f for f in key_frames if f["modality"] == "camera"]
    reference_ego_pose = next(
        (f["ego_pose"] for f in key_frames
         if f["channel"] == settings.EGO_REFERENCE_CHANNEL and f.get("ego_pose")),
        None,
    )
    ctx = {
        "dataset_id": dataset_id,
        "dataroot": dataset["dataroot"],
        "sample_token": sample["token"],
        "sensors": {s["channel"]: s for s in cam_sensors},
        "frames_by_channel": {f["channel"]: f for f in camera_frames},
        "frame_tokens": tuple(f["token"] for f in camera_frames),
        "reference_ego_pose": reference_ego_pose,
        "selected_id": selected_id,
        "merge_id": None if in_edit else merge_id,
        "source_run_id": msample["source_params_id"],
    }
    clicks: list[str | None] = []
    for container, channels in ((top_center, CAM_TOP_ROW), (bottom_center, CAM_BOTTOM_ROW)):
        with container:
            for col, channel in zip(st.columns(len(channels)), channels):
                with col:
                    clicks.append(_render_camera(ctx, channel, drawn, edit_id=edit_id))
    with mid_left:
        clicks.append(_render_camera(ctx, CAM_LEFT, drawn, edit_id=edit_id))
        if in_edit:
            # 左上段の入力欄を圧迫しないよう、BEV の操作説明は CAM_BACK の下に置く
            st.caption("BEV: 内側ドラッグ: 移動 / 前方の丸: 回転（Shift: 5 度刻み）/ "
                       "辺の四角: 長さ・幅（反対側の辺は固定）/ Esc: ドラッグ中の取り消し")
    with mid_right:
        clicks.append(_render_camera(ctx, CAM_RIGHT, drawn, edit_id=edit_id))
    with mid_center:
        groups = _bev_groups(ctx, boxes, msample["source_params_id"],
                             color_mode=color_mode, enabled_labels=enabled_labels,
                             show_depth=bool(S.sticky_value(OPT_DEPTH, True)))
        bev_boxes = [b for b in drawn if b["id"] != edit_id]
        clicks.append(_render_bev(ctx, bev_boxes, groups, edit_box=edit_box, edit_id=edit_id,
                                  edit_nonce=edit["nonce"] if in_edit else None))

    # ── クリックでの選択（全ビューで共有する）──
    if not in_edit:
        for clicked in clicks:
            if clicked is None:
                continue
            new_id = clicked or None
            if new_id != selected_id:
                st.session_state[S.BOXFIT_MANUAL_SELECTED] = new_id
                st.rerun()
