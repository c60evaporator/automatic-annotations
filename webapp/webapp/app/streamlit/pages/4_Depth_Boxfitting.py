"""Depth Estimation & Box Fitting ページ.

構成は他ステップを踏襲しつつ、設定と表示をタブで切り替える:

  Inference Parameters … General / Depth Estimation / LiDAR Pointcloud / Box Fitting
  表示                  … Depth Estimation / PointCloud / Box Fitting

推論の前に run を作成して id を確定させる点が他ステップと違う。
深度マップと LiDAR 点群は推論サーバーが DERIVED_ROOT へ直接書くため、
書き込み先ディレクトリ名になる params_id を先に決める必要がある。
"""
from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import streamlit as st

from app.core.config import get_settings
from app.models.ann_intermediate import IOU_LABEL_MATCHES, RUN_STATUS_SUCCEEDED
from app.services.camera_service import order_cameras
from app.services.depth_boxfitting_service import (
    build_boxfitting_payload,
    create_pending_run,
    delete_run,
    finalize_run,
    resolve_display_run,
)
from app.services import depth_boxfitting_manual_service as manual_svc
from app.services.depth_pointcloud import depth_to_ego_points
from app.services.box_orientation_service import (
    ORIENTATION_METRICS_KEY,
    ORIENTATION_STATUS_ESTIMATED,
    run_orientation_estimation,
)
from app.services.geometry.pointcloud import transform_ego_to_global, transform_global_to_ego
from app.services.geometry.transform import quaternion_to_yaw
from app.services.gt_bev import gt_boxes_in_ego, rebase_boxes_to_ego
from app.streamlit.components.track_smoother_viewer import (
    KIND_TEXT as TS_KIND_TEXT,
    build_track_smoother_figure,
)
from app.services.label_service import all_labels
from app.services.derived_file_service import load_depth_map, load_lidar_pointcloud
from app.services.frame_image import get_keyframe_image  # noqa: F401  (将来の重ね表示用)
from app.services.inference_client import (
    InferenceServerError,
    cancel_boxfitting_job,
    get_boxfitting_job,
    is_available,
    submit_boxfitting,
)
from app.services.depth_boxfitting_manual_service import manual_ref_block_message
from app.streamlit import state as S
from app.streamlit.boxfit_manual_mode import render_manual_mode
from app.streamlit.components.sample_token import render_sample_token
from app.streamlit.components.depth_viewer import colorize_depth, render_depth_grid
from app.streamlit.components.det2d_viewer import render_label_legend
from app.streamlit.components.det2d_viewer import color_for as color_for_label
from app.streamlit.components.instance_tracking_viewer import (
    COLOR_MODE_LABEL,
    COLOR_MODE_TRACK,
    COLOR_MODES,
    INSTANCE_TEXT_MODES,
    TEXT_MODE_LABEL,
    TEXT_MODE_NONE,
    TEXT_MODE_TRACK,
    color_for_track,
    draw_instances,
    preferred_instances,
)
from app.streamlit.components.box3d_viewer import (
    BOX3D_TEXT_MODES,
    COLOR_MODE_BOX_MERGED,
    COLOR_MODE_GLOBAL,
    TEXT_MODE_GLOBAL,
    TRACK_KEY_MODES,
    track_key_of,
    box_corner_in_fov,
    render_box3d_comparison_grid,
    render_box3d_grid,
)
from app.streamlit.components.bev_viewer import (
    build_bev_figure,
    combined_axis_range,
    render_bev,
)
from app.streamlit.components.pointcloud_viewer import (
    MARKER_SIZE_LIDAR,
    SYMBOL_LIDAR,
    CAMERA_PRESETS,
    VIEWS,
    VIEW_GLOBAL,
    build_pointcloud_figure,
    global_camera,
    group_instance_points,
    lshape_overlays,
    render_pointcloud,
)
from app.streamlit.components.waypoint_viewer import render_scene_waypoint_view
from app.streamlit.data_access import (
    clear_caches,
    list_gt_annotations,
    refilter_instance_points,
    get_dataset,
    get_scene,
    list_boxfitting_runs,
    list_frames_by_scene,
    list_input_tracking_runs,
    list_samples,
    list_sensors,
    load_box_fittings,
    load_depth_estimations,
    load_lidar_pointclouds,
    load_tracking_run_instances,
)
from common.mask_rle import rle_bbox, resize_rle

dataset_id, scene_token = S.require_scene()
dataset = get_dataset(dataset_id)
scene = get_scene(dataset_id, scene_token)
samples = list_samples(dataset_id, scene_token)
cam_sensors = order_cameras(list_sensors(dataset_id, modality="camera"))
settings = get_settings()

st.subheader("Depth Estimation & Box Fitting")

# manual 編集モード中は、通常の画面を出さずに編集画面だけを描く
if st.session_state.get(S.BOXFIT_MANUAL_MODE):
    render_manual_mode(dataset_id, scene_token, dataset, scene, samples, cam_sensors)
    S.render_selection_sidebar(dataset_name=dataset["name"], scene_name=scene["name"])
    st.stop()

JOB_ID = S.BOXFIT_JOB_ID
PENDING_RUN = S.BOXFIT_PENDING_RUN_ID
RESULTS = S.BOXFIT_RESULTS
PARTIAL_SINCE = S.BOXFIT_PARTIAL_SINCE
SAVED_JOB_ID = S.BOXFIT_SAVED_JOB_ID
VIEW_RUN_ID = S.BOXFIT_VIEW_RUN_ID
VIEW_MANUAL = S.BOXFIT_VIEW_MANUAL

st.session_state.setdefault(PARTIAL_SINCE, 0)
st.session_state.setdefault(RESULTS, {"depth": [], "lidar": [], "box": []})

# 表示オプション（Run Inference の st.rerun をまたいで保持する）
OPT_SHOW_MASKS, W_SHOW_MASKS = "boxfit_show_masks", "_w_boxfit_show_masks"
OPT_MASK_COLOR, W_MASK_COLOR = "boxfit_mask_color", "_w_boxfit_mask_color"
OPT_INST_TEXT, W_INST_TEXT = "boxfit_inst_text", "_w_boxfit_inst_text"
OPT_PC_COLOR, W_PC_COLOR = "boxfit_pc_color", "_w_boxfit_pc_color"
OPT_PC_POINTS, W_PC_POINTS = "boxfit_pc_points", "_w_boxfit_pc_points"
# manual 表示中の Instance Color / Instance text（選択肢が違うので run 表示とは別に持つ）
OPT_PC_COLOR_M, W_PC_COLOR_M = "boxfit_pc_color_manual", "_w_boxfit_pc_color_manual"
OPT_BF_COLOR_M, W_BF_COLOR_M = "boxfit_bf_color_manual", "_w_boxfit_bf_color_manual"
OPT_TS_COLOR_M, W_TS_COLOR_M = "boxfit_ts_color_manual", "_w_boxfit_ts_color_manual"
OPT_CAM_COLOR_M, W_CAM_COLOR_M = "boxfit_cam_color_manual", "_w_boxfit_cam_color_manual"
OPT_CAM_TEXT_M, W_CAM_TEXT_M = "boxfit_cam_text_manual", "_w_boxfit_cam_text_manual"
# 点群ビューの視点。ボタンで切り替え、押すたびに版番号を進めて
# Plotly 側の uirevision を変える（同じ値のままだと視点が更新されない）
PC_VIEW = "boxfit_pc_view"
PC_VIEW_REVISION = "boxfit_pc_view_rev"
# Apply で確定した再フィルタのパラメータ。None なら run 保存時の点群を使う
PC_REFILTER_PARAMS = "boxfit_refilter_params"
# L 字フィルタの設定キー（深度・LiDAR ごと）
LSHAPE_DEPTH_KEYS = (
    "lshape_bin_deg", "lshape_quantile", "lshape_margin_min", "lshape_margin_ratio",
)
LSHAPE_LIDAR_KEYS = ("lshape_bin_deg", "lshape_quantile", "lshape_margin")


def run_refilter_params(run_info: dict) -> dict:
    """run の設定そのままの再フィルタ条件.

    Filter Params の初期値と同じ値になるようにしている。Instance Points を
    途中段階（Raw・ROR/DBSCAN）に切り替えたときの自動の再計算に使う。
    スライダーを触らずに Apply した場合と同じ条件になるので、
    キャッシュも共有される。
    """
    run_depth = run_info.get("depth_params") or {}
    run_lidar = run_info.get("lidar_params") or {}
    run_lshape = (run_info.get("box_fitting_params") or {}).get("lshape") or {}
    run_distance = (
        (run_info.get("box_fitting_params") or {}).get("distance_filter") or {}
    )
    return {
        "depth": {
            "ror_nb_points": int(run_depth.get(
                "ror_nb_points", settings.DEPTH_ROR_NB_POINTS_DEFAULT)),
            "ror_radius": float(run_depth.get(
                "ror_radius", settings.DEPTH_ROR_RADIUS_DEFAULT)),
            "dbscan_eps": float(run_depth.get(
                "dbscan_eps", settings.DEPTH_DBSCAN_EPS_DEFAULT)),
            "dbscan_min_samples": int(run_depth.get(
                "dbscan_min_samples", settings.DEPTH_DBSCAN_MIN_SAMPLES_DEFAULT)),
            "small_mask_nb_points_ratio": float(run_depth.get(
                "small_mask_nb_points_ratio", 1.0)),
            **{k: float(run_depth[k]) for k in LSHAPE_DEPTH_KEYS if k in run_depth},
        },
        "lidar": {
            "ror_nb_points": int(run_lidar.get(
                "ror_nb_points", settings.LIDAR_ROR_NB_POINTS_DEFAULT)),
            "ror_radius": float(run_lidar.get(
                "ror_radius", settings.LIDAR_ROR_RADIUS_DEFAULT)),
            "dbscan_eps": float(run_lidar.get(
                "dbscan_eps", settings.LIDAR_DBSCAN_EPS_DEFAULT)),
            "dbscan_min_samples": int(run_lidar.get(
                "dbscan_min_samples", settings.LIDAR_DBSCAN_MIN_SAMPLES_DEFAULT)),
            "min_points": int(run_lidar.get(
                "min_points", settings.LIDAR_MIN_POINTS_DEFAULT)),
            "max_points_for_depth": int(run_lidar.get(
                "max_points_for_depth", settings.LIDAR_MAX_POINTS_FOR_DEPTH_DEFAULT)),
            **{k: float(run_lidar[k]) for k in LSHAPE_LIDAR_KEYS if k in run_lidar},
        },
        # L 字の設定が無い run（L 字フィルタ導入前）は無効のまま
        "lshape": dict(run_lshape),
        # 距離フィルタも同じ（導入前の run は対象ラベルが無いので適用されない）
        "distance": dict(run_distance),
    }


def lshape_params_differ(params: dict, run_info: dict) -> bool:
    """再フィルタの L 字の設定が、run（推論時）と違うか."""
    base = run_refilter_params(run_info)
    applied = params.get("lshape") or {}
    if not applied.get("enabled") and not base["lshape"].get("enabled"):
        # どちらも無効なら、他の値が違っても結果は同じ
        return False
    if applied != base["lshape"]:
        return True
    return any(
        (params.get(kind) or {}).get(k) != base[kind].get(k)
        for kind, keys in (("depth", LSHAPE_DEPTH_KEYS), ("lidar", LSHAPE_LIDAR_KEYS))
        for k in keys
    )


DISTANCE_PARAM_KEYS = (
    "methods", "labels", "quantile", "margin", "dbscan_eps", "dbscan_min_samples",
)


def distance_params_differ(params: dict, run_info: dict) -> bool:
    """再フィルタの距離フィルタの設定が、run（推論時）と違うか."""
    base = run_refilter_params(run_info)["distance"]
    applied = params.get("distance") or {}
    return any(applied.get(k) != base.get(k) for k in DISTANCE_PARAM_KEYS)


def distance_methods_text(methods: dict | None) -> str:
    """距離フィルタの方式の表示（{label: method} を方式ごとにまとめる）."""
    by_method: dict[str, list[str]] = {}
    for label, method in (methods or {}).items():
        if method:
            by_method.setdefault(str(method), []).append(label)
    if not by_method:
        return "なし"
    return " / ".join(f"{m}: {', '.join(ls)}" for m, ls in by_method.items())
# 深度点群を補正前・補正後のどちらで表示するか
OPT_PC_DEPTH_INST, W_PC_DEPTH_INST = "boxfit_pc_depth_inst", "_w_boxfit_pc_depth_inst"
DEPTH_INSTANCE_RAW = "raw"
DEPTH_INSTANCE_CORRECTED = "LiDAR corrected"
DEPTH_INSTANCE_MODES = (DEPTH_INSTANCE_RAW, DEPTH_INSTANCE_CORRECTED)
# Box Fitting タブの表示オプション
OPT_BF_COLOR, W_BF_COLOR = "boxfit_bf_color", "_w_boxfit_bf_color"
# Box Fitting タブの深度点群の表示（補正前 / 補正後）。
# 既定は補正後。当てはめに使っているのが補正後の点群なので、
# raw のままだとボックスと点群がずれて見える
OPT_BF_DEPTH_INST, W_BF_DEPTH_INST = (
    "boxfit_bf_depth_inst", "_w_boxfit_bf_depth_inst"
)

# カメラ跨ぎの結合を目で確かめるための色分け。
# Hull Merged は凸包の IoS で結合した後の ID（hull_merged_track_id）、
# Box Merged はさらにボックスの規定長と向きで結合した後の ID（box_merged_track_id）、
# Global Track はさらにトラックの動きで結合した後の ID（global_track_id）。
# 結合されたインスタンスは別カメラでも同色になる
BOXFIT_COLOR_MODES = (*COLOR_MODES, *TRACK_KEY_MODES)
_track_key = track_key_of


def instance_color(item: dict, color_mode: str) -> str:
    """インスタンスの表示色を決める（3D ボックスと点群で共通）."""
    if item.get("label") == MANUAL_NO_BOX:
        return MANUAL_NO_BOX_COLOR
    if color_mode in TRACK_KEY_MODES:
        return color_for_track(_track_key(item, color_mode))
    if color_mode == COLOR_MODE_TRACK:
        return color_for_track(str(item.get("track_id", "")))
    return color_for_label(str(item.get("label", "")))


def instance_legend_key(item: dict, color_mode: str) -> str:
    """色分けの単位となるキー（凡例フィルタと揃える）."""
    if color_mode in TRACK_KEY_MODES:
        return _track_key(item, color_mode)
    if color_mode == COLOR_MODE_TRACK:
        return str(item.get("track_id", ""))
    return str(item.get("label", ""))


# ── manual の表示 ─────────────────────────────────────────────────────────────
# manual 表示中の Instance Color / Instance text の選択肢（Global Track = manual_track_id）
MANUAL_COLOR_MODES = (COLOR_MODE_LABEL, COLOR_MODE_GLOBAL)
MANUAL_TEXT_MODES = (TEXT_MODE_NONE, TEXT_MODE_LABEL, TEXT_MODE_GLOBAL)
# manual のどのボックスにも属さない点群（削除した箱・Add BBox の箱の点群）の印と色
MANUAL_NO_BOX = "(manual box なし)"
MANUAL_NO_BOX_COLOR = "#B0B0B0"
MANUAL_COLOR_HELP = ("Global Track は manual のトラック（manual_track_id）。点群は、"
                     "それをまとめた manual のボックスのトラック・ラベルで色分けする"
                     "（どのボックスにも属さない点群は灰色）")
# manual 表示中の Fitted Boxes（無効化したラジオボタンに出す唯一の選択肢）
FITTED_BOX_MANUAL = "Manual Box"


def manual_fit_items(boxes: list[dict]) -> list[dict]:
    """manual のボックスを、Box Fitting の行と同じ形にする（各タブの描画をそのまま使うため）.

    トラック ID はすべて manual_track_id。box_merged_track_id には、最後の
    Rerun Track Smoother の前のトラック（Track Smoother タブの Before Merge）を入れる。
    fit_metrics には Rerun の記録（motion_correction・motion_corrected）を入れる。
    """
    items = []
    for b in boxes:
        record = b.get("track_smoother_record") or {}
        motion = record.get("motion_correction")
        track_id = str(b["manual_track_id"])
        items.append({
            "id": b["id"], "label": b["label"], "sample_token": b["sample_token"],
            "track_id": track_id, "global_track_id": track_id,
            "hull_merged_track_id": track_id,
            "box_merged_track_id": str(motion["box_merged_track_id"]) if motion else track_id,
            "center_ego": b["center_ego"], "size_wlh": b["size_wlh"],
            "yaw_ego": b.get("yaw_ego") or 0.0,
            "is_primary": True, "status": "fitted", "hull_xy": b.get("hull_xy"),
            "fit_metrics": ({"motion_correction": motion,
                             "motion_corrected": record.get("motion_corrected")}
                            if motion else {}),
        })
    return items


def assign_manual_tracks(fits: list[dict], sample_boxes: list[dict],
                         channel_of: dict[str, str]) -> list[dict]:
    """run の行（点群）を、それをまとめた manual の箱のトラック・ラベルに付け替える.

    manual の箱が持つ引き継ぎ元の鍵（source_member_keys。Merge で合体したら両方）で
    対応を取る。どの箱にも属さない行は MANUAL_NO_BOX（灰色）にする。
    元の dict は書き換えない（キャッシュを共有しているため）。
    """
    def key_of(fit: dict) -> str:
        return manual_svc.member_key(fit, channel_of.get(fit["sample_data_token"], ""))

    fit_by_id = {f["id"]: f for f in fits}
    owner: dict[str, dict] = {}
    for b in sample_boxes:
        keys = b.get("source_member_keys")
        if keys is None and b.get("source_box_fitting_id") in fit_by_id:
            # 鍵を記録する前に作った manual は、引き継ぎ元の代表行から鍵を求める
            keys = [key_of(fit_by_id[b["source_box_fitting_id"]])]
        for key in keys or []:
            owner[str(key)] = b
    out = []
    for f in fits:
        b = owner.get(key_of(f))
        track_id = str(b["manual_track_id"]) if b else MANUAL_NO_BOX
        out.append({**f, "label": b["label"] if b else MANUAL_NO_BOX,
                    "track_id": track_id, "global_track_id": track_id,
                    "hull_merged_track_id": track_id, "box_merged_track_id": track_id})
    return out


def _merged_pairs_text(pairs: list[dict] | None) -> str:
    """結合した対ごとのサンプル番号を辞書の形で表す（例: {A + B: [7, 8], B + C: [9]}）.

    サンプル番号は Select Sample と同じ番号。
    """
    if pairs is None:
        return "-"  # 対ごとのサンプルを記録していない古い run
    index = {s["token"]: i for i, s in enumerate(samples)}
    items = [
        f"{p['pair'][0]} + {p['pair'][1]}: "
        f"[{', '.join(str(index.get(t, '?')) for t in p['sample_tokens'])}]"
        for p in pairs
    ]
    return "{" + ", ".join(items) + "}"


def _sample_number(token: str | None) -> int | None:
    return next((i for i, s in enumerate(samples) if s["token"] == token), None)


def box_merge_limits(dim: str, ratio: float) -> dict[str, float]:
    """Box-Orient Based Merge で最終的に使う、ラベルごとの合体後の長さ・幅の上限 [m].

    長さ: 規定長 × LENGTH_RATIO_THRESHOLD[ラベル] × ratio、幅: 規定幅 × ratio
    """
    limits = {}
    for label in settings.BOX_ORIENT_MERGE_LABELS:
        size = settings.DEFAULT_BOX_SIZES.get(label)
        if not size:
            continue
        if dim == "length":
            limits[label] = round(
                size[0] * settings.LENGTH_RATIO_THRESHOLD.get(label, 1.0) * ratio, 2)
        else:
            limits[label] = round(size[1] * ratio, 2)
    return limits


def render_merge_diagnostics(run_info: dict | None) -> None:
    """凸包の IoS による結合の診断をエクスパンダーで出す.

    「閾値を緩めても結合されない」ときの原因は閾値ではなく、
    1 対 1 の割り当てやカメラ重複の保護であることが多い。
    どの対がどの理由で落ちたかを見られるようにしている。
    """
    diagnostics = (run_info or {}).get("merge_diagnostics")
    if not diagnostics:
        return

    groups = diagnostics.get("groups") or []
    edges = diagnostics.get("edges") or []
    merged = [g for g in groups if len(g.get("members") or []) > 1]
    too_few = diagnostics.get("too_few_points") or {}
    too_few_tracks = too_few.get("tracks") or []

    title = f"Hull Merge Diagnostics（{len(groups)} グループ / 結合 {len(merged)} 件"
    if too_few.get("num_frames"):
        title += f" / 点数不足 {too_few['num_frames']} フレーム"
    with st.expander(title + "）", expanded=False):
        st.caption(
            "結合の条件: "
            + " / ".join(f"{k}={v}" for k, v in (diagnostics.get("params") or {}).items())
        )
        st.markdown("**グループ**")
        st.dataframe(
            [
                {
                    # 導入前の run の診断は global_track_id で残っている
                    "hull_merged_track_id": g.get("hull_merged_track_id")
                    or g.get("global_track_id"),
                    "members": ", ".join(g.get("members") or []),
                    "label": g.get("label"),
                    "frames": g.get("num_frames"),
                    # どの対がどのサンプルで結合されたか
                    "merged pairs (samples)": _merged_pairs_text(g.get("merged_pairs"))
                    if len(g.get("members") or []) > 1 else "",
                }
                for g in sorted(groups, key=lambda g: -len(g.get("members") or []))
            ],
            width="stretch", hide_index=True,
        )

        if too_few_tracks:
            st.markdown("**点数不足で当てはめなかったグループ**")
            st.caption(
                f"結合後の点数が Min Points to fit Box"
                f"（{too_few.get('min_points')}）に届かなかったもの。"
                f"{too_few.get('num_tracks')} グローバルトラック / "
                f"{too_few.get('num_frames')} フレーム。"
                "点群は残っているので、閾値を下げれば拾える"
            )
            if too_few.get("num_tracks", 0) > len(too_few_tracks):
                st.caption(
                    f"フレーム数の多い順に {len(too_few_tracks)} / "
                    f"{too_few['num_tracks']} 件を表示"
                )
            st.dataframe(
                [
                    {
                        "hull_merged_track_id": r.get("hull_merged_track_id")
                        or r.get("global_track_id"),
                        "label": r.get("label"),
                        # 「全フレームで落ちた」のか「遠方だけ落ちた」のかが分かる
                        "skipped / total": (
                            f"{r['num_frames_skipped']} / {r['num_frames_total']}"
                        ),
                        "min points": r.get("min_num_points"),
                        "median points": r.get("median_num_points"),
                    }
                    for r in too_few_tracks
                ],
                width="stretch", hide_index=True,
            )

        st.markdown("**トラック対の判定**（トラック対 × サンプル）")
        st.caption(
            "status / pair reason はトラック対としての結果（gated は足切り（凸包の隙間・ラベル）で"
            "重なりの判定まで進まなかった組）。result / reason はサンプルごとの照合結果"
            "（matched は対応付けられたサンプル）"
        )
        total = diagnostics.get("num_edges_total", len(edges))
        if total > len(edges):
            st.caption(f"重なりの大きい順に {len(edges)} / {total} 対を表示")
        rows = []
        for e in edges:
            pair_cols = {"track A": e["pair"][0], "track B": e["pair"][1],
                         "status": e["status"], "pair reason": e.get("reason", ""),
                         "max overlap": e["max_overlap"]}
            if "samples" not in e:  # サンプルごとの結果を記録していない古い run
                rows.append({**pair_cols, "sample": None, "result": "", "reason": "",
                             "overlap": None, "gap [m]": e.get("min_gap")})
                continue
            for r in e["samples"]:
                rows.append({**pair_cols, "sample": _sample_number(r["sample_token"]),
                             "result": r["result"], "reason": r.get("reason", ""),
                             "overlap": r.get("overlap"), "gap [m]": r.get("gap")})
        st.dataframe(rows, width="stretch", hide_index=True)


def render_box_merge_diagnostics(run_info: dict | None) -> None:
    """ボックスの規定長と向きによる結合（box_merged_track_id）の診断をエクスパンダーで出す."""
    diagnostics = (run_info or {}).get("box_merge_diagnostics")
    if not diagnostics:
        return
    groups = diagnostics.get("groups") or []
    edges = diagnostics.get("edges") or []
    title = (f"Box-Orient Merge Diagnostics（結合 {len(groups)} グループ / "
             f"まとめたボックス {diagnostics.get('num_merged_boxes', 0)} 件）")
    with st.expander(title, expanded=False):
        st.caption(
            "結合の条件: "
            + " / ".join(f"{k}={v}" for k, v in (diagnostics.get("params") or {}).items())
        )
        st.markdown("**結合したグループ**")
        if groups:
            st.dataframe(
                [{"box_merged_track_id": g["global_track_id"],
                  "hull_merged_track_ids": ", ".join(g.get("members") or []),
                  # どの対がどのサンプルで結合されたか
                  "accepted pairs (samples)": _merged_pairs_text(g.get("accepted_pairs"))}
                 for g in groups],
                width="stretch", hide_index=True,
            )
        else:
            st.caption("結合したグループはありません")
        st.markdown("**トラック対の判定**（hull_merged_track_id の対 × サンプル）")
        st.caption("status / pair reason はトラック対としての結果（gated は全サンプルが足切り"
                   "（凸包の隙間・ラベル）、rejected は向き・合体後の寸法・1 対 1 の割り当て・"
                   "Min Match Frames・同一カメラの保護で落ちた組）。"
                   "result / reason はサンプルごとの照合結果（matched は対応付けられたサンプル）")
        total = diagnostics.get("num_edges_total", len(edges))
        if total > len(edges):
            st.caption(f"{len(edges)} / {total} 対を表示")
        rows = []
        for e in edges:
            pair_cols = {"track A": e["pair"][0], "track B": e["pair"][1],
                         "status": e["status"], "pair reason": e.get("reason", ""),
                         "frames": e.get("frames")}
            if "samples" not in e:  # サンプルごとの結果を記録していない古い run
                rows.append({**pair_cols, "sample": None, "result": "",
                             "reason": "", "gap [m]": e.get("min_gap")})
                continue
            for r in e["samples"]:
                values = r.get("values") or {}
                rows.append({
                    **pair_cols, "sample": _sample_number(r["sample_token"]),
                    "result": r["result"], "reason": r.get("reason", ""),
                    "gap [m]": values.get("gap"),
                    "orient diff [deg]": values.get("orientation_diff"),
                    "length [m]": values.get("length"),
                    "length limit [m]": values.get("length_limit"),
                    "width [m]": values.get("width"),
                    "width limit [m]": values.get("width_limit"),
                })
        st.dataframe(rows, width="stretch", hide_index=True)


def has_box(item: dict) -> bool:
    """3D ボックスを描く対象か.

    結合したグループはボックスを **代表 1 行にだけ**持つ
    （非代表行は status="merged" で center/size が無い）。
    is_primary も併せて見て、意図を明示しておく
    """
    return bool(
        item.get("center_ego") and item.get("size_wlh")
        and item.get("is_primary", True)
    )


# Fitted Boxes: どの補正段階のボックスを表示するか。
# First Fit / Local Corrected / Orientation Corrected は推論サーバーが fit_metrics に残したもの、
# Final Box は最終的なボックス（center_ego / size_wlh / yaw_ego）
FITTED_BOX_NONE = "None"
FITTED_BOX_FIRST = "First Fit"
FITTED_BOX_LOCAL = "Local Corrected"
FITTED_BOX_ORIENTATION = "Orientation Corrected"
FITTED_BOX_BOX_MERGED = "Box Merged"
FITTED_BOX_FINAL = "Final Box"
FITTED_BOX_STAGES = (
    FITTED_BOX_FIRST, FITTED_BOX_LOCAL, FITTED_BOX_ORIENTATION,
    FITTED_BOX_BOX_MERGED, FITTED_BOX_FINAL,
)
FITTED_BOX_METRICS_KEY = {
    FITTED_BOX_FIRST: "first_fit",
    FITTED_BOX_LOCAL: "local_corrected",
    FITTED_BOX_ORIENTATION: "orientation_corrected",
    FITTED_BOX_BOX_MERGED: "box_merged",
}
OPT_PC_FITTED, W_PC_FITTED = "boxfit_pc_fitted", "_w_boxfit_pc_fitted"
OPT_BF_FITTED, W_BF_FITTED = "boxfit_bf_fitted", "_w_boxfit_bf_fitted"
FITTED_BOX_HELP = (
    "First Fit: 当てはめた直後のボックス（convex_hull_moa 等）。"
    "Local Corrected: 1 フレーム単位の補正（底面の高さ・角度）後。"
    "Orientation Corrected: 複数フレームを考慮した補正のうち高さ・角度まで適用したボックス。"
    "Box Merged: ボックスの規定長と向きによる結合と、その単位の寸法補正（高さ・幅・長さ）後。"
    "Final Box: 全ての補正を適用した最終的なボックス"
)


W_BF_ORIENTATION = "_w_bf_orientation"
# 向き推定の矢印の長さ = ボックス長の半分 + これ [m]（ボックスの外まで伸ばす）
ORIENTATION_ARROW_EXTRA = 1.0
ORIENTATION_HELP = (
    "AI モデル（PartHOE / Orient-Anything V1 Large）で推定したボックスの向きを、"
    "ボックス中心から伸びる矢印で描く。推定するラベルと方式は config の "
    "BOX_ORIENTATION_ESTIMATIONS。Box Fitting の実行時に推定してボックスへ反映する"
    "（向き推定を組み込む前の run は、推定だけを後から実行できる）"
)


# Orient-Anything-V2 の対称性（alpha）の意味
ORIENTATION_ALPHA_LABELS = {
    0: "向きが定まらない", 1: "向きが一意", 2: "前後対称", 4: "4方向対称",
}


def orientation_alpha_text(orientation: dict) -> str:
    """ホバー表示用の対称性の説明（Orient-Anything のみ）."""
    alpha = orientation.get("alpha")
    if alpha is None:
        return ""
    return f"<br>alpha={alpha:.0f}（{ORIENTATION_ALPHA_LABELS.get(int(alpha), '?')}）"


# ボックスへの反映方法（Box Fitting の実行時に推定・反映した run のみ記録がある）
ORIENTATION_APPLIED_LABELS = {
    "yaw_only": "中心を固定して yaw を差し替え",
    "swap_axis": "長短辺を入れ替えてから yaw を差し替え",
    "long_axis": "長辺の前後を選択",
}


def orientation_applied_text(orientation: dict) -> str:
    """ホバー表示用の、ボックスへの反映方法."""
    applied = orientation.get("applied")
    if not applied:
        return ""
    before = orientation.get("yaw_before")
    before_text = f"、反映前 yaw={np.degrees(before):.0f}°" if before is not None else ""
    flag_text = "<br>⚠ 角度推定直角ずれ" if orientation.get("perpendicular_flag") else ""
    return (f"<br>反映: {ORIENTATION_APPLIED_LABELS.get(applied, applied)}{before_text}"
            + flag_text)


def orientation_estimation_of(item: dict) -> dict | None:
    """推定済みの向き（fit_metrics に保存したもの）を返す. 無ければ None."""
    result = (item.get("fit_metrics") or {}).get(ORIENTATION_METRICS_KEY)
    if not result or result.get("status") != ORIENTATION_STATUS_ESTIMATED:
        return None
    return result


def fitted_box_at(item: dict, stage: str) -> dict | None:
    """指定した補正段階のボックス {center_ego, size_wlh, yaw_ego} を返す.

    途中段階を記録していない古い run では None。
    """
    key = FITTED_BOX_METRICS_KEY.get(stage)
    if key is None:
        return {"center_ego": item["center_ego"], "size_wlh": item["size_wlh"],
                "yaw_ego": item.get("yaw_ego") or 0.0}
    box = (item.get("fit_metrics") or {}).get(key)
    if not box or not box.get("center_ego") or not box.get("size_wlh"):
        return None
    return {**box, "yaw_ego": box.get("yaw_ego") or 0.0}
# Box on Cam タブの表示オプション
OPT_CAM_COLOR, W_CAM_COLOR = "boxfit_cam_color", "_w_boxfit_cam_color"
OPT_CAM_TEXT, W_CAM_TEXT = "boxfit_cam_text", "_w_boxfit_cam_text"
W_SAMPLE = "_w_boxfit_sample"

MASK_MODES = ("None", "Original", "Closed")

# インスタンス点群を、外れ値除去の前後どちらで見るか。
#
# NOTE: フィルタ前の点群は DB に保存していない（深度マップと
# クロージング後マスクから再生成できるため）。再フィルタ用の
# エンドポイントを実装するまで Raw は選べない。
POINTS_MODE_RAW = "Raw"
POINTS_MODE_FILTERED = "ROR/DBSCAN"
# ROR/DBSCAN の後に L 字フィルタをかけたもの。対象外のラベルは ROR/DBSCAN と同じ
POINTS_MODE_LSHAPE = "L-shape Filter"
# L 字フィルタの後に距離フィルタをかけたもの。保存済みの点群（＝当てはめに
# 使った点群）はこれに当たる。対象外のラベルは L-shape Filter と同じ
POINTS_MODE_DISTANCE = "Distance Filter"
POINTS_MODES = (
    POINTS_MODE_RAW, POINTS_MODE_FILTERED, POINTS_MODE_LSHAPE, POINTS_MODE_DISTANCE,
)
# 保存済みの点群に当たる（最終段階の）表示モード
POINTS_MODE_FINAL = POINTS_MODE_DISTANCE
# 表示モード → BoxFitting3D のカラム名
POINTS_COLUMNS = {
    POINTS_MODE_FINAL: ("points_depth_ego", "points_lidar_ego"),
}

# --- 初期表示: 保存済みの run --------------------------------------------------
if VIEW_RUN_ID not in st.session_state:
    run_id, _reason = resolve_display_run(dataset_id, scene_token)
    st.session_state[VIEW_RUN_ID] = run_id
    # manual があれば最初は manual を表示する（Detection2D ページと同じ）
    st.session_state[VIEW_MANUAL] = manual_svc.has_manual(dataset_id, scene_token)

tracking_runs = list_input_tracking_runs(dataset_id, scene_token)
if not tracking_runs:
    st.warning(
        "入力に使える Instance Tracking の結果がありません。"
        "先に Instance Tracking を実行してください。"
    )
    S.safe_page_link("pages/3_Instance_Tracking.py", "Instance Tracking へ", "🎯")
    st.stop()

param_col, map_col = st.columns([2, 1])

# ------------------------------------------------------------------
# Inference Parameters
# ------------------------------------------------------------------
with param_col:
    with st.expander("Inference Parameters", expanded=False):
        # Instance Tracking の選択だけはタブの外に出す。
        # どのマスクを使うかは全タブに影響する前提条件のため
        st.markdown("**Instance Tracking**")

        def _tracking_label(run: dict) -> str:
            return (f"{run['started_at'].strftime('%m-%d %H:%M:%S')}  "
                    f"{run['nbr_instances']} inst / {run['num_tracks']} tracks  "
                    f"sweeps={run['num_sweeps']}")

        tracking_ids = [r["id"] for r in tracking_runs]
        tracking_labels = {r["id"]: _tracking_label(r) for r in tracking_runs}
        selected_tracking_id = st.radio(
            "Instance Tracking", tracking_ids, index=0,
            format_func=lambda rid: tracking_labels[rid],
            label_visibility="collapsed",
        )

        # 並びは実際の適用順。点群を作る → カメラ間で結合する →
        # 結合した点群にボックスを当てはめる
        (general_tab, depth_tab, lidar_tab, merge_tab,
         fitting_tab, smoother_tab) = st.tabs(
            ["General", "Depth Estimation", "LiDAR Pointcloud",
             "Inter-cam Merge", "Box Fitting", "Track Smoother"]
        )

        with general_tab:
            # LiDAR の統合・地面除去・混合は未実装。
            # 実装するまでチェックできないようにしておく
            use_lidar = st.checkbox(
                "Use LiDAR", value=settings.BOXFIT_USE_LIDAR_DEFAULT,
                help=("LiDAR 点をインスタンスマスクへ投影して、"
                      "インスタンスごとの LiDAR 点群を作る。"
                      "深度点群との混合（座標補正）は未実装で、"
                      "現在は表示と外れ値除去までが動く"),
            )
            st.markdown("**Mask Closing**")
            # カーネルサイズは奇数のみ。偶数だとカーネルの中心を画素の真ん中に
            # 置けず、クロージング後のマスクが右下へ 1 画素ずれる
            mask_dilation = st.slider(
                "Dilation", 1, settings.MASK_DILATION_MAX,
                value=settings.MASK_DILATION_DEFAULT, step=2,
                help="膨張のカーネルサイズ（奇数のみ）",
            )
            mask_erosion = st.slider(
                "Erosion", 1, settings.MASK_EROSION_MAX,
                value=settings.MASK_EROSION_DEFAULT, step=2,
                help="収縮のカーネルサイズ（奇数のみ）",
            )
            st.markdown("**Small Mask**")
            small_mask_short_side = st.slider(
                "Small Mask Short Side [px]", 0,
                settings.SMALL_MASK_SHORT_SIDE_MAX,
                value=settings.SMALL_MASK_SHORT_SIDE_DEFAULT, step=5,
                help=("マスクの外接矩形の短辺（元画像の px）がこの値以下なら"
                      "小物体として扱い、収縮と深度点群の ROR / DBSCAN を緩める。"
                      "面積ではなく短辺で判定するのは、収縮で失われる割合が"
                      "マスクの太さで決まるため。0 で無効"),
            )
            small_mask_erosion_ratio = st.slider(
                "Small Mask Erosion Ratio", 0.0, 1.0,
                value=settings.SMALL_MASK_EROSION_RATIO_DEFAULT, step=0.05,
                help=("小物体の収縮を弱める。片側で削る画素数 (Erosion − Dilation) / 2 に"
                      "倍率をかけて四捨五入し、Dilation + 2 × (片側の画素数) を"
                      "小物体の Erosion にする（奇数のまま保つため）。"
                      "Erosion ≤ Dilation なら適用しない"),
            )
            if mask_erosion > mask_dilation:
                # 推論側（depth_ops.small_mask_erosion）と同じ式
                per_side = int(
                    (mask_erosion - mask_dilation) / 2 * small_mask_erosion_ratio
                    + 0.5
                )
                st.caption(
                    f"小物体の Erosion: {mask_erosion} → "
                    f"{mask_dilation + 2 * per_side}"
                )

            st.markdown("**L-shape Filter**")
            lshape_enabled = st.checkbox(
                "Enable L-shape Filter",
                value=settings.LSHAPE_FILTER_ENABLED_DEFAULT,
                key="_w_lshape_enabled",
                help=("車両の手前 2 面（BEV で L 字）を検出し、それより手前へ"
                      "突き出た点を落とす（ROR / DBSCAN の後、深度と LiDAR に"
                      "別々に適用）。MOA は手前の輪郭で向きと大きさを決めるため、"
                      "小さな突出でも箱が引きずられる"),
            )
            st.caption(
                "対象ラベル: " + ", ".join(settings.LSHAPE_FILTER_LABELS)
                + "（config の LSHAPE_FILTER_LABELS で指定）"
            )
            lshape_support_band = st.slider(
                "L-shape Support Band [m]", 0.05,
                settings.LSHAPE_SUPPORT_BAND_MAX,
                value=settings.LSHAPE_SUPPORT_BAND_DEFAULT, step=0.05,
                disabled=not lshape_enabled, key="_w_lshape_support_band",
                help=("輪郭点が面に「乗っている」とみなす幅（深度・LiDAR 共通）。"
                      "輪郭点の重み・L 字の当てはめ（面に乗る点／手前に残る点の判定）・"
                      "除去の条件（面から垂直方向にこれを超えて手前の点だけ消す）の"
                      "4 つに効く。大きくすると L 字は見つけやすくなるが、"
                      "面に近い突出は消えにくくなる"),
            )
            lshape_violation_weight = st.slider(
                "L-shape Violation Weight", 0.0,
                settings.LSHAPE_VIOLATION_WEIGHT_MAX,
                value=settings.LSHAPE_VIOLATION_WEIGHT_DEFAULT, step=0.25,
                disabled=not lshape_enabled, key="_w_lshape_violation_weight",
                help=("面より手前（センサー側）に残る輪郭点 1 つあたりの減点"
                      "（面に乗る点 1 つ = 1）。大きいほど L 字が外側に寄る。"
                      "小さいと短辺がボンネット等の内側の点に引きずられてめり込み、"
                      "大きすぎると手前のノイズの塊に面が乗ってノイズが残る"),
            )
            st.caption(
                "角度の刻み・調整幅は config の LSHAPE_ANGLE_STEP_DEG / "
                "LSHAPE_ADJUST_RANGE_DEG / LSHAPE_ADJUST_STEP_DEG で指定"
            )

            st.markdown("**Distance Filter**")
            st.caption(
                "方式: " + distance_methods_text(settings.DISTANCE_FILTER_METHODS)
                + "（config の DISTANCE_FILTER_METHODS で指定。long_side の長辺は "
                "DEFAULT_BOX_SIZES）"
            )
            distance_cols = st.columns(4)
            with distance_cols[0]:
                distance_quantile = st.slider(
                    "Distance Quantile [%]", 0.0,
                    settings.DISTANCE_FILTER_QUANTILE_MAX,
                    value=settings.DISTANCE_FILTER_QUANTILE_DEFAULT, step=1.0,
                    key="_w_distance_quantile",
                    help=("L 字フィルタの後、深度と LiDAR に別々に適用する（BEV のみ）。"
                          "センサーからの距離の分位点。long_side ではこれを基準距離 ref "
                          "とし、ref − Margin 〜 ref + 長辺 + Margin の点だけを残す。"
                          "dbscan では、点数上位 2 クラスタのどちらが手前かを"
                          "この分位点で比べる"),
                )
            with distance_cols[1]:
                distance_margin = st.slider(
                    "Distance Margin [m]", 0.0,
                    settings.DISTANCE_FILTER_MARGIN_MAX,
                    value=settings.DISTANCE_FILTER_MARGIN_DEFAULT, step=0.05,
                    key="_w_distance_margin",
                    help=("long_side の余裕。手前（ref − Margin）と奥（ref + 長辺 + "
                          "Margin）の両側に取る。深度推定の誤差や想定サイズとの差を吸収する"),
                )
            with distance_cols[2]:
                distance_dbscan_eps = st.slider(
                    "Distance DBSCAN eps [m]", 0.05,
                    settings.DISTANCE_FILTER_DBSCAN_EPS_MAX,
                    value=settings.DISTANCE_FILTER_DBSCAN_EPS_DEFAULT, step=0.05,
                    key="_w_distance_dbscan_eps",
                    help=("dbscan 方式の DBSCAN（BEV、深度・LiDAR 共通）。"
                          "点数上位 2 クラスタのうち手前の方だけを残す。"
                          "物体と背景の隙間より小さく、物体内の点の間隔より大きくする"),
                )
            with distance_cols[3]:
                distance_dbscan_min = st.slider(
                    "Distance DBSCAN min_samples", 1,
                    settings.DISTANCE_FILTER_DBSCAN_MIN_SAMPLES_MAX,
                    value=settings.DISTANCE_FILTER_DBSCAN_MIN_SAMPLES_DEFAULT, step=1,
                    key="_w_distance_dbscan_min",
                    help=("dbscan 方式の DBSCAN の min_samples（深度・LiDAR 共通）。"
                          "LiDAR は点が疎なので小さめにする"),
                )

        with depth_tab:
            st.markdown("**Depth Estimation Model**")
            depth_model = st.selectbox(
                "Weights", settings.DEPTH_ESTIMATION_MODELS,
                index=settings.DEPTH_ESTIMATION_MODELS.index(
                    settings.DEFAULT_DEPTH_ESTIMATION_MODEL
                ),
                key="_w_depth_model",
            )
            depth_pose_conditioned = depth_model in settings.POSE_CONDITIONED_DEPTH_MODELS
            if depth_pose_conditioned:
                depth_window_size = st.slider(
                    "Window Size", 1, settings.DEPTH_WINDOW_SIZE_MAX,
                    value=settings.DEPTH_WINDOW_SIZE_DEFAULT, step=1,
                    key="_w_depth_window_size",
                    help="カメラごとに 1 回の推論へまとめる連続フレーム数",
                )
                depth_window_stride = st.slider(
                    "Window Stride", 1, settings.DEPTH_WINDOW_STRIDE_MAX,
                    value=settings.DEPTH_WINDOW_STRIDE_DEFAULT, step=1,
                    key="_w_depth_window_stride",
                    help="次のウィンドウへずらすフレーム数（Window Size 以下で有効）",
                )
                if depth_window_stride > depth_window_size:
                    st.caption(
                        f"Window Stride は Window Size を超えられないため、"
                        f"{depth_window_size} として実行します"
                    )
            st.markdown("**ROR**")
            depth_ror_nb = st.slider(
                "nb_points", 1, settings.DEPTH_ROR_NB_POINTS_MAX,
                value=settings.DEPTH_ROR_NB_POINTS_DEFAULT, step=1,
                key="_w_depth_ror_nb",
            )
            depth_ror_radius = st.slider(
                "Radius", 0.1, settings.DEPTH_ROR_RADIUS_MAX,
                value=settings.DEPTH_ROR_RADIUS_DEFAULT, step=0.1,
                key="_w_depth_ror_radius",
            )
            st.markdown("**DBSCAN**")
            depth_dbscan_eps = st.slider(
                "eps", 0.1, settings.DEPTH_DBSCAN_EPS_MAX,
                value=settings.DEPTH_DBSCAN_EPS_DEFAULT, step=0.1,
                key="_w_depth_dbscan_eps",
            )
            depth_dbscan_min = st.slider(
                "min_samples", 2, settings.DEPTH_DBSCAN_MIN_SAMPLES_MAX,
                value=settings.DEPTH_DBSCAN_MIN_SAMPLES_DEFAULT, step=1,
                key="_w_depth_dbscan_min",
            )
            st.markdown("**Small Mask**")
            small_mask_nb_ratio = st.slider(
                "Small Mask nb_points / min_samples Ratio", 0.1, 1.0,
                value=settings.SMALL_MASK_NB_POINTS_RATIO_DEFAULT, step=0.05,
                key="_w_depth_small_mask_ratio",
                help=("小物体（General タブの Small Mask Short Side 以下）の"
                      "ROR nb_points と DBSCAN min_samples にかける倍率。"
                      "nb_points はラベル別の倍率（NB_POINTS_RATIO）をかけた後に"
                      "さらにかける。下限は nb_points=1 / min_samples=2"),
            )
            st.markdown("**L-shape Filter**")
            depth_lshape_bin = st.slider(
                "Azimuth Bin [deg]", 0.1, 5.0,
                value=settings.DEPTH_LSHAPE_BIN_DEG_DEFAULT, step=0.1,
                key="_w_depth_lshape_bin", disabled=not lshape_enabled,
                help=("手前輪郭を作るときの方位ビンの幅。各ビンで距離の分位点を取り、"
                      "センサーに見えている輪郭を取り出す"),
            )
            depth_lshape_quantile = st.slider(
                "Near Quantile [%]", 0.0, 50.0,
                value=settings.DEPTH_LSHAPE_QUANTILE_DEFAULT, step=1.0,
                key="_w_depth_lshape_quantile", disabled=not lshape_enabled,
                help=("各ビンで取る距離の分位点。0 だと孤立した 1 点に輪郭が"
                      "引っ張られ、大きいとボンネットなど奥の面に輪郭が下がる"),
            )
            depth_lshape_margin_min = st.slider(
                "Margin Min [m]", 0.05, 2.0,
                value=settings.DEPTH_LSHAPE_MARGIN_MIN_DEFAULT, step=0.05,
                key="_w_depth_lshape_margin_min", disabled=not lshape_enabled,
                help=("L 字の面より視線方向にこれ以上手前にある点を落とす。"
                      "実際の閾値は max(Margin Min, Margin Ratio × 距離)"),
            )
            depth_lshape_margin_ratio = st.slider(
                "Margin Ratio", 0.0, 0.2,
                value=settings.DEPTH_LSHAPE_MARGIN_RATIO_DEFAULT, step=0.01,
                key="_w_depth_lshape_margin_ratio", disabled=not lshape_enabled,
                help="単眼深度の誤差は距離とともに大きくなるので、閾値を距離に比例させる",
            )

        with lidar_tab:
            depth_correction_method = st.selectbox(
                "Depth Correction", settings.DEPTH_CORRECTION_METHODS,
                index=settings.DEPTH_CORRECTION_METHODS.index(
                    settings.DEFAULT_DEPTH_CORRECTION_METHOD
                ),
                help=("LiDAR を基準に深度点群を補正する方式（Use LiDAR のときだけ効く）。"
                      "scale: 視線方向の伸縮（既定）/ shift: 距離のずれ / "
                      "affine: 伸縮＋ずれ（点数が少ないと scale へ落ちる）。"
                      "インスタンス単位では深度の範囲が狭いため、1 パラメータで足りる"),
            )
            num_lidar_sweeps = st.number_input(
                "LiDAR Sweeps", min_value=1, max_value=settings.LIDAR_SWEEPS_PER_SAMPLE,
                value=settings.LIDAR_NUM_SWEEPS_DEFAULT, step=1,
            )
            min_lidar_points = st.slider(
                "Min LiDAR Points to use LiDAR", 1, settings.LIDAR_MIN_POINTS_MAX,
                value=settings.LIDAR_MIN_POINTS_DEFAULT, step=1,
                help=("これ未満のインスタンスは LiDAR 点群を持たせない。"
                      "深度点群だけでフィッティングし、表示もされない"),
            )
            max_lidar_for_depth = st.slider(
                "Max LiDAR Points to use Depth", 0,
                settings.LIDAR_MAX_POINTS_FOR_DEPTH_MAX,
                value=settings.LIDAR_MAX_POINTS_FOR_DEPTH_DEFAULT, step=1,
                help=("LiDAR 点がこの数以上のインスタンスは、**深度点群を使わず**"
                      "LiDAR だけで当てはめ・カメラ間結合を行う。"
                      "LiDAR で形が取れている場合、深度推定の外れ値が混ざるほうが"
                      "害になるため。0 で無効（常に深度点群も使う）"),
            )
            min_correspondences = st.slider(
                "Min Correspondences for Pointwise Correction", 1,
                settings.LIDAR_MIN_CORRESPONDENCES_MAX,
                value=settings.LIDAR_MIN_CORRESPONDENCES_DEFAULT, step=1,
                help=("深度補正で、点ごとの対応（LiDAR 点 ↔ その周囲の"
                      "フィルタ後に残った深度点）から z_lidar / z_pred の中央値で"
                      "係数を求めるのに必要な対応点の数。届かなければ、"
                      "残った LiDAR 点と残った深度点それぞれの深度の中央値の比で求める"
                      "（遠方の小さな物体では画素の対応がほとんど取れないため）"),
            )
            st.markdown("**ROR**")
            lidar_ror_nb = st.slider(
                "nb_points", 1, settings.LIDAR_ROR_NB_POINTS_MAX,
                value=settings.LIDAR_ROR_NB_POINTS_DEFAULT, step=1,
                key="_w_lidar_ror_nb",
            )
            lidar_ror_radius = st.slider(
                "Radius", 0.1, settings.LIDAR_ROR_RADIUS_MAX,
                value=settings.LIDAR_ROR_RADIUS_DEFAULT, step=0.1,
                key="_w_lidar_ror_radius",
            )
            st.markdown("**DBSCAN**")
            lidar_dbscan_eps = st.slider(
                "eps", 0.1, settings.LIDAR_DBSCAN_EPS_MAX,
                value=settings.LIDAR_DBSCAN_EPS_DEFAULT, step=0.1,
                key="_w_lidar_dbscan_eps",
            )
            lidar_dbscan_min = st.slider(
                "min_samples", 2, settings.LIDAR_DBSCAN_MIN_SAMPLES_MAX,
                value=settings.LIDAR_DBSCAN_MIN_SAMPLES_DEFAULT, step=1,
                key="_w_lidar_dbscan_min",
            )
            st.markdown("**L-shape Filter**")
            lidar_lshape_bin = st.slider(
                "Azimuth Bin [deg]", 0.1, 5.0,
                value=settings.LIDAR_LSHAPE_BIN_DEG_DEFAULT, step=0.1,
                key="_w_lidar_lshape_bin", disabled=not lshape_enabled,
                help="手前輪郭を作るときの方位ビンの幅（LiDAR は点が疎なので深度より広く）",
            )
            lidar_lshape_quantile = st.slider(
                "Near Quantile [%]", 0.0, 50.0,
                value=settings.LIDAR_LSHAPE_QUANTILE_DEFAULT, step=1.0,
                key="_w_lidar_lshape_quantile", disabled=not lshape_enabled,
                help="各ビンで取る距離の分位点",
            )
            lidar_lshape_margin = st.slider(
                "Margin [m]", 0.05, 2.0,
                value=settings.LIDAR_LSHAPE_MARGIN_DEFAULT, step=0.05,
                key="_w_lidar_lshape_margin", disabled=not lshape_enabled,
                help="L 字の面より視線方向にこれ以上手前にある点を落とす（LiDAR は固定値）",
            )

        with merge_tab:
            st.caption(
                "同じ物体が複数カメラに写ると別トラックになるため、"
                "点群化してから 2 段階で結合する。凸包の重なりで結合したものに "
                "hull_merged_track_id が付き、3D ボックスは結合後の点群に当てる。"
                "角度補正の後、ボックスの規定長と向きでさらに結合したものが global_track_id"
            )
            enable_merge = st.checkbox(
                "カメラ間の結合を行う", value=True, key="_w_boxfit_enable_merge",
                help="オフにすると、従来どおりカメラごとに当てはめる（両方の結合を行わない）",
            )
            st.markdown("**Hull Based Merge**")
            st.caption("BEV に落とした凸包の重なり率で判定する。カメラごとに物体の違う面しか"
                       "見えないため、和集合ではなく小さい方の面積で割った値（IoS）を使う")
            merge_label_match = st.radio(
                "Label Match", IOU_LABEL_MATCHES,
                index=IOU_LABEL_MATCHES.index(settings.DEFAULT_MERGE_LABEL_MATCH)
                if settings.DEFAULT_MERGE_LABEL_MATCH in IOU_LABEL_MATCHES else 0,
                horizontal=True, disabled=not enable_merge,
                help=("結合してよいラベルの条件。判定にはトラック内で"
                      "多数決したラベルを使う"),
            )
            merge_cols = st.columns(4)
            with merge_cols[0]:
                merge_overlap = st.slider(
                    "Overlap Threshold", 0.0,
                    settings.MERGE_OVERLAP_THRESHOLD_MAX,
                    value=settings.DEFAULT_MERGE_OVERLAP_THRESHOLD, step=0.05,
                    disabled=not enable_merge,
                    help="凸包の重なり率（IoS）の下限",
                )
            with merge_cols[1]:
                merge_hull_gap = st.slider(
                    "Max Hull Gap [m]", 0.0,
                    settings.MERGE_MAX_HULL_GAP_MAX,
                    value=settings.DEFAULT_MERGE_MAX_HULL_GAP, step=0.1,
                    disabled=not enable_merge,
                    help=("BEV 凸包どうしの隙間がこれを超える組は、重なりを計算せず"
                          "落とす（足切り）。重なっていれば隙間は 0 なので、長い車両が"
                          "カメラの境界で分かれても落ちない。重なり率は凸包が接して"
                          "いないと 0 なので結合の結果には影響せず、"
                          "「重なりは無いが近い組」を診断に残す範囲だけが変わる"),
                )
            with merge_cols[3]:
                merge_same_cam_gap = st.slider(
                    "Max Same-Camera Gap", 0,
                    settings.MERGE_MAX_SAME_CAMERA_GAP_MAX,
                    value=settings.DEFAULT_MERGE_MAX_SAME_CAMERA_GAP, step=1,
                    disabled=not enable_merge,
                    help=("同一カメラの 2 トラックを同じグループへ入れてよい"
                          "時間的な隔たり（キーフレーム数）。カメラ A → B → A と"
                          "写り込む物体は A 側で 2 トラックに分断されるため、"
                          "同時に存在しなければ同居を許す。0 なら一切許さない"),
                )
            with merge_cols[2]:
                merge_min_frames = st.slider(
                    "Min Match Frames", 1,
                    settings.MERGE_MIN_MATCH_FRAMES_MAX,
                    value=settings.DEFAULT_MERGE_MIN_MATCH_FRAMES, step=1,
                    disabled=not enable_merge,
                    help=("何フレームでマッチしたら結合するか。同じ物体が"
                          "複数カメラに写るキーフレームは高々 1〜2 なので、"
                          "割合ではなくフレーム数で判定する"),
                )

            st.markdown("**Box-Orient Based Merge**")
            st.caption(
                "角度補正の後、同じラベル・同じ向きで、合体しても規定長（DEFAULT_BOX_SIZES）に"
                "収まるボックスどうしを結合する（凸包が重ならない前後の部分観測など）。"
                "対象ラベル: " + (", ".join(settings.BOX_ORIENT_MERGE_LABELS) or "なし")
                + "（config の BOX_ORIENT_MERGE_LABELS）。同一カメラの扱いは"
                "Max Same-Camera Gap に従う"
            )
            box_merge_cols = st.columns(5)
            with box_merge_cols[0]:
                box_merge_orient_diff = st.slider(
                    "Orientation Diff Threshold [deg]", 0.0,
                    settings.BOX_MERGE_ORIENTATION_DIFF_MAX,
                    value=settings.DEFAULT_BOX_MERGE_ORIENTATION_DIFF, step=1.0,
                    disabled=not enable_merge,
                    help="向きの差の上限（180 度違いは同じ向きとみなす）",
                )
            with box_merge_cols[1]:
                box_merge_length_scale = st.slider(
                    "Length Ratio Threshold Ratio",
                    settings.BOX_MERGE_LENGTH_RATIO_SCALE_MIN,
                    settings.BOX_MERGE_LENGTH_RATIO_SCALE_MAX,
                    value=settings.DEFAULT_BOX_MERGE_LENGTH_RATIO_SCALE, step=0.05,
                    disabled=not enable_merge,
                    help=("ラベルごとの長さの倍率（config の LENGTH_RATIO_THRESHOLD）に掛ける倍率。"
                          "合体後のボックス長さの上限 = 規定長 × LENGTH_RATIO_THRESHOLD × これ"),
                )
                st.table({"length limit [m]": box_merge_limits("length", box_merge_length_scale)},
                         border="horizontal", width="content")
            with box_merge_cols[2]:
                box_merge_width_ratio = st.slider(
                    "Width Ratio Threshold", 1.0,
                    settings.BOX_MERGE_RATIO_MAX,
                    value=settings.DEFAULT_BOX_MERGE_WIDTH_RATIO, step=0.05,
                    disabled=not enable_merge,
                    help="合体後のボックス幅の上限（規定幅に対する倍率）",
                )
                st.table({"width limit [m]": box_merge_limits("width", box_merge_width_ratio)},
                         border="horizontal", width="content")
            with box_merge_cols[3]:
                box_merge_hull_gap = st.slider(
                    "Max Hull Gap [m]", 0.0,
                    settings.MERGE_MAX_HULL_GAP_MAX,
                    value=settings.DEFAULT_BOX_MERGE_MAX_HULL_GAP, step=0.1,
                    disabled=not enable_merge, key="_w_box_merge_hull_gap",
                    help="凸包どうしの隙間の上限（足切り。重なっていれば 0）",
                )
            with box_merge_cols[4]:
                box_merge_min_frames = st.slider(
                    "Min Match Frames", 1,
                    settings.MERGE_MIN_MATCH_FRAMES_MAX,
                    value=settings.DEFAULT_BOX_MERGE_MIN_MATCH_FRAMES, step=1,
                    disabled=not enable_merge, key="_w_box_merge_min_frames",
                    help="何キーフレームで対応付けられたら結合するか",
                )

        with fitting_tab:
            def _method_labels(method: str) -> str:
                labels = [k for k, v in settings.BOXFIT_METHODS.items() if v == method]
                return ", ".join(labels) or "なし"

            st.caption(
                "手法はラベルごとに config の BOXFIT_METHODS で指定する"
                "（指定の無いラベルは convex_hull_moa）"
            )
            st.markdown("**Common**")
            boxfit_min_points = st.slider(
                "Min Points to fit Box", 1, settings.BOXFIT_MIN_POINTS_MAX,
                value=settings.BOXFIT_MIN_POINTS_DEFAULT, step=1,
                help=("当てはめに必要な点数の下限。届かないインスタンスは"
                      "ボックスを作らない（status=too_few_points）。"
                      "点群は残るので、フィルタ条件の見直しはできる。"
                      "**カメラ間結合の後、グローバルトラック単位で"
                      "フレームごとに数える**（深度点＋LiDAR 点の合計）"),
            )

            st.markdown("**convex_hull_moa**")
            st.caption("対象ラベル: " + _method_labels("convex_hull_moa"))
            angle_step_deg = st.slider(
                "Angle Step [deg]",
                settings.BOXFIT_ANGLE_STEP_DEG_MIN,
                settings.BOXFIT_ANGLE_STEP_DEG_MAX,
                value=settings.BOXFIT_ANGLE_STEP_DEG_DEFAULT, step=0.1,
                key="_w_boxfit_moa_angle_step",
                help=("BEV の凸包に対し、センサーから見たオクルージョン面積が"
                      "最小になる向きを探す。その向きの探索刻み（細かいほど遅い）"),
            )

            st.markdown("**Bottom Estimation**")
            by_bottom: dict[str, list[str]] = {}
            for _label, _method in settings.BOX_BOTTOM_ESTIMATIONS.items():
                by_bottom.setdefault(_method, []).append(_label)
            st.caption(
                "方式: " + " / ".join(f"{m}: {', '.join(ls)}" for m, ls in by_bottom.items())
                + "（config の BOX_BOTTOM_ESTIMATIONS で指定。指定の無いラベルは "
                "percentile）"
            )
            bottom_cols = st.columns(2)
            with bottom_cols[0]:
                z_percentile_low = st.slider(
                    "z_percentile", 0.0, 50.0,
                    value=settings.BOXFIT_Z_PERCENTILE_LOW_DEFAULT, step=0.5,
                    key="_w_boxfit_bottom_percentile",
                    help=("percentile 方式の底面を決める、点群の z の分位点。"
                          "ground 方式で地面点が足りないときもこれを使う"),
                )
                ground_radius = st.slider(
                    "Ground Estimation Radius [m]", 0.5,
                    settings.BOX_BOTTOM_GROUND_RADIUS_MAX,
                    value=settings.BOX_BOTTOM_GROUND_RADIUS_DEFAULT, step=0.5,
                    key="_w_boxfit_ground_radius",
                    help=("ground 方式で使う地面点の、箱の外形（BEV の矩形）からの"
                          "距離の上限。車体の下は LiDAR の影になるので、実際には"
                          "周囲の帯の地面点を使う"),
                )
            with bottom_cols[1]:
                min_ground_points = st.slider(
                    "Min Ground Points", 1,
                    settings.BOX_BOTTOM_MIN_GROUND_POINTS_MAX,
                    value=settings.BOX_BOTTOM_MIN_GROUND_POINTS_DEFAULT, step=1,
                    key="_w_boxfit_min_ground_points",
                    help=("ground 方式で、範囲内の地面点がこの数以下なら"
                          "percentile 方式に切り替える（遠方では地面点が疎）"),
                )
                ground_height_method = st.radio(
                    "Ground Height Method", settings.BOX_BOTTOM_GROUND_HEIGHT_METHODS,
                    index=settings.BOX_BOTTOM_GROUND_HEIGHT_METHODS.index(
                        settings.BOX_BOTTOM_GROUND_HEIGHT_METHOD_DEFAULT),
                    horizontal=True, key="_w_boxfit_ground_height_method",
                    help=("percentile: 地面点の z の分位点（下の Ground Percentile）/ "
                          "least_squares: 地面点に平面を最小二乗で当てはめ、"
                          "箱の XY 中心での高さ（坂道で手前の地面に偏らない）"),
                )
                ground_percentile = st.slider(
                    "Ground Percentile [%]", 0.0, 100.0,
                    value=settings.BOX_BOTTOM_GROUND_PERCENTILE_DEFAULT, step=5.0,
                    key="_w_boxfit_ground_percentile",
                    disabled=ground_height_method != "percentile",
                    help=("Ground Height Method=percentile のときの、地面点の z の"
                          "分位点。50 で中央値。歩道や縁石の点が混ざると路面より"
                          "高く出るので、中央値より低めにする"),
                )

            st.markdown("**Top Estimation**")
            z_percentile_high = st.slider(
                "z_percentile", 50.0, 100.0,
                value=settings.BOXFIT_Z_PERCENTILE_HIGH_DEFAULT, step=0.5,
                key="_w_boxfit_top_percentile",
                help=("上面を決める、点群の z の分位点。100 にすると"
                      "はみ出した 1 点で箱が縦に伸びる"),
            )

            # --- グローバルトラック単位の寸法補正 ---
            def _correction_text(methods: dict) -> str:
                grouped: dict[str, list[str]] = {}
                for _lb, _m in methods.items():
                    grouped.setdefault(str(_m) if _m else "none", []).append(_lb)
                return " / ".join(f"{m}: {', '.join(ls)}" for m, ls in grouped.items())

            st.markdown("**Orientation Estimation**")
            st.caption(
                "方式: " + _correction_text(settings.BOX_ORIENTATION_ESTIMATIONS)
                + "（config の BOX_ORIENTATION_ESTIMATIONS）。底面推定の後に AI モデルで"
                "向きを推定してボックスへ反映する。orient_anything_combined は長辺が"
                f"短辺の標準値 × {settings.ORIENT_ANYTHING_SWITCH_LENGTH_RATIO} 以上なら"
                "元のボックスの前後を選ぶだけ（config の ORIENT_ANYTHING_SWITCH_LENGTH_RATIO）。"
                "それ以外で 45〜135 度回るときは、先に長短辺を入れ替えてから回す"
            )
            st.markdown("**Orientation Correction**")
            st.caption(
                "方式: " + _correction_text(settings.BOX_ORIENTATION_CORRECTIONS)
                + "（config の BOX_ORIENTATION_CORRECTIONS）。高さ補正の後に、グローバルトラックの"
                "向きを DBSCAN でまとめ、最大クラスタ以外のフレームを前後のフレームから補間する"
                f"（eps {settings.BOX_ORIENTATION_DBSCAN_EPS_DEGREE} 度、"
                f"min_samples {settings.BOX_ORIENTATION_DBSCAN_MIN_SAMPLES}、"
                f"{settings.BOX_ORIENTATION_CORRECTION_MIN_FRAMES} フレーム未満のトラックは補正しない）"
            )
            st.caption(
                "以下はグローバルトラックの全フレームから共通の寸法を決めて当て直す"
                "（percentile: 全フレームの分位点 / default: DEFAULT_BOX_SIZES）"
            )
            size_min_frames = st.slider(
                "Min Frames for Size Correction", 1,
                settings.BOX_SIZE_CORRECTION_MIN_FRAMES_MAX,
                value=settings.BOX_SIZE_CORRECTION_MIN_FRAMES_DEFAULT, step=1,
                key="_w_boxfit_size_min_frames",
                help=("percentile 方式に必要なフレーム数。これ未満のグローバル"
                      "トラックは補正しない（分位点が意味を持たないため）"),
            )
            st.markdown("**Height Estimation**")
            st.caption("方式: " + _correction_text(settings.BOX_HEIGHT_CORRECTIONS)
                       + "（config の BOX_HEIGHT_CORRECTIONS）。底面を固定して上面を動かす")
            height_percentile = st.slider(
                "Height Percentile [%]", 0.0, 100.0,
                value=settings.BOX_HEIGHT_CORRECTION_PERCENTILE_DEFAULT, step=5.0,
                key="_w_boxfit_height_percentile",
                help="全フレームの箱の高さの分位点。各フレームは低めに出るので高めにする",
            )
            st.markdown("**Width Estimation**")
            st.caption("方式: " + _correction_text(settings.BOX_WIDTH_CORRECTIONS)
                       + "（config の BOX_WIDTH_CORRECTIONS）。見えている面を固定する")
            width_percentile = st.slider(
                "Width Percentile [%]", 0.0, 100.0,
                value=settings.BOX_WIDTH_CORRECTION_PERCENTILE_DEFAULT, step=5.0,
                key="_w_boxfit_width_percentile",
                help="全フレームの箱の幅の分位点。幅はノイズで大きくなりやすいので低めにする",
            )
            st.markdown("**Length Estimation**")
            st.caption("方式: " + _correction_text(settings.BOX_LENGTH_CORRECTIONS)
                       + "（config の BOX_LENGTH_CORRECTIONS）。見えている面を固定する")
            length_percentile = st.slider(
                "Length Percentile [%]", 0.0, 100.0,
                value=settings.BOX_LENGTH_CORRECTION_PERCENTILE_DEFAULT, step=5.0,
                key="_w_boxfit_length_percentile",
                help="全フレームの箱の長さの分位点。奥の面が見えないフレームは短く出るので高めにする",
            )

        with smoother_tab:
            st.caption(
                "ボックスの規定長と向きで結合したトラック（box_merged_track）ごとに、"
                "Kalman Smoother（Kalman Filter + RTS Smoother）で中心位置を平滑化し、"
                "静止 / 移動に応じて補正する。分割されたトラックを結合したものが global_track。"
                "観測ノイズ・プロセスノイズなどは config の TRACK_SMOOTHER_* で指定する"
            )
            smoother_cols = st.columns(2)
            with smoother_cols[0]:
                smoother_enabled = st.checkbox(
                    "Motion Correction", value=settings.TRACK_SMOOTHER_ENABLED_DEFAULT,
                    key="_w_smoother_enabled",
                    help=("Kalman Smoother によるトラック追跡と、それに基づく補正を行うか。"
                          "オフなら global_track_id は box_merged_track_id と同じ"),
                )
            with smoother_cols[1]:
                smoother_min_frames = st.slider(
                    "Min Frames to Smooth", 2, settings.TRACK_SMOOTHER_MIN_FRAMES_MAX,
                    value=settings.TRACK_SMOOTHER_MIN_FRAMES_DEFAULT, step=1,
                    key="_w_smoother_min_frames", disabled=not smoother_enabled,
                    help=("平滑化・静止判定の対象にするトラックの最小フレーム数。"
                          "これ未満のトラックは補正せず、結合の候補にだけする"),
                )
            st.markdown("**Kalman Smoother**")
            ks_cols = st.columns(2)
            with ks_cols[0]:
                smoother_outlier = st.slider(
                    "Outlier Threshold", 1.0, 30.0,
                    value=settings.TRACK_SMOOTHER_OUTLIER_THRESHOLD_DEFAULT, step=0.01,
                    key="_w_smoother_outlier", disabled=not smoother_enabled,
                    help=("平滑化で外れ値として除外するマハラノビス距離の二乗の閾値"
                          "（9.21 は自由度 2 の χ² の 99% 点）"),
                )
            with ks_cols[1]:
                smoother_num_iters = st.slider(
                    "Num Iters", 1, settings.TRACK_SMOOTHER_NUM_ITERS_MAX,
                    value=settings.TRACK_SMOOTHER_NUM_ITERS_DEFAULT, step=1,
                    key="_w_smoother_num_iters", disabled=not smoother_enabled,
                    help="外れ値を除いて平滑化し直す回数の上限",
                )
            st.markdown("**Static Detection**")
            sd_cols = st.columns(3)
            with sd_cols[0]:
                smoother_static_radius = st.slider(
                    "Static Radius [m]", 0.1, 5.0,
                    value=settings.TRACK_SMOOTHER_STATIC_RADIUS_DEFAULT, step=0.1,
                    key="_w_smoother_static_radius", disabled=not smoother_enabled,
                    help=("中心の中央値からの幅方向（ボックスの向きに垂直）のばらつき（"
                          f"{settings.TRACK_SMOOTHER_STATIC_SPREAD_PERCENTILE:.0f}% 分位）の上限。"
                          "見えている面が変わると中心が長さ方向に跳ぶので、長さ方向は見ない"),
                )
            with sd_cols[1]:
                smoother_static_displacement = st.slider(
                    "Static Max Displacement [m]", 0.1, 10.0,
                    value=settings.TRACK_SMOOTHER_STATIC_MAX_DISPLACEMENT_DEFAULT, step=0.1,
                    key="_w_smoother_static_displacement", disabled=not smoother_enabled,
                    help="正味の移動量（最初と最後の 3 分の 1 の中央値の位置の差）の上限",
                )
            with sd_cols[2]:
                smoother_static_speed = st.slider(
                    "Static Max Speed [m/s]", 0.0, 3.0,
                    value=settings.TRACK_SMOOTHER_STATIC_MAX_SPEED_DEFAULT, step=0.1,
                    key="_w_smoother_static_speed", disabled=not smoother_enabled,
                    help="平滑化で推定した速さの中央値の上限",
                )
            st.markdown("**Stable Track Correction**")
            stc_cols = st.columns(4)
            with stc_cols[0]:
                smoother_static_link = st.slider(
                    "Static Link Distance [m]", 0.1, 5.0,
                    value=settings.TRACK_SMOOTHER_STATIC_LINK_DISTANCE_DEFAULT, step=0.1,
                    key="_w_smoother_static_link", disabled=not smoother_enabled,
                    help="静止トラック同士を結合するときの、中央値の位置の距離の上限",
                )
            with stc_cols[1]:
                smoother_static_bottom = st.slider(
                    "Static Bottom Percentile [%]", 0.0, 100.0,
                    value=settings.TRACK_SMOOTHER_STATIC_BOTTOM_PERCENTILE_DEFAULT, step=5.0,
                    key="_w_smoother_static_bottom", disabled=not smoother_enabled,
                    help=("静止トラックの底面の高さ（グローバル座標の z）として取る分位点。"
                          "縦列駐車では周囲の地面判定が高く出て浮きがちなので低めにする"),
                )
            with stc_cols[2]:
                smoother_track_orient = st.slider(
                    "Track Orientation Diff Threshold [deg]", 0.0, 90.0,
                    value=settings.TRACK_SMOOTHER_TRACK_ORIENT_DIFF_DEFAULT, step=1.0,
                    key="_w_smoother_track_orient", disabled=not smoother_enabled,
                    help="トラックの角度の中央値とのずれが、これ以上のフレームを補正の候補にする",
                )
            with stc_cols[3]:
                smoother_neighbor_orient = st.slider(
                    "Neighbor Orientation Diff Threshold [deg]", 0.0, 90.0,
                    value=settings.TRACK_SMOOTHER_NEIGHBOR_ORIENT_DIFF_DEFAULT, step=1.0,
                    key="_w_smoother_neighbor_orient", disabled=not smoother_enabled,
                    help=("周囲の静止車両の角度の中央値（前後は区別しない）とのずれがこれ以上なら"
                          "補正する（周囲の車と揃っているフレームは直さない）。範囲は"
                          f"前後 {settings.STABLE_TRACK_ORIENT_SEARCH_LENGTH} m・"
                          f"左右 {settings.STABLE_TRACK_ORIENT_SEARCH_WIDTH} m"),
                )
            st.markdown("**Moving Track Merge**")
            smoother_max_gap = st.slider(
                "Max Link Gap [s]", 0.0, 10.0,
                value=settings.TRACK_SMOOTHER_MAX_LINK_GAP_DEFAULT, step=0.5,
                key="_w_smoother_max_gap", disabled=not smoother_enabled,
                help="先に終わるトラックの終了から、後から始まるトラックの開始までの時間差の上限",
            )
            st.markdown("**Moving Track Correction**")
            smoother_correct_position = st.checkbox(
                "Moving Position Correction",
                value=settings.TRACK_SMOOTHER_CORRECT_MOVING_POSITION_DEFAULT,
                key="_w_smoother_correct_position", disabled=not smoother_enabled,
                help=("移動トラックの中心を平滑化した位置へ修正するか。nuScenes では"
                      "修正したフレームの誤差が悪化したので既定はオフ"),
            )
            mtc_cols = st.columns(3)
            with mtc_cols[0]:
                smoother_min_shift = st.slider(
                    "Min Position Correction [m]", 0.0, 3.0,
                    value=settings.TRACK_SMOOTHER_MIN_POSITION_CORRECTION_DEFAULT, step=0.1,
                    key="_w_smoother_min_shift",
                    disabled=not (smoother_enabled and smoother_correct_position),
                    help=("位置を修正する最小のずれ（ユークリッド距離）。マハラノビス距離の"
                          f"二乗が {settings.TRACK_SMOOTHER_POSITION_GATE} を超え、かつこれを"
                          "超えたフレームを平滑化した位置へ移す"),
                )
            with mtc_cols[1]:
                smoother_min_speed = st.slider(
                    "Min Speed for Heading [m/s]", 0.0, 10.0,
                    value=settings.TRACK_SMOOTHER_MIN_SPEED_HEADING_DEFAULT, step=0.5,
                    key="_w_smoother_min_speed", disabled=not smoother_enabled,
                    help="速度の向きで角度を修正する最低の速さ（低速では速度の向きが不安定）",
                )
            with mtc_cols[2]:
                smoother_heading_diff = st.slider(
                    "Heading Diff Threshold [deg]", 0.0, 180.0,
                    value=settings.TRACK_SMOOTHER_HEADING_DIFF_DEFAULT, step=1.0,
                    key="_w_smoother_heading_diff", disabled=not smoother_enabled,
                    help="速度の向きとボックスの角度の差が、これ以上なら速度の向きに修正する",
                )

mask_params = {
    "dilation": int(mask_dilation), "erosion": int(mask_erosion),
    # 小物体（短辺が閾値以下）は収縮を弱める
    "small_mask_short_side": int(small_mask_short_side),
    "small_mask_erosion_ratio": float(small_mask_erosion_ratio),
}
# 結合しない場合は空の dict を渡す（推論側が結合を飛ばす）
merge_params = {
    "method": settings.DEFAULT_MERGE_METHOD,
    "label_match": merge_label_match,
    "overlap_threshold": float(merge_overlap),
    "max_hull_gap": float(merge_hull_gap),
    "min_match_frames": int(merge_min_frames),
    "max_same_camera_gap": int(merge_same_cam_gap),
    # ボックスの規定長と向きによる結合（角度補正の後。global_track_id を決める）
    "box_orient": {
        "labels": list(settings.BOX_ORIENT_MERGE_LABELS),
        "orientation_diff_deg": float(box_merge_orient_diff),
        # 長さの上限 = 規定長 × length_ratios[ラベル] × length_ratio_scale
        "length_ratios": {label: float(settings.LENGTH_RATIO_THRESHOLD.get(label, 1.0))
                          for label in settings.BOX_ORIENT_MERGE_LABELS},
        "length_ratio_scale": float(box_merge_length_scale),
        "width_ratio": float(box_merge_width_ratio),
        "max_hull_gap": float(box_merge_hull_gap),
        "min_match_frames": int(box_merge_min_frames),
    },
} if enable_merge else {}
box_fitting_params = {
    # ラベルごとの手法と、手法ごとの設定
    "methods": dict(settings.BOXFIT_METHODS),
    "convex_hull_moa": {"angle_step_deg": float(angle_step_deg)},
    # ラベルごとの想定サイズ (length, width, height)。
    # 距離フィルタ（long_side）の長辺に使う
    "box_sizes": {k: [float(x) for x in v]
                  for k, v in settings.DEFAULT_BOX_SIZES.items()},
    # 上面と（percentile 方式の）底面の分位点
    "z_percentiles": [float(z_percentile_low), float(z_percentile_high)],
    # 底面の推定（ラベルごとの方式と ground 方式の設定）
    "bottom": {
        "methods": dict(settings.BOX_BOTTOM_ESTIMATIONS),
        "ground_radius": float(ground_radius),
        "min_ground_points": int(min_ground_points),
        "ground_height_method": str(ground_height_method),
        "ground_percentile": float(ground_percentile),
    },
    # グローバルトラック単位の寸法補正
    "size_correction": {
        "height": {"methods": dict(settings.BOX_HEIGHT_CORRECTIONS),
                   "percentile": float(height_percentile)},
        "width": {"methods": dict(settings.BOX_WIDTH_CORRECTIONS),
                  "percentile": float(width_percentile)},
        "length": {"methods": dict(settings.BOX_LENGTH_CORRECTIONS),
                   "percentile": float(length_percentile)},
        "min_frames": int(size_min_frames),
    },
    # 当てはめに使う点数の下限。結合後のグローバルトラック単位で判定する
    "min_points": int(boxfit_min_points),
    # AI モデルによる向きの再推定（底面推定の後・寸法補正の前にボックスへ反映）
    "orientation": {
        "methods": dict(settings.BOX_ORIENTATION_ESTIMATIONS),
        "switch_length_ratio": float(settings.ORIENT_ANYTHING_SWITCH_LENGTH_RATIO),
        "inaccurate_threshold_deg": float(settings.ORIENT_INACCURATE_THRESHOLD),
        # グローバルトラックの全フレームを考慮した角度補正
        "correction": {
            "methods": dict(settings.BOX_ORIENTATION_CORRECTIONS),
            "eps_deg": float(settings.BOX_ORIENTATION_DBSCAN_EPS_DEGREE),
            "min_samples": int(settings.BOX_ORIENTATION_DBSCAN_MIN_SAMPLES),
            "min_frames": int(settings.BOX_ORIENTATION_CORRECTION_MIN_FRAMES),
        },
    },
    # 動き（静止 / カルマンスムーザー）に応じた補正（global_track_id を決める）
    "track_smoother": {
        "enabled": bool(smoother_enabled),
        "min_frames": int(smoother_min_frames),
        "outlier_threshold": float(smoother_outlier),
        "num_iters": int(smoother_num_iters),
        "initial_velocity_var": float(settings.TRACK_SMOOTHER_INITIAL_VELOCITY_VAR),
        "measurement_noise": {k: {a: [float(x) for x in c] for a, c in v.items()}
                              for k, v in settings.TRACK_SMOOTHER_MEASUREMENT_NOISE.items()},
        "process_noise": {k: float(v) for k, v in settings.TRACK_SMOOTHER_PROCESS_NOISE.items()},
        "static_radius": float(smoother_static_radius),
        "static_spread_percentile": float(settings.TRACK_SMOOTHER_STATIC_SPREAD_PERCENTILE),
        "static_max_displacement": float(smoother_static_displacement),
        "static_max_speed": float(smoother_static_speed),
        "static_link_distance": float(smoother_static_link),
        "static_bottom_percentile": float(smoother_static_bottom),
        "track_orient_diff_deg": float(smoother_track_orient),
        "neighbor_orient_diff_deg": float(smoother_neighbor_orient),
        "search_length": float(settings.STABLE_TRACK_ORIENT_SEARCH_LENGTH),
        "search_width": float(settings.STABLE_TRACK_ORIENT_SEARCH_WIDTH),
        "max_link_gap": float(smoother_max_gap),
        "link_threshold_4d": float(settings.TRACK_SMOOTHER_LINK_THRESHOLD_4D),
        "link_threshold_2d": float(settings.TRACK_SMOOTHER_LINK_THRESHOLD_2D),
        "correct_moving_position": bool(smoother_correct_position),
        "position_gate": float(settings.TRACK_SMOOTHER_POSITION_GATE),
        "min_position_correction": float(smoother_min_shift),
        "min_speed_heading": float(smoother_min_speed),
        "heading_diff_deg": float(smoother_heading_diff),
    },
    # L 字フィルタの共通設定（深度・LiDAR ごとの設定は各 params の lshape_*）
    "lshape": {
        "enabled": bool(lshape_enabled),
        "labels": list(settings.LSHAPE_FILTER_LABELS),
        "angle_step_deg": float(settings.LSHAPE_ANGLE_STEP_DEG),
        "adjust_range_deg": float(settings.LSHAPE_ADJUST_RANGE_DEG),
        "adjust_step_deg": float(settings.LSHAPE_ADJUST_STEP_DEG),
        "boundary_quantile": float(settings.LSHAPE_BOUNDARY_QUANTILE),
        "support_band": float(lshape_support_band),
        "violation_weight": float(lshape_violation_weight),
    },
    # 距離フィルタ（L 字フィルタの直後、深度と LiDAR に別々に適用）
    "distance_filter": {
        "methods": dict(settings.DISTANCE_FILTER_METHODS),
        "quantile": float(distance_quantile),
        "margin": float(distance_margin),
        "dbscan_eps": float(distance_dbscan_eps),
        "dbscan_min_samples": int(distance_dbscan_min),
    },
}
depth_params = {
    # Pose-conditioned モデルのときだけ送る
    **({
        "window_size": int(depth_window_size),
        "stride": min(int(depth_window_stride), int(depth_window_size)),
    } if depth_pose_conditioned else {}),
    "ror_nb_points": int(depth_ror_nb), "ror_radius": float(depth_ror_radius),
    "dbscan_eps": float(depth_dbscan_eps), "dbscan_min_samples": int(depth_dbscan_min),
    # 小物体の ROR nb_points / DBSCAN min_samples にかける倍率（深度のみ）
    "small_mask_nb_points_ratio": float(small_mask_nb_ratio),
    # L 字フィルタ（深度）
    "lshape_bin_deg": float(depth_lshape_bin),
    "lshape_quantile": float(depth_lshape_quantile),
    "lshape_margin_min": float(depth_lshape_margin_min),
    "lshape_margin_ratio": float(depth_lshape_margin_ratio),
}
lidar_params = {
    "min_points": int(min_lidar_points),
    # これ以上の LiDAR 点があるインスタンスは深度点群を使わない
    "max_points_for_depth": int(max_lidar_for_depth),
    # 深度補正（最終の補正）の対応の取り方
    "min_correspondences": int(min_correspondences),
    "correspondence_radius": int(settings.DEPTH_CORRECTION_NEIGHBOR_RADIUS_PX),
    # LiDAR を基準に深度点群を補正する方式。run に記録するため lidar_params に入れる
    "depth_correction": depth_correction_method,
    "ror_nb_points": int(lidar_ror_nb), "ror_radius": float(lidar_ror_radius),
    "dbscan_eps": float(lidar_dbscan_eps), "dbscan_min_samples": int(lidar_dbscan_min),
    # L 字フィルタ（LiDAR）
    "lshape_bin_deg": float(lidar_lshape_bin),
    "lshape_quantile": float(lidar_lshape_quantile),
    "lshape_margin": float(lidar_lshape_margin),
}

# ------------------------------------------------------------------
# Run / progress
# ------------------------------------------------------------------


def _merge_partial(items: list[dict]) -> None:
    """部分結果を種別ごとに積む."""
    store = st.session_state[RESULTS]
    for item in items:
        store.setdefault(item["kind"], []).append(item["data"])


def _save_completed_job(job: dict) -> None:
    """完了したジョブを、作成済みの run へ書き込む."""
    params_id = st.session_state.get(PENDING_RUN)
    if not params_id:
        st.error("保存先の run が見つかりません。")
        return
    store = st.session_state[RESULTS]
    try:
        created = finalize_run(
            dataset_id, scene_token, params_id, job=job,
            depth_estimations=store.get("depth", []),
            lidar_pointclouds=store.get("lidar", []),
            box_fittings=store.get("box", []),
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"結果の保存に失敗しました: {exc}")
        return

    st.session_state[VIEW_RUN_ID] = params_id
    st.session_state[VIEW_MANUAL] = False
    st.session_state.pop(PENDING_RUN, None)
    clear_caches()
    if created:
        st.toast(f"3D ボックスを {created} 件生成しました")


def render_orientation_status(
    params_id: str, num_arrows: int, *, run_has_orientation: bool,
    applied_in_pipeline: bool = False,
) -> None:
    """向き推定の件数表示と、実行ボタン（表示中の run に対して推定する）.

    Box Fitting の実行時に推定・反映した run ではボタンを出さない
    （後から推定し直すと、記録だけが置き換わりボックスと食い違うため）
    """
    if applied_in_pipeline:
        st.caption(f"Orientation Estimation: このサンプルで {num_arrows} 件"
                   "（Box Fitting の実行時に推定し、ボックスへ反映済み）")
        return
    info_col, button_col = st.columns([4, 1])
    with info_col:
        if run_has_orientation:
            st.caption(f"Orientation Estimation: このサンプルで {num_arrows} 件")
        else:
            st.caption("この run は向き推定を実行していません。"
                       "右のボタンで推定できます（ボックスには反映しません）")
    with button_col:
        label = ("Re-run Orientation Estimation" if run_has_orientation
                 else "Run Orientation Estimation")
        if not st.button(label, key="_w_bf_orientation_run"):
            return
    if not is_available():
        st.error("推論サーバーに接続できません。")
        return
    progress = st.progress(0.0, text="向き推定を開始しています...")

    def _on_progress(job: dict) -> None:
        progress.progress(
            min(job["progress"], 1.0),
            text=f"{job['processed']}/{job['total']}  {job['message']}",
        )

    try:
        result = run_orientation_estimation(
            scene_token, params_id, dataset["dataroot"], on_progress=_on_progress,
        )
    except InferenceServerError as exc:
        st.error(str(exc))
        return
    if result["status"] != "succeeded":
        st.error(result.get("error") or f"向き推定が {result['status']} で終了しました")
        return
    clear_caches()
    st.toast(f"向きを {result['num_estimated']}/{result['num_groups']} 件推定しました")
    st.rerun()


with param_col:
    with st.container(border=True):
        st.caption(
            f"model={depth_model} / "
            f"tracking={next(r['nbr_instances'] for r in tracking_runs if r['id']==selected_tracking_id)} inst / "
            f"use_lidar={use_lidar} / sweeps={num_lidar_sweeps} / "
            f"closing={mask_dilation}-{mask_erosion}"
        )
        run_col, cancel_col, status_col = st.columns([1, 1, 3])

        with run_col:
            if st.button("Run Inference", type="primary",
                         disabled=bool(st.session_state.get(JOB_ID))):
                if not is_available():
                    st.error("推論サーバーに接続できません。")
                else:
                    try:
                        # 深度マップと LiDAR の書き込み先を決めるため、
                        # 推論を投げる前に run を作って id を確定させる
                        params_id = create_pending_run(
                            dataset_id, scene_token,
                            tracking_run_id=selected_tracking_id,
                            model_name=depth_model,
                            use_lidar=bool(use_lidar),
                            num_lidar_sweeps=int(num_lidar_sweeps),
                            mask_params=mask_params, depth_params=depth_params,
                            lidar_params=lidar_params,
                            box_fitting_params=box_fitting_params,
                            merge_params=merge_params,
                        )
                        payload = build_boxfitting_payload(
                            dataset_id, scene_token, dataset["dataroot"],
                            params_id=params_id,
                            tracking_run_id=selected_tracking_id,
                            use_lidar=bool(use_lidar),
                            num_lidar_sweeps=int(num_lidar_sweeps),
                            mask_params=mask_params, depth_params=depth_params,
                            lidar_params=lidar_params,
                            box_fitting_params=box_fitting_params,
                            merge_params=merge_params,
                            depth_model=depth_model,
                            stub_delay_sec=settings.BOXFIT_STUB_DELAY_SEC,
                        )
                        job = submit_boxfitting(payload)
                        S.set_selection(JOB_ID, job["job_id"])
                        st.session_state[PENDING_RUN] = params_id
                        st.session_state[RESULTS] = {"depth": [], "lidar": [], "box": []}
                        st.session_state[PARTIAL_SINCE] = 0
                        st.rerun()
                    except (InferenceServerError, ValueError) as exc:
                        st.error(str(exc))

        with cancel_col:
            if st.session_state.get(JOB_ID):
                if st.button("Cancel"):
                    try:
                        cancel_boxfitting_job(st.session_state[JOB_ID])
                    except InferenceServerError as exc:
                        st.warning(str(exc))

        @st.fragment(run_every=1.0)
        def progress_area() -> None:
            job_id = st.session_state.get(JOB_ID)
            if not job_id:
                store = st.session_state[RESULTS]
                if any(store.values()):
                    st.caption(
                        f"depth {len(store['depth'])} / lidar {len(store['lidar'])} "
                        f"/ box {len(store['box'])}"
                    )
                return
            try:
                job = get_boxfitting_job(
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
            st.caption(f"status={job['status']} / {job['elapsed_sec']:.1f}s")

            if job["status"] in ("succeeded", "failed", "cancelled"):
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
# manual は run と別物なので、ラジオボタンの選択肢では run の id と重ならない印を使う
MANUAL_OPTION = "__manual__"


def _enter_manual_mode() -> None:
    st.session_state[S.BOXFIT_MANUAL_MODE] = True
    # 編集を終えて戻ったときは、各タブに manual を表示する
    st.session_state[VIEW_MANUAL] = True
    st.session_state.pop(S.BOXFIT_MANUAL_EDIT, None)
    st.session_state.pop(S.BOXFIT_MANUAL_SELECTED, None)


with param_col:
    runs = list_boxfitting_runs(dataset_id, scene_token)
    manual_summary = manual_svc.summarize(dataset_id, scene_token)
    has_manual = manual_summary["nbr_samples"] > 0
    if runs or has_manual:
        n_items = len(runs) + (1 if has_manual else 0)
        with st.expander(f"保存済みの推論結果（{n_items} 件）", expanded=False):
            current = st.session_state.get(VIEW_RUN_ID)
            viewing_manual = bool(st.session_state.get(VIEW_MANUAL)) and has_manual

            def _manual_label() -> str:
                by = manual_summary["by_status"]
                updated = manual_summary["updated_at"]
                updated_s = f"  更新 {updated.strftime('%m-%d %H:%M:%S')}" if updated else ""
                # manual は run と別物なので、色と絵文字で目立たせる
                mark = "★ " if viewing_manual else ""
                return (f"{mark}:orange-background[**✏️ manual編集**]  "
                        f"{manual_summary['nbr_samples']} samples / "
                        f"{manual_summary['nbr_boxes']} boxes  "
                        f"reviewed {by.get('reviewed', 0) + by.get('approved', 0)}"
                        f"/{manual_summary['nbr_samples']}{updated_s}")

            def _run_label(run: dict) -> str:
                mark = "★ " if run["id"] == current and not viewing_manual else ""
                refs = " / manual参照" if run["nbr_manual_samples"] else ""
                return (f"{mark}{run['started_at'].strftime('%m-%d %H:%M:%S')}  "
                        f"[{run['status']}]  {run['nbr_fitted']}/{run['nbr_box_fittings']} fitted  "
                        f"ann {run['nbr_annotations']}  lidar={run['use_lidar']}  {run['model_name']}"
                        f"{refs}"
                        # tools/check_depth_boxfitting.py の --run に渡す ID
                        f"  run={run['id']}")

            options = ([MANUAL_OPTION] if has_manual else []) + [r["id"] for r in runs]
            labels = {r["id"]: _run_label(r) for r in runs}
            if has_manual:
                labels[MANUAL_OPTION] = _manual_label()
            # manual があればそれを既定の選択肢にする
            default_option = MANUAL_OPTION if has_manual else current
            selected_run = st.radio(
                "表示する run", options,
                index=options.index(default_option) if default_option in options else 0,
                format_func=lambda rid: labels[rid],
                # manual の有無で選択肢が変わる。キーを分けて、manual ができたら
                # 既定（manual）から選び直させる
                key=f"_w_boxfit_run_select_{int(has_manual)}",
            )
            selected_is_manual = selected_run == MANUAL_OPTION
            target = None if selected_is_manual else next(
                r for r in runs if r["id"] == selected_run
            )
            running = bool(st.session_state.get(JOB_ID))
            show_col, manual_col, delete_col = st.columns(3)
            with show_col:
                # manual を選んでいれば、各タブに manual のボックスを表示する
                # （点群は manual の引き継ぎ元の run のもの）
                shown = viewing_manual if selected_is_manual else (
                    not viewing_manual and selected_run == current)
                if st.button("この run を表示", width="content", disabled=shown):
                    if selected_is_manual:
                        st.session_state[VIEW_MANUAL] = True
                    else:
                        st.session_state[VIEW_RUN_ID] = selected_run
                        st.session_state[VIEW_MANUAL] = False
                    st.rerun()
            with manual_col:
                # manual 編集には、manual を選んでいるとき、または
                # manual が無いシーンで run を選んでいるときだけ入れる
                if selected_is_manual:
                    if st.button("manual編集", type="primary", width="content",
                                 disabled=running):
                        _enter_manual_mode()
                        st.rerun()
                elif not has_manual:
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
                            clear_caches()
                            _enter_manual_mode()
                            st.rerun()
            with delete_col:
                # manual の削除は manual 編集モードの Delete Scene Boxes で行う
                if target is not None:
                    if target["nbr_annotations"]:
                        st.warning(
                            f"この run は 3D アノテーションを {target['nbr_annotations']} 件"
                            "生成しています。削除すると一緒に消えます。"
                        )
                    blocked = bool(target["nbr_manual_samples"])
                    if blocked:
                        st.info(manual_ref_block_message(target["nbr_manual_samples"]))
                    if st.button("削除", width="content", disabled=blocked):
                        delete_run(selected_run)
                        if current == selected_run:
                            st.session_state.pop(VIEW_RUN_ID, None)
                        clear_caches()
                        st.rerun()

# ------------------------------------------------------------------
# Sample selection / map
# ------------------------------------------------------------------
with param_col:
    sample_options = list(range(len(samples))) or [0]
    if (W_SAMPLE not in st.session_state
            or st.session_state[W_SAMPLE] not in sample_options):
        st.session_state[W_SAMPLE] = sample_options[len(sample_options) // 2]
    selected_sample_idx = st.select_slider(
        "Select Sample", options=sample_options, key=W_SAMPLE,
    )

with map_col:
    render_scene_waypoint_view(
        dataset_id, dataset["dataroot"], scene["token"],
        title=scene["name"], highlight_index=selected_sample_idx,
        height=320, show_sample_info=False,
    )

# ------------------------------------------------------------------
# 表示用データの準備
# ------------------------------------------------------------------
st.divider()

view_run_id = st.session_state.get(VIEW_RUN_ID)
selected_sample = samples[selected_sample_idx]

# manual を表示するときは、ボックスを manual から、点群を manual の引き継ぎ元の run から読む
view_manual = (bool(st.session_state.get(VIEW_MANUAL))
               and manual_svc.has_manual(dataset_id, scene_token))
manual_state: dict = {}
manual_boxes_by_sample: dict[str, list[dict]] = {}
if view_manual:
    manual_state = manual_svc.view_state(dataset_id, scene_token)
    view_run_id = manual_state["source_params_id"]
    manual_boxes_by_sample = manual_svc.load_boxes(dataset_id, scene_token)
manual_sample_boxes = manual_boxes_by_sample.get(selected_sample["token"], [])
manual_items = manual_fit_items(manual_sample_boxes)

depth_info = load_depth_estimations(view_run_id) if view_run_id else {}
lidar_info = load_lidar_pointclouds(view_run_id) if view_run_id else {}

# このサンプルのカメラフレーム
frames = [
    f for f in list_frames_by_scene(dataset_id, scene_token)
    if f["modality"] == "camera" and f["sample_token"] == selected_sample["token"]
]
frames_by_channel = {f["channel"]: f for f in frames}
frame_tokens = tuple(f["token"] for f in frames)
channel_of_frame = {f["token"]: f["channel"] for f in frames}

# 基準センサーの ego_pose。パイプラインが点群を揃えている座標系はこれ。
# 表示でも同じ基準に揃えないと、カメラごとの時刻差ぶん（自車 10 m/s・
# 時刻差 25 ms で 0.25 m）ずれて、継ぎ目が実際より悪く見える
reference_ego_pose = next(
    (
        f["ego_pose"] for f in list_frames_by_scene(dataset_id, scene_token)
        if f["sample_token"] == selected_sample["token"]
        and f["channel"] == settings.EGO_REFERENCE_CHANNEL and f.get("ego_pose")
    ),
    None,
)

if view_manual:
    st.info("✏️ manual のボックスを表示しています（点群・深度は manual の引き継ぎ元の run のもの）"
            + ("" if view_run_id else "。引き継ぎ元の run が削除されているため、点群は表示しません"))

(depth_tab_view, pointcloud_tab_view, fitting_tab_view, smoother_tab_view,
 cam_tab_view) = st.tabs(
    ["Depth Estimation", "PointCloud", "Box Fitting", "Track Smoother", "Box on Cam"]
)

# ------------------------------------------------------------------
# Depth Estimation タブ
# ------------------------------------------------------------------
with depth_tab_view:
    view_col, opt_col = st.columns([8, 1])

    with opt_col:
        render_sample_token(selected_sample["token"])
        S.init_sticky(W_SHOW_MASKS, OPT_SHOW_MASKS, MASK_MODES[0])
        show_masks = st.radio(
            "Show masks", MASK_MODES, key=W_SHOW_MASKS,
            on_change=S.sync_sticky, args=(W_SHOW_MASKS, OPT_SHOW_MASKS),
        )
        S.init_sticky(W_MASK_COLOR, OPT_MASK_COLOR, COLOR_MODE_LABEL)
        mask_color_mode = st.radio(
            "Mask Color", COLOR_MODES, key=W_MASK_COLOR,
            on_change=S.sync_sticky, args=(W_MASK_COLOR, OPT_MASK_COLOR),
        )
        S.init_sticky(W_INST_TEXT, OPT_INST_TEXT, TEXT_MODE_NONE)
        inst_text_mode = st.radio(
            "Instance text", INSTANCE_TEXT_MODES, key=W_INST_TEXT,
            on_change=S.sync_sticky, args=(W_INST_TEXT, OPT_INST_TEXT),
        )

    # マスクの供給元。Original はトラッキング結果、Closed は Box Fitting の保存値。
    #
    # NOTE: トラッキングのマスクは**元画像の解像度**（1600x900）だが、
    # 深度画像は DA3 の出力解像度（例 800x450）。
    # そのまま重ねると draw_instances が解像度不一致でスキップし、
    # 何も表示されない。深度側の解像度へ合わせてから渡すこと。
    depth_size_by_frame = {
        token: (info["depth_height"], info["depth_width"])
        for token, info in depth_info.items()
        if info.get("depth_height") and info.get("depth_width")
    }

    def _fit_to_depth(token: str, instances: list[dict]) -> list[dict]:
        """マスクと外接矩形を深度画像の解像度へ合わせる."""
        size = depth_size_by_frame.get(token)
        if size is None:
            return []
        height, width = size
        resolved = []
        for inst in instances:
            rle = inst.get("mask_rle")
            if not rle:
                continue
            resized = resize_rle(rle, height, width)
            xmin, ymin, xmax, ymax = rle_bbox(resized)
            resolved.append({
                **inst, "mask_rle": resized,
                "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
            })
        return resolved

    instances_by_frame: dict[str, list[dict]] = {}
    if show_masks == "Original":
        run = next((r for r in runs if r["id"] == view_run_id), None) if view_run_id else None
        tracking_id = run["instance_tracking_2d_params_id"] if run else None
        if tracking_id:
            raw = load_tracking_run_instances(tracking_id)
            instances_by_frame = {
                token: _fit_to_depth(token, preferred_instances(insts))
                for token in frame_tokens
                if (insts := raw.get(token))
            }
    elif show_masks == "Closed" and view_run_id:
        fittings = load_box_fittings(
            view_run_id, frame_tokens, include_mask=True
        )
        for token, items in fittings.items():
            # クロージング後のマスクは深度解像度で保存されているが、
            # 保存倍率を変えた過去 run もありうるので同じ経路で合わせる
            instances_by_frame[token] = _fit_to_depth(token, [
                {**fit, "mask_rle": fit.get("mask_rle_closed")} for fit in items
            ])

    items = []
    for sensor in cam_sensors:
        frame = frames_by_channel.get(sensor["channel"])
        info = depth_info.get(frame["token"]) if frame else None
        image = None
        if info and info.get("depth_path"):
            depth = load_depth_map(info["depth_path"])
            if depth is not None:
                image = colorize_depth(depth)
        items.append({
            "channel": sensor["channel"],
            "image": image,
            "instances": (
                instances_by_frame.get(frame["token"], []) if frame else []
            ),
        })

    with opt_col:
        keys = sorted({
            (str(i["track_id"]) if mask_color_mode == COLOR_MODE_TRACK
             else str(i["label"]))
            for item in items for i in item["instances"]
        })
        if keys and show_masks != "None":
            enabled_keys = render_label_legend(
                keys,
                key_prefix=("boxfit_legend_track"
                            if mask_color_mode == COLOR_MODE_TRACK
                            else "boxfit_legend_label"),
                color_fn=(color_for_track
                          if mask_color_mode == COLOR_MODE_TRACK
                          else color_for_label),
                header=("Track IDs" if mask_color_mode == COLOR_MODE_TRACK
                        else "Labels"),
            )
        else:
            enabled_keys = None

    def _draw(image, instances):
        shown = [
            i for i in instances
            if enabled_keys is None or (
                (str(i["track_id"]) if mask_color_mode == COLOR_MODE_TRACK
                 else str(i["label"])) in enabled_keys
            )
        ]
        return draw_instances(
            image, shown, color_mode=mask_color_mode,
            box_mode="None", text_mode=inst_text_mode,
        )

    with view_col:
        if not view_run_id:
            st.info("保存済みの推論結果がありません。Run Inference を実行してください。")
        else:
            render_depth_grid(
                items, columns=2,
                draw_fn=_draw if show_masks != "None" else None,
            )

# ------------------------------------------------------------------
# PointCloud タブ
# ------------------------------------------------------------------
with pointcloud_tab_view:
    view_col, opt_col = st.columns([8, 1])

    with opt_col:
        render_sample_token(selected_sample["token"])
        show_raw_lidar = st.checkbox(
            "Raw LiDAR", value=settings.SHOW_RAW_LIDAR,
            key="_w_pc_raw_lidar",
        )
        show_ground = st.checkbox(
            "LiDAR Ground", value=settings.SHOW_RAW_LIDAR_GROUND,
            key="_w_pc_ground",
        )
        run_info = next((r for r in runs if r["id"] == view_run_id), None) if view_run_id else None
        # use_lidar=False の run にはインスタンスごとの LiDAR 点群が無い
        has_lidar_instances = bool(run_info and run_info["use_lidar"])
        show_lidar_instances = st.checkbox(
            "LiDAR Instances", value=has_lidar_instances,
            # **key に run を含める。** 固定キーだと、LiDAR ありの run で
            # チェックした状態が LiDAR なしの run へ持ち越され、
            # 無効化されたまま前の run の点群が表示され続ける。
            # run ごとに別ウィジェットにすれば、切り替え時に既定値へ戻る
            key=f"_w_pc_lidar_inst_{view_run_id}",
            disabled=not has_lidar_instances,
            help=None if has_lidar_instances else "この run は Use LiDAR=False で実行されています",
        )
        # 状態が残った場合の保険。無効な run では必ず表示しない
        show_lidar_instances = show_lidar_instances and has_lidar_instances
        show_raw_depth = st.checkbox(
            "Raw Depth", value=settings.SHOW_RAW_DEPTH_POINTCLOUD,
            key="_w_pc_raw_depth",
        )
        show_depth_instances = st.checkbox(
            "Depth Instances", value=True, key="_w_pc_depth_inst",
        )

        # 保存済みの点群は最終段階（距離フィルタ後）だけ。途中段階を選ぶと、
        # 推論時と同じパラメータで自動的に再計算して表示する。
        # 既定は最終段階。名前を変えた古い選択肢が残っていたら戻す
        for _key in (W_PC_POINTS, OPT_PC_POINTS):
            if st.session_state.get(_key) not in (None, *POINTS_MODES):
                st.session_state.pop(_key, None)
        S.init_sticky(W_PC_POINTS, OPT_PC_POINTS, POINTS_MODE_FINAL)
        # manual 表示中は run の途中段階を出さない（保存値＝当てはめに使った点群、補正後）
        points_mode = POINTS_MODE_FINAL if view_manual else st.radio(
            "Instance Points", POINTS_MODES, key=W_PC_POINTS,
            on_change=S.sync_sticky, args=(W_PC_POINTS, OPT_PC_POINTS),
            help=("外れ値除去（ROR / DBSCAN）・L 字フィルタ・距離フィルタの"
                  "適用前後を切り替える。"
                  "保存済みの点群は距離フィルタ後（当てはめに使ったもの）。"
                  "それ以外を選ぶと、推論時と同じパラメータで再計算して表示する"
                  "（Filter Params で Apply した後はその値で再計算する）"),
        )

        S.init_sticky(W_PC_DEPTH_INST, OPT_PC_DEPTH_INST, DEPTH_INSTANCE_CORRECTED)
        depth_instance_mode = DEPTH_INSTANCE_CORRECTED if view_manual else st.radio(
            "Depth Instance", DEPTH_INSTANCE_MODES, key=W_PC_DEPTH_INST,
            on_change=S.sync_sticky, args=(W_PC_DEPTH_INST, OPT_PC_DEPTH_INST),
            help=("深度点群を補正前（raw）と、LiDAR を基準に補正した後"
                  "（LiDAR corrected）のどちらで表示するか。"
                  "補正できなかったインスタンスは補正前で表示する"),
        )

        show_lshape = False if view_manual else st.checkbox(
            "L-shape Filter", value=False, key="_w_pc_lshape",
            help=("L 字フィルタの途中経過を重ねる。赤い × / ＋ が手前輪郭の点"
                  "（深度 / LiDAR）、半透明の面が検出した L 字（車両の手前 2 面）。"
                  "面の色は Instance Color の指定に従う。"
                  "Depth Instances / LiDAR Instances の表示に合わせて出す。"
                  "深度は補正できた場合は補正後の点群で判定しているので、"
                  "Depth Instance=raw だと点群と少しずれて見える"),
        )

        if view_manual:
            pc_fitted_stage = st.radio(
                "Fitted Boxes", (FITTED_BOX_MANUAL,), key="_w_pc_fitted_manual",
                disabled=True, help="manual 表示中は manual のボックスを重ねる")
        else:
            S.init_sticky(W_PC_FITTED, OPT_PC_FITTED, FITTED_BOX_FINAL)
            pc_fitted_stage = st.radio(
                "Fitted Boxes", (FITTED_BOX_NONE, *FITTED_BOX_STAGES), key=W_PC_FITTED,
                on_change=S.sync_sticky, args=(W_PC_FITTED, OPT_PC_FITTED),
                help=("Box Fitting で推定した 3D ボックスを点群に重ねる。"
                      "色は Instance Color の指定に従う。" + FITTED_BOX_HELP),
            )
        show_fitted_boxes = pc_fitted_stage != FITTED_BOX_NONE

        if view_manual:
            S.init_sticky(W_PC_COLOR_M, OPT_PC_COLOR_M, COLOR_MODE_LABEL)
            pc_color_mode = st.radio(
                "Instance Color", MANUAL_COLOR_MODES, key=W_PC_COLOR_M,
                on_change=S.sync_sticky, args=(W_PC_COLOR_M, OPT_PC_COLOR_M),
                help=MANUAL_COLOR_HELP,
            )
        else:
            S.init_sticky(W_PC_COLOR, OPT_PC_COLOR, COLOR_MODE_LABEL)
            pc_color_mode = st.radio(
                "Instance Color", BOXFIT_COLOR_MODES, key=W_PC_COLOR,
                on_change=S.sync_sticky, args=(W_PC_COLOR, OPT_PC_COLOR),
            )

        if view_manual:
            # manual のボックスはカメラに属さないので、全カメラの点群を出す
            enabled_channels = {sensor["channel"] for sensor in cam_sensors}
        else:
            st.markdown("**Cameras**")
            enabled_channels = {
                sensor["channel"] for sensor in cam_sensors
                if st.checkbox(sensor["channel"], value=True,
                               key=f"_w_pc_cam_{sensor['channel']}")
            }


    raw_lidar_points = ground_points = raw_depth_points = None
    instance_groups: list[dict] = []
    lshape_items: list[dict] = []
    lshape_missing = 0
    # 途中段階を見るために、推論時と同じパラメータで自動的に再計算したか
    auto_refilter = False
    fitted_boxes: list[dict] = []
    # 途中段階のボックスを記録していない（古い run の）ボックス数
    fitted_boxes_missing = 0
    refilter_summary: dict[str, int] | None = None

    if view_run_id:
        info = lidar_info.get(selected_sample["token"])
        if (show_raw_lidar or show_ground) and info:
            loaded = load_lidar_pointcloud(info["pointcloud_path"])
            if loaded is not None:
                points, ground_mask = loaded
                if show_raw_lidar:
                    raw_lidar_points = points[~ground_mask]
                if show_ground:
                    ground_points = points[ground_mask]

        if show_raw_depth:
            chunks = []
            for sensor in cam_sensors:
                if sensor["channel"] not in enabled_channels:
                    continue
                frame = frames_by_channel.get(sensor["channel"])
                meta = depth_info.get(frame["token"]) if frame else None
                if not meta or not meta.get("depth_path"):
                    continue
                depth = load_depth_map(meta["depth_path"])
                if depth is None:
                    continue
                chunks.append(depth_to_ego_points(
                    depth, frame, stride=4,
                    reference_ego_pose=reference_ego_pose,
                ))
            if chunks:
                raw_depth_points = np.vstack(chunks)

        if show_depth_instances or show_lidar_instances or show_fitted_boxes:
            # 対象カメラのフレームだけ読む。全フレームぶん点群を読むと重い
            tokens = tuple(
                f["token"] for f in frames if f["channel"] in enabled_channels
            )
            # manual 表示中は再フィルタの結果を使わない（Filter Params を出さないため）
            refilter_params = (None if view_manual
                               else st.session_state.get(PC_REFILTER_PARAMS))
            if (not refilter_params and run_info
                    and points_mode != POINTS_MODE_FINAL):
                # 途中段階は保存していないので、推論時と同じパラメータで
                # 作り直す（Apply していなくても選べるようにするため）
                refilter_params = run_refilter_params(run_info)
                auto_refilter = True

            if refilter_params and tokens:
                # 調整したパラメータで作り直した点群を使う。
                # 同じパラメータならキャッシュが効くので再計算されない
                refiltered = refilter_instance_points(
                    dataset_id, scene_token, view_run_id,
                    selected_sample["token"],
                    json.dumps(refilter_params, sort_keys=True),
                    tuple(sorted(enabled_channels)),
                )
                flat = list(refiltered.values())
                # 再フィルタは点群だけを作り直す。ボックスは run 保存時の
                # ものなので、DB 側から別に読む
                box_source = load_box_fittings(view_run_id, tokens) if (
                    show_fitted_boxes and tokens) else {}
                # 再フィルタの結果はカラム名が違う（DB のものと混ぜない）。
                # 候補を前から順に見て、最初に値のあるものを表示する。
                # L 字・距離フィルタ後は、適用しなかったインスタンスでは None
                # なので 1 つ前の段階へ落とす
                corrected = depth_instance_mode == DEPTH_INSTANCE_CORRECTED
                depth_candidates = {
                    POINTS_MODE_RAW: ["points_raw_ego"],
                    POINTS_MODE_FILTERED: ["points_filtered_ego"],
                    POINTS_MODE_LSHAPE: ["points_lshape_ego", "points_filtered_ego"],
                    POINTS_MODE_DISTANCE: ["points_distance_ego", "points_lshape_ego",
                                           "points_filtered_ego"],
                }[points_mode]
                if corrected:
                    # 補正後で見る。補正できなかったものは補正前へ落とす
                    depth_candidates = {
                        POINTS_MODE_RAW: ["points_corrected_raw_ego"],
                        POINTS_MODE_FILTERED: ["points_corrected_filtered_ego"],
                        POINTS_MODE_LSHAPE: ["points_corrected_lshape_ego",
                                             "points_corrected_filtered_ego"],
                        POINTS_MODE_DISTANCE: ["points_corrected_distance_ego",
                                               "points_corrected_lshape_ego",
                                               "points_corrected_filtered_ego"],
                    }[points_mode] + depth_candidates
                lidar_candidates = {
                    POINTS_MODE_RAW: ["points_lidar_raw_ego"],
                    POINTS_MODE_FILTERED: ["points_lidar_filtered_ego"],
                    POINTS_MODE_LSHAPE: ["points_lidar_lshape_ego",
                                         "points_lidar_filtered_ego"],
                    POINTS_MODE_DISTANCE: ["points_lidar_distance_ego",
                                           "points_lidar_lshape_ego",
                                           "points_lidar_filtered_ego"],
                }[points_mode]

                def _first(item: dict, keys: list[str]):
                    return next((item[k] for k in keys if item.get(k)), None)

                flat = [
                    {**i,
                     # 深度を使わないインスタンス（LiDAR が十分）は、
                     # 補正後で見るときは出さない
                     "_depth_display": (
                         _first(i, depth_candidates)
                         if not corrected or i.get("depth_used", True) else None
                     ),
                     "_lidar_display": _first(i, lidar_candidates)}
                    for i in flat
                ]
                depth_key, lidar_key = "_depth_display", "_lidar_display"
                def _removed(item: dict, kind: str, column: str = "lshape_filter") -> int:
                    return int(((item.get(column) or {}).get(kind) or {})
                               .get("num_removed", 0))

                refilter_summary = {
                    "raw": sum(i["num_points_raw"] for i in flat),
                    "kept": sum(i["num_points_kept"] for i in flat),
                    "instances": len(flat),
                    "lidar_raw": sum(i.get("num_lidar_raw", 0) for i in flat),
                    "lidar_kept": sum(i.get("num_lidar_kept", 0) for i in flat),
                    "lshape_depth": sum(_removed(i, "depth") for i in flat),
                    "lshape_lidar": sum(_removed(i, "lidar") for i in flat),
                    "distance_depth": sum(
                        _removed(i, "depth", "distance_filter") for i in flat),
                    "distance_lidar": sum(
                        _removed(i, "lidar", "distance_filter") for i in flat),
                    # 推論時の点数。差が出たときの切り分けに使う
                    "stored_raw": sum(i.get("stored_raw") or 0 for i in flat),
                    "stored_kept": sum(i.get("stored_kept") or 0 for i in flat),
                    "stored_lidar_raw": sum(i.get("stored_lidar_raw") or 0 for i in flat),
                    "stored_lidar_kept": sum(i.get("stored_lidar_kept") or 0 for i in flat),
                    "stored_lshape_depth": sum(i.get("stored_lshape_depth") or 0 for i in flat),
                    "stored_lshape_lidar": sum(i.get("stored_lshape_lidar") or 0 for i in flat),
                    "stored_distance_depth": sum(
                        i.get("stored_distance_depth") or 0 for i in flat),
                    "stored_distance_lidar": sum(
                        i.get("stored_distance_lidar") or 0 for i in flat),
                }
            else:
                fittings = load_box_fittings(
                    view_run_id, tokens,
                    include_points=(show_depth_instances or show_lidar_instances),
                ) if tokens else {}
                flat = [fit for items_ in fittings.values() for fit in items_]
                depth_key, lidar_key = POINTS_COLUMNS[POINTS_MODE_FINAL]
                if depth_instance_mode == DEPTH_INSTANCE_CORRECTED:
                    # 補正後の点群で表示する。補正できなかったインスタンス
                    # （LiDAR 点が足りない等）は補正前のまま表示する。
                    # **深度点群を使わなかったインスタンス（LiDAR が十分）は
                    # 何も出さない。** raw のほうは比較のために出す
                    # 元の dict は書き換えない（キャッシュを共有しているため）
                    flat = [
                        {**fit, "_depth_display": (
                            (fit.get("points_depth_corrected_ego")
                             or fit.get("points_depth_ego"))
                            if fit.get("depth_used", True) else None
                        )}
                        for fit in flat
                    ]
                    depth_key = "_depth_display"
                refilter_summary = None
                box_source = fittings
                if view_manual:
                    # 点群を、それをまとめた manual の箱のトラック・ラベルで色分けする
                    flat = assign_manual_tracks(flat, manual_sample_boxes, channel_of_frame)

            if show_lshape:
                # 推論時の記録（DB）または Apply の結果のどちらでも、
                # 各インスタンスの lshape_filter に入っている
                lshape_items, lshape_missing = lshape_overlays(
                    flat, depth=show_depth_instances, lidar=show_lidar_instances,
                    # 面は点群と同じ色（Instance Color の指定）で塗る
                    color_fn=lambda f: instance_color(f, pc_color_mode),
                )

            if show_depth_instances:
                instance_groups += group_instance_points(
                    flat, color_mode=pc_color_mode, points_key=depth_key,
                    key_fn=lambda f: instance_legend_key(f, pc_color_mode),
                    color_fn=lambda k: instance_color(
                        {"global_track_id": k, "hull_merged_track_id": k, "track_id": k, "label": k},
                        pc_color_mode),
                )
            if show_lidar_instances and lidar_key:
                instance_groups += group_instance_points(
                    flat, color_mode=pc_color_mode, points_key=lidar_key,
                    # 色は Instance Color に予約されているので、
                    # 深度由来との区別は形で付ける
                    symbol=SYMBOL_LIDAR, size=MARKER_SIZE_LIDAR,
                    # **表示では重複除去しない。**
                    # カメラ間で点群がどう重なっているかを見るのが目的なので、
                    # 重複したまま描く（重なりは中抜きマーカーで判別する）。
                    # 重複除去は結合（combine_summaries）の側だけで行う
                    key_fn=lambda f: instance_legend_key(f, pc_color_mode),
                    color_fn=lambda k: instance_color(
                        {"global_track_id": k, "hull_merged_track_id": k, "track_id": k, "label": k},
                        pc_color_mode),
                )

            if show_fitted_boxes and not view_manual:
                for fit in (f for items_ in box_source.values() for f in items_):
                    if not has_box(fit):
                        continue
                    key = instance_legend_key(fit, pc_color_mode)
                    if enabled_keys is not None and key not in enabled_keys:
                        continue
                    box = fitted_box_at(fit, pc_fitted_stage)
                    if box is None:
                        fitted_boxes_missing += 1
                        continue
                    fitted_boxes.append({
                        "key": f"{fit['label']}#{fit['track_id']}",
                        # 点群と同じ色にして、どの点群に当てた箱かを分かるようにする
                        "color": instance_color(fit, pc_color_mode),
                        "center": box["center_ego"],
                        "size_wlh": box["size_wlh"],
                        "yaw": box["yaw_ego"],
                    })

    if view_manual:
        # manual のボックス（点群が無くても描く）
        fitted_boxes = [{
            "key": f"{item['label']}#{item['track_id']}",
            "color": instance_color(item, pc_color_mode),
            "center": item["center_ego"], "size_wlh": item["size_wlh"], "yaw": item["yaw_ego"],
        } for item in manual_items]

    with view_col:
        # 視点ボタン。既定は Global View（global 座標に対して向きが固定）
        st.session_state.setdefault(PC_VIEW, VIEW_GLOBAL)
        st.session_state.setdefault(PC_VIEW_REVISION, 0)
        view_cols = st.columns(len(VIEWS) + 3)
        for index, view_name in enumerate(VIEWS):
            with view_cols[index]:
                if st.button(view_name, width="stretch",
                             key=f"_w_pc_view_{view_name}"):
                    st.session_state[PC_VIEW] = view_name
                    # 同じ視点を押し直したときも戻せるよう、毎回進める
                    st.session_state[PC_VIEW_REVISION] += 1

        current_view = st.session_state[PC_VIEW]
        if current_view == VIEW_GLOBAL:
            # 点群は基準 ego 座標にあるので、視点も基準の姿勢で決める
            ego_pose = reference_ego_pose or next(
                (f["ego_pose"] for f in frames if f.get("ego_pose")), None
            )
            camera = global_camera(
                ego_pose["rotation"],
                settings.DEFAULT_GLOBAL_POINTCLOUD_EYE,
                settings.DEFAULT_GLOBAL_POINTCLOUD_UP,
            ) if ego_pose else None
        else:
            camera = CAMERA_PRESETS.get(current_view)

        # --- 外れ値除去パラメータの調整 -----------------------------------
        # パイプラインを回し直さず、保存済みの深度マップから点群を
        # 作り直して即座に効果を確認する。
        # Plotly の真上に置くのは、Apply の前後で点群の変化を
        # 目線を動かさずに見比べられるようにするため
        # manual 表示中は run の点群を作り直さない
        if not view_manual:
            with st.expander("Filter Params", expanded=False):
                run_depth = (run_info or {}).get("depth_params") or {}
                run_lidar = (run_info or {}).get("lidar_params") or {}
                # run を切り替えたら既定値も切り替わるよう、key に run を含める
                prefix = f"_w_refilter_{view_run_id}"

                def _slider(label, key, low, high, default, step):
                    return st.slider(
                        label, low, high, value=default, step=step,
                        key=f"{prefix}_{key}",
                    )

                st.markdown("**LiDAR**")
                lidar_cols = st.columns(4)
                with lidar_cols[0]:
                    lidar_ror_nb_new = _slider(
                        "ROR nb_points", "l_ror_nb", 1,
                        settings.LIDAR_ROR_NB_POINTS_MAX,
                        int(run_lidar.get("ror_nb_points",
                                          settings.LIDAR_ROR_NB_POINTS_DEFAULT)), 1)
                with lidar_cols[1]:
                    lidar_ror_radius_new = _slider(
                        "ROR Radius", "l_ror_r", 0.1,
                        settings.LIDAR_ROR_RADIUS_MAX,
                        float(run_lidar.get("ror_radius",
                                            settings.LIDAR_ROR_RADIUS_DEFAULT)), 0.1)
                with lidar_cols[2]:
                    lidar_eps_new = _slider(
                        "DBSCAN eps", "l_eps", 0.1,
                        settings.LIDAR_DBSCAN_EPS_MAX,
                        float(run_lidar.get("dbscan_eps",
                                            settings.LIDAR_DBSCAN_EPS_DEFAULT)), 0.1)
                with lidar_cols[3]:
                    lidar_min_new = _slider(
                        "DBSCAN min_samples", "l_min", 2,
                        settings.LIDAR_DBSCAN_MIN_SAMPLES_MAX,
                        int(run_lidar.get("dbscan_min_samples",
                                          settings.LIDAR_DBSCAN_MIN_SAMPLES_DEFAULT)), 1)

                st.markdown("**Depth**")
                depth_cols = st.columns(4)
                with depth_cols[0]:
                    depth_ror_nb_new = _slider(
                        "ROR nb_points", "d_ror_nb", 1,
                        settings.DEPTH_ROR_NB_POINTS_MAX,
                        int(run_depth.get("ror_nb_points",
                                          settings.DEPTH_ROR_NB_POINTS_DEFAULT)), 1)
                with depth_cols[1]:
                    depth_ror_radius_new = _slider(
                        "ROR Radius", "d_ror_r", 0.1,
                        settings.DEPTH_ROR_RADIUS_MAX,
                        float(run_depth.get("ror_radius",
                                            settings.DEPTH_ROR_RADIUS_DEFAULT)), 0.1)
                with depth_cols[2]:
                    depth_eps_new = _slider(
                        "DBSCAN eps", "d_eps", 0.1,
                        settings.DEPTH_DBSCAN_EPS_MAX,
                        float(run_depth.get("dbscan_eps",
                                            settings.DEPTH_DBSCAN_EPS_DEFAULT)), 0.1)
                with depth_cols[3]:
                    depth_min_new = _slider(
                        "DBSCAN min_samples", "d_min", 2,
                        settings.DEPTH_DBSCAN_MIN_SAMPLES_MAX,
                        int(run_depth.get("dbscan_min_samples",
                                          settings.DEPTH_DBSCAN_MIN_SAMPLES_DEFAULT)), 1)
                st.markdown("**L-shape Filter**")
                run_lshape = (
                    ((run_info or {}).get("box_fitting_params") or {}).get("lshape") or {}
                )
                lshape_on_new = st.checkbox(
                    "Enable L-shape Filter",
                    # L 字の設定が無い run（導入前）は無効から始める
                    value=bool(run_lshape.get("enabled", False)),
                    key=f"{prefix}_lshape_enabled",
                )
                common_cols = st.columns(4)
                with common_cols[0]:
                    lshape_band_new = _slider(
                        "Support Band [m]", "ls_band", 0.05,
                        settings.LSHAPE_SUPPORT_BAND_MAX,
                        float(run_lshape.get("support_band",
                                             settings.LSHAPE_SUPPORT_BAND_DEFAULT)), 0.05)
                with common_cols[1]:
                    lshape_violation_new = _slider(
                        "Violation Weight", "ls_violation", 0.0,
                        settings.LSHAPE_VIOLATION_WEIGHT_MAX,
                        float(run_lshape.get("violation_weight",
                                             settings.LSHAPE_VIOLATION_WEIGHT_DEFAULT)), 0.25)
                st.caption("Depth")
                ld_cols = st.columns(4)
                with ld_cols[0]:
                    d_lbin_new = _slider(
                        "Azimuth Bin [deg]", "d_lbin", 0.1, 5.0,
                        float(run_depth.get("lshape_bin_deg",
                                            settings.DEPTH_LSHAPE_BIN_DEG_DEFAULT)), 0.1)
                with ld_cols[1]:
                    d_lq_new = _slider(
                        "Near Quantile [%]", "d_lq", 0.0, 50.0,
                        float(run_depth.get("lshape_quantile",
                                            settings.DEPTH_LSHAPE_QUANTILE_DEFAULT)), 1.0)
                with ld_cols[2]:
                    d_lmin_new = _slider(
                        "Margin Min [m]", "d_lmin", 0.05, 2.0,
                        float(run_depth.get("lshape_margin_min",
                                            settings.DEPTH_LSHAPE_MARGIN_MIN_DEFAULT)), 0.05)
                with ld_cols[3]:
                    d_lratio_new = _slider(
                        "Margin Ratio", "d_lratio", 0.0, 0.2,
                        float(run_depth.get("lshape_margin_ratio",
                                            settings.DEPTH_LSHAPE_MARGIN_RATIO_DEFAULT)), 0.01)
                st.caption("LiDAR")
                ll_cols = st.columns(4)
                with ll_cols[0]:
                    l_lbin_new = _slider(
                        "Azimuth Bin [deg]", "l_lbin", 0.1, 5.0,
                        float(run_lidar.get("lshape_bin_deg",
                                            settings.LIDAR_LSHAPE_BIN_DEG_DEFAULT)), 0.1)
                with ll_cols[1]:
                    l_lq_new = _slider(
                        "Near Quantile [%]", "l_lq", 0.0, 50.0,
                        float(run_lidar.get("lshape_quantile",
                                            settings.LIDAR_LSHAPE_QUANTILE_DEFAULT)), 1.0)
                with ll_cols[2]:
                    l_lmargin_new = _slider(
                        "Margin [m]", "l_lmargin", 0.05, 2.0,
                        float(run_lidar.get("lshape_margin",
                                            settings.LIDAR_LSHAPE_MARGIN_DEFAULT)), 0.05)
                st.markdown("**Distance Filter**")
                run_distance = (
                    ((run_info or {}).get("box_fitting_params") or {})
                    .get("distance_filter") or {}
                )
                # 方式は run の値（導入前・旧方式の run は config の値で試せるようにする）
                distance_methods = dict(
                    run_distance.get("methods") or settings.DISTANCE_FILTER_METHODS
                )
                st.caption("方式: " + distance_methods_text(distance_methods))
                dist_cols = st.columns(4)
                with dist_cols[0]:
                    dist_q_new = _slider(
                        "Distance Quantile [%]", "dist_q", 0.0,
                        settings.DISTANCE_FILTER_QUANTILE_MAX,
                        float(run_distance.get(
                            "quantile", settings.DISTANCE_FILTER_QUANTILE_DEFAULT)), 1.0)
                with dist_cols[1]:
                    dist_margin_new = _slider(
                        "Distance Margin [m]", "dist_margin", 0.0,
                        settings.DISTANCE_FILTER_MARGIN_MAX,
                        float(run_distance.get(
                            "margin", settings.DISTANCE_FILTER_MARGIN_DEFAULT)), 0.05)
                with dist_cols[2]:
                    dist_eps_new = _slider(
                        "Distance DBSCAN eps [m]", "dist_eps", 0.05,
                        settings.DISTANCE_FILTER_DBSCAN_EPS_MAX,
                        float(run_distance.get(
                            "dbscan_eps", settings.DISTANCE_FILTER_DBSCAN_EPS_DEFAULT)),
                        0.05)
                with dist_cols[3]:
                    dist_min_new = _slider(
                        "Distance DBSCAN min_samples", "dist_min", 1,
                        settings.DISTANCE_FILTER_DBSCAN_MIN_SAMPLES_MAX,
                        int(run_distance.get(
                            "dbscan_min_samples",
                            settings.DISTANCE_FILTER_DBSCAN_MIN_SAMPLES_DEFAULT)), 1)

                apply_col, reset_col, _spacer = st.columns([1, 1, 6])
                with apply_col:
                    if st.button("Apply", type="primary", width="stretch",
                                 disabled=not view_run_id):
                        # 対象ラベルや内部の定数（境界の分位点など）は run の値を
                        # 引き継ぎ、UI で変えた値だけ上書きする。L 字の設定が無い
                        # run（導入前）には config の値を補う
                        lshape_base = {
                            "labels": list(settings.LSHAPE_FILTER_LABELS),
                            "angle_step_deg": float(settings.LSHAPE_ANGLE_STEP_DEG),
                            "adjust_range_deg": float(settings.LSHAPE_ADJUST_RANGE_DEG),
                            "adjust_step_deg": float(settings.LSHAPE_ADJUST_STEP_DEG),
                            "boundary_quantile": float(settings.LSHAPE_BOUNDARY_QUANTILE),
                            **run_lshape,
                        }
                        st.session_state[PC_REFILTER_PARAMS] = {
                            "depth": {
                                "ror_nb_points": int(depth_ror_nb_new),
                                "ror_radius": float(depth_ror_radius_new),
                                "dbscan_eps": float(depth_eps_new),
                                "dbscan_min_samples": int(depth_min_new),
                                # スライダーは無いが、run の値を引き継がないと
                                # 推論時に残った小物体の点が消える
                                "small_mask_nb_points_ratio": float(run_depth.get(
                                    "small_mask_nb_points_ratio", 1.0)),
                                "lshape_bin_deg": float(d_lbin_new),
                                "lshape_quantile": float(d_lq_new),
                                "lshape_margin_min": float(d_lmin_new),
                                "lshape_margin_ratio": float(d_lratio_new),
                            },
                            "lidar": {
                                "ror_nb_points": int(lidar_ror_nb_new),
                                "ror_radius": float(lidar_ror_radius_new),
                                "dbscan_eps": float(lidar_eps_new),
                                "dbscan_min_samples": int(lidar_min_new),
                                # この 2 つは Filter Params にスライダーが無い。
                                # run の値を引き継がないと推論時と条件が変わり、
                                # 推論では消えたインスタンスが復活してしまう
                                "min_points": int(run_lidar.get(
                                    "min_points",
                                    settings.LIDAR_MIN_POINTS_DEFAULT)),
                                "max_points_for_depth": int(run_lidar.get(
                                    "max_points_for_depth",
                                    settings.LIDAR_MAX_POINTS_FOR_DEPTH_DEFAULT)),
                                "lshape_bin_deg": float(l_lbin_new),
                                "lshape_quantile": float(l_lq_new),
                                "lshape_margin": float(l_lmargin_new),
                            },
                            "lshape": {
                                **lshape_base,
                                "enabled": bool(lshape_on_new),
                                "support_band": float(lshape_band_new),
                                "violation_weight": float(lshape_violation_new),
                            },
                            # 想定サイズ（box_sizes）は送らない。サービスが run の
                            # 値で補う（導入前の run は config の値）
                            "distance": {
                                "methods": distance_methods,
                                "quantile": float(dist_q_new),
                                "margin": float(dist_margin_new),
                                "dbscan_eps": float(dist_eps_new),
                                "dbscan_min_samples": int(dist_min_new),
                            },
                        }
                        st.rerun()
                with reset_col:
                    if st.button("Reset", width="stretch",
                                 disabled=not st.session_state.get(PC_REFILTER_PARAMS)):
                        # run 保存時の点群表示に戻す
                        st.session_state.pop(PC_REFILTER_PARAMS, None)
                        st.rerun()

        if not view_run_id and not view_manual:
            st.info("保存済みの推論結果がありません。Run Inference を実行してください。")
        else:
            fig, counts = build_pointcloud_figure(
                raw_lidar=raw_lidar_points,
                ground=ground_points,
                raw_depth=raw_depth_points,
                instance_groups=instance_groups,
                boxes=fitted_boxes,
                lshape=lshape_items,
                max_points_per_trace=settings.POINTCLOUD_DISPLAY_MAX_POINTS,
                axis_length=settings.POINTCLOUD_AXIS_LENGTH_M,
                camera=camera,
                # Global View は sample ごとに ego の向きが変わるため、
                # sample も版番号に含めて視点を追従させる
                view_revision=(
                    f"{current_view}:{st.session_state[PC_VIEW_REVISION]}"
                    f":{selected_sample_idx if current_view == VIEW_GLOBAL else ''}"
                ),
            )
            render_pointcloud(fig, counts)
            if show_lshape and lshape_missing:
                st.caption(
                    f"L 字の可視化情報が無いインスタンスが {lshape_missing} 件あります"
                    "（可視化に対応する前の run）。再推論するか、Filter Params で "
                    "Apply すると表示されます"
                )
            if fitted_boxes_missing:
                st.caption(f"{pc_fitted_stage} を記録していない run のため、"
                           f"ボックス {fitted_boxes_missing} 件を表示していません"
                           "（Final Box なら表示できます）")
            if refilter_summary is not None:
                s = refilter_summary
                raw_total, kept_total, n_inst = s["raw"], s["kept"], s["instances"]
                lidar_raw, lidar_kept = s["lidar_raw"], s["lidar_kept"]
                stored_raw, stored_kept = s["stored_raw"], s["stored_kept"]
                stored_lidar_raw = s["stored_lidar_raw"]
                stored_lidar_kept = s["stored_lidar_kept"]
                ratio = kept_total / raw_total * 100 if raw_total else 0.0
                lidar_text = (
                    f" / LiDAR {lidar_raw:,} → {lidar_kept:,} 点"
                    if lidar_raw else ""
                )
                head = (
                    "推論時と同じパラメータで途中段階を再計算して表示中"
                    if auto_refilter else "再フィルタ適用中"
                )
                st.caption(
                    f"{head}: {n_inst} インスタンス / "
                    f"深度 {raw_total:,} → {kept_total:,} 点 ({ratio:.0f}% 残存)"
                    f"{lidar_text}。"
                    "この結果は保存されません（run の記録は実行時のまま）"
                )
                applied = st.session_state.get(PC_REFILTER_PARAMS)
                if applied and pc_color_mode in TRACK_KEY_MODES:
                    st.caption(
                        f"{pc_color_mode} の色分けは推論時のカメラ間結合の結果です"
                        "（再フィルタでは結合をやり直さないため、Apply した条件で"
                        "結合がどう変わるかは反映されません）"
                    )
                if applied and run_info and lshape_params_differ(applied, run_info):
                    st.caption(
                        "L 字フィルタの設定が推論時と異なるため、"
                        "下の比較の「L 字除去」は一致しなくて正常です"
                    )
                if applied and run_info and distance_params_differ(applied, run_info):
                    st.caption(
                        "距離フィルタの設定が推論時と異なるため、"
                        "下の比較の「距離除去」は一致しなくて正常です"
                    )
                # 推論時との比較。**raw が一致するかで原因を切り分けられる**
                # 一致しない → マスク・深度の範囲（max_depth）が違う
                # raw だけ一致 → 外れ値除去の条件かラベルの倍率が違う
                def _compare(name: str, stored: int, now: int) -> str:
                    mark = "一致" if stored == now else "不一致"
                    return f"{name} {stored:,} → {now:,}（{mark}）"

                if stored_raw or stored_lidar_raw:
                    lines = []
                    if stored_raw or raw_total:
                        lines.append(
                            "深度 " + _compare("raw", stored_raw, raw_total)
                            + " / " + _compare("kept", stored_kept, kept_total)
                        )
                    if stored_lidar_raw or lidar_raw:
                        lines.append(
                            "LiDAR "
                            + _compare("raw", stored_lidar_raw, lidar_raw)
                            + " / "
                            + _compare("kept", stored_lidar_kept, lidar_kept)
                        )
                    if any(s[k] for k in ("lshape_depth", "lshape_lidar",
                                          "stored_lshape_depth",
                                          "stored_lshape_lidar")):
                        lines.append(
                            "L 字除去 "
                            + _compare("深度", s["stored_lshape_depth"], s["lshape_depth"])
                            + " / "
                            + _compare("LiDAR", s["stored_lshape_lidar"], s["lshape_lidar"])
                        )
                    if any(s[k] for k in ("distance_depth", "distance_lidar",
                                          "stored_distance_depth",
                                          "stored_distance_lidar")):
                        lines.append(
                            "距離除去 "
                            + _compare("深度", s["stored_distance_depth"],
                                       s["distance_depth"])
                            + " / "
                            + _compare("LiDAR", s["stored_distance_lidar"],
                                       s["distance_lidar"])
                        )
                    st.caption("推論時との比較: " + " ｜ ".join(lines))

# ------------------------------------------------------------------
# Box Fitting タブ
# ------------------------------------------------------------------
with fitting_tab_view:
    bf_view_col, bf_opt_col = st.columns([8, 1])

    with bf_opt_col:
        render_sample_token(selected_sample["token"])
        compare_gt = st.checkbox(
            "Compare with GT", value=False, key="_w_bf_compare_gt",
            help="GT ボックスの BEV を左に並べて表示する",
        )
        bf_has_lidar = bool(run_info and run_info["use_lidar"])
        show_bf_lidar = st.checkbox(
            "LiDAR Instances", value=bf_has_lidar,
            # PointCloud タブと同じ理由で run ごとにキーを分ける
            key=f"_w_bf_lidar_{view_run_id}",
            disabled=not bf_has_lidar,
            help=None if bf_has_lidar else "この run は Use LiDAR=False で実行されています",
        )
        show_bf_lidar = show_bf_lidar and bf_has_lidar
        show_bf_depth = st.checkbox(
            "Depth Instances", value=True, key="_w_bf_depth")
        # manual 表示中は run の当てはめの途中経過（凸包・補正前の深度・向き推定）を出さない
        show_hull = False if view_manual else st.checkbox(
            "Convex-Hull", value=True, key="_w_bf_hull",
            help="当てはめに使った凸包を重ねる")
        S.init_sticky(W_BF_DEPTH_INST, OPT_BF_DEPTH_INST, DEPTH_INSTANCE_CORRECTED)
        bf_depth_mode = DEPTH_INSTANCE_CORRECTED if view_manual else st.radio(
            "Depth Instance", DEPTH_INSTANCE_MODES, key=W_BF_DEPTH_INST,
            on_change=S.sync_sticky, args=(W_BF_DEPTH_INST, OPT_BF_DEPTH_INST),
            help=("深度点群を補正前（raw）と、LiDAR を基準に補正した後"
                  "（LiDAR corrected）のどちらで表示するか。"
                  "**当てはめは補正後の点群で行っている**ので、"
                  "ボックスと見比べるなら LiDAR corrected を選ぶ"),
        )
        if view_manual:
            bf_fitted_stage = st.radio(
                "Fitted Boxes", (FITTED_BOX_MANUAL,), key="_w_bf_fitted_manual",
                disabled=True, help="manual 表示中は manual のボックスを表示する")
            show_orientation = False
            S.init_sticky(W_BF_COLOR_M, OPT_BF_COLOR_M, COLOR_MODE_LABEL)
            bf_color_mode = st.radio(
                "Instance Color", MANUAL_COLOR_MODES, key=W_BF_COLOR_M,
                on_change=S.sync_sticky, args=(W_BF_COLOR_M, OPT_BF_COLOR_M),
                help=MANUAL_COLOR_HELP,
            )
        else:
            S.init_sticky(W_BF_FITTED, OPT_BF_FITTED, FITTED_BOX_FINAL)
            bf_fitted_stage = st.radio(
                "Fitted Boxes", FITTED_BOX_STAGES, key=W_BF_FITTED,
                on_change=S.sync_sticky, args=(W_BF_FITTED, OPT_BF_FITTED),
                help="表示するボックスの補正段階。" + FITTED_BOX_HELP,
            )
            show_orientation = st.checkbox(
                "Orientation Estimation", value=False, key=W_BF_ORIENTATION,
                help=ORIENTATION_HELP,
            )

            S.init_sticky(W_BF_COLOR, OPT_BF_COLOR, COLOR_MODE_LABEL)
            bf_color_mode = st.radio(
                "Instance Color", BOXFIT_COLOR_MODES, key=W_BF_COLOR,
                on_change=S.sync_sticky, args=(W_BF_COLOR, OPT_BF_COLOR),
            )

    if not view_run_id and not view_manual:
        with bf_view_col:
            st.info("保存済みの推論結果がありません。")
    else:
        bf_fittings = load_box_fittings(
            view_run_id, frame_tokens,
            include_points=(show_bf_depth or show_bf_lidar),
            include_hull=show_hull,
        ) if view_run_id else {}
        bf_flat = [fit for items_ in bf_fittings.values() for fit in items_]
        if view_manual:
            # 点群を、それをまとめた manual の箱のトラック・ラベルで色分けする
            bf_flat = assign_manual_tracks(bf_flat, manual_sample_boxes, channel_of_frame)
        # **実際に当てはめへ使った点群だけを出す。**
        # 深度点群を使わなかったインスタンス（LiDAR が十分）は深度を出さない。
        # 補正後で見るときは、補正できなかったものだけ補正前へ落とす
        # （元の dict は書き換えない。キャッシュ共有のため）
        bf_flat = [
            {**fit, "_depth_display": (
                None if not fit.get("depth_used", True)
                else (
                    (fit.get("points_depth_corrected_ego")
                     or fit.get("points_depth_ego"))
                    if bf_depth_mode == DEPTH_INSTANCE_CORRECTED
                    else fit.get("points_depth_ego")
                )
            )}
            for fit in bf_flat
        ]
        bf_depth_key = "_depth_display"

        def _bf_color(item: dict) -> str:
            return instance_color(item, bf_color_mode)

        # 推定ボックス（当てはめできたものだけ）。Fitted Boxes で選んだ補正段階で描く
        est_boxes = []
        bf_boxes_missing = 0
        # 向き推定の矢印。表示中の補正段階のボックス中心から伸ばす
        orientation_arrows = []
        # manual 表示中は、run の行ではなく manual のボックスを描く
        for fit in (manual_items if view_manual else bf_flat):
            if not has_box(fit):
                continue
            box = fit if view_manual else fitted_box_at(fit, bf_fitted_stage)
            orientation = orientation_estimation_of(fit) if show_orientation else None
            if orientation is not None:
                arrow_box = box or fit
                orientation_arrows.append({
                    "key": f"{fit['label']}#{fit['track_id']}",
                    "color": _bf_color(fit),
                    "start_xy": arrow_box["center_ego"][:2],
                    "yaw": orientation["yaw_ego"],
                    "length": arrow_box["size_wlh"][1] / 2.0 + ORIENTATION_ARROW_EXTRA,
                    "text": (
                        f"{fit['label']}#{fit['track_id']} {orientation['method']}<br>"
                        f"angle={orientation['angle_deg']:.0f}° "
                        f"conf={orientation['confidence']:.2f} "
                        f"cam={orientation['channel']}"
                        + orientation_alpha_text(orientation)
                        + orientation_applied_text(orientation)
                    ),
                })
            if box is None:
                bf_boxes_missing += 1
                continue
            est_boxes.append({
                "key": f"{fit['label']}#{fit['track_id']}",
                "color": _bf_color(fit),
                "center_xy": box["center_ego"][:2],
                "width": box["size_wlh"][0],
                "length": box["size_wlh"][1],
                "yaw": box["yaw_ego"],
            })
        hulls = [
            {"key": f"{fit['label']}#{fit['track_id']}", "color": _bf_color(fit),
             "points": fit["hull_xy"]["points"]}
            for fit in bf_flat
            if show_hull and fit.get("hull_xy") and fit["hull_xy"].get("points")
        ]

        bf_groups = []
        if show_bf_depth:
            bf_groups += group_instance_points(
                bf_flat, color_mode=bf_color_mode, points_key=bf_depth_key,
                key_fn=lambda f: instance_legend_key(f, bf_color_mode),
                color_fn=lambda k: instance_color(
                    {"global_track_id": k, "hull_merged_track_id": k, "track_id": k, "label": k},
                    bf_color_mode))
        if show_bf_lidar:
            bf_groups += group_instance_points(
                bf_flat, color_mode=bf_color_mode, points_key="points_lidar_ego",
                # 深度点群と同じ軸で色分けする。渡さないと Label へ落ちる
                key_fn=lambda f: instance_legend_key(f, bf_color_mode),
                color_fn=lambda k: instance_color(
                    {"global_track_id": k, "hull_merged_track_id": k, "track_id": k, "label": k},
                    bf_color_mode),
                symbol=SYMBOL_LIDAR, size=MARKER_SIZE_LIDAR)

        # GT は sample 単位。**基準 ego 座標へ変換する**。
        # 推定ボックスが基準 ego にあるので、カメラごとの ego_pose を使うと
        # 時刻差ぶんずれて並べた比較が成立しない
        gt_boxes = []
        if compare_gt:
            ego_pose = reference_ego_pose or next(
                (f["ego_pose"] for f in frames if f.get("ego_pose")), None
            )
            if ego_pose:
                gt_boxes = [
                    {
                        "key": f"{box['label']}(GT)",
                        # GT も推定と同じラベル色にする。左右に並べたとき、
                        # 同じ色の箱が対応するかどうかで見比べられる。
                        # Track ID 色分けのときも GT はラベル色のまま
                        # （GT に track_id は無く、色を対応づけられない）
                        "color": color_for_label(box["label"]),
                        "center_xy": box["center_ego"][:2],
                        "width": box["size_wlh"][0],
                        "length": box["size_wlh"][1],
                        "yaw": box["yaw_ego"],
                    }
                    for box in gt_boxes_in_ego(
                        list_gt_annotations(dataset_id, selected_sample["token"]),
                        ego_pose,
                    )
                ]

        # 左右で同じ表示範囲にする。揃えないと同じ物体が別位置に見える
        range_sources = [np.asarray(g["points"]) for g in bf_groups]
        centers = [b["center_xy"] for b in est_boxes + gt_boxes]
        if centers:
            range_sources.append(np.asarray(centers, dtype=float))
        axis_range = combined_axis_range(range_sources)

        with bf_view_col:
            st.caption(
                (f"manual ボックス {len(est_boxes)} 件" if view_manual else
                 f"インスタンス {len(bf_flat)} 件 / ボックス生成 {len(est_boxes)} 件")
                + (f" / GT {len(gt_boxes)} 件" if compare_gt else "")
            )
            if bf_boxes_missing:
                st.caption(f"{bf_fitted_stage} を記録していない run のため、"
                           f"ボックス {bf_boxes_missing} 件を表示していません"
                           "（Final Box なら表示できます）")
            if not view_manual:
                # run の結合の診断（manual で結合・削除した後のトラックとは一致しない）
                render_merge_diagnostics(run_info)
                render_box_merge_diagnostics(run_info)
            if show_orientation:
                render_orientation_status(
                    view_run_id, len(orientation_arrows),
                    run_has_orientation=any(
                        ORIENTATION_METRICS_KEY in (fit.get("fit_metrics") or {})
                        for items_ in load_box_fittings(view_run_id).values()
                        for fit in items_
                    ),
                    applied_in_pipeline="orientation" in (
                        (run_info or {}).get("box_fitting_params") or {}),
                )
            common = dict(
                max_points_per_trace=settings.POINTCLOUD_DISPLAY_MAX_POINTS,
                axis_range=axis_range,
            )
            if compare_gt:
                gt_col, est_col = st.columns(2)
                with gt_col:
                    render_bev(build_bev_figure(
                        boxes=gt_boxes, title="Ground truth", **common))
                with est_col:
                    render_bev(build_bev_figure(
                        instance_groups=bf_groups, boxes=est_boxes, hulls=hulls,
                        arrows=orientation_arrows, title="Fitted", **common))
            else:
                render_bev(build_bev_figure(
                    instance_groups=bf_groups, boxes=est_boxes, hulls=hulls,
                    arrows=orientation_arrows, **common))

# ------------------------------------------------------------------
# Track Smoother タブ（トラックの平滑化と、動きに応じた補正の結果）
# ------------------------------------------------------------------
TS_FITTED_NONE = "None"
TS_FITTED_BEFORE = "Before Correction"
TS_FITTED_FINAL = "Final Box"
TS_FITTED_MODES = (TS_FITTED_NONE, TS_FITTED_BEFORE, TS_FITTED_FINAL)
TS_COLOR_MODES = (COLOR_MODE_LABEL, *TRACK_KEY_MODES[1:])
# manual 表示中は、Rerun Track Smoother の前のトラック（box_merged_track_id に入れている）を
# Before Merge と呼ぶ
TS_COLOR_BEFORE_MERGE = "Before Merge"
TS_COLOR_MODES_MANUAL = (COLOR_MODE_LABEL, TS_COLOR_BEFORE_MERGE, COLOR_MODE_GLOBAL)
OPT_TS_FITTED, W_TS_FITTED = "boxfit_ts_fitted", "_w_boxfit_ts_fitted"
OPT_TS_COLOR, W_TS_COLOR = "boxfit_ts_color", "_w_boxfit_ts_color"


def _ts_to_display(points_global: np.ndarray, display_pose: dict) -> np.ndarray:
    """グローバル座標の XY を、表示する sample の基準 ego 座標の XY へ."""
    points = np.column_stack([
        np.asarray(points_global, dtype=float).reshape(-1, 2),
        np.full(len(np.asarray(points_global).reshape(-1, 2)),
                float(display_pose["translation"][2])),
    ])
    return transform_global_to_ego(points, display_pose["translation"],
                                   display_pose["rotation"])[:, :2]


def _ts_box(box: dict | None, pose: dict, display_pose: dict) -> tuple | None:
    """その sample の基準 ego 座標のボックスを、表示する sample の座標の (中心 XY, 長さ, 幅, yaw) へ."""
    if not box or not box.get("center_ego") or not box.get("size_wlh"):
        return None
    center = transform_ego_to_global(
        np.asarray([box["center_ego"]], dtype=float), pose["translation"], pose["rotation"])
    center_xy = transform_global_to_ego(
        center, display_pose["translation"], display_pose["rotation"])[0, :2]
    yaw = ((box.get("yaw_ego") or 0.0) + quaternion_to_yaw(pose["rotation"])
           - quaternion_to_yaw(display_pose["rotation"]))
    return center_xy, float(box["size_wlh"][1]), float(box["size_wlh"][0]), float(yaw)


with smoother_tab_view:
    ts_view_col, ts_opt_col = st.columns([8, 1])
    ts_rows = []
    if view_manual:
        # 最後の Rerun Track Smoother の記録（元の run の結果は出さない）。
        # Rerun の後に足した箱は記録が無いので出さない
        ts_rows = [
            f for f in manual_fit_items(
                [b for bs in manual_boxes_by_sample.values() for b in bs])
            if f["fit_metrics"].get("motion_correction")
        ]
        ts_diag = manual_state.get("track_smoother_diagnostics") or {}
        ts_key = "manual"
    else:
        if view_run_id:
            ts_rows = [
                f for items in load_box_fittings(view_run_id).values() for f in items
                if has_box(f) and (f.get("fit_metrics") or {}).get("motion_correction")
            ]
        ts_run = (next((r for r in list_boxfitting_runs(dataset_id, scene_token)
                        if r["id"] == view_run_id), None) if view_run_id else None)
        ts_diag = (ts_run or {}).get("track_smoother_diagnostics") or {}
        ts_key = view_run_id

    with ts_opt_col:
        render_sample_token(selected_sample["token"])
        S.init_sticky(W_TS_FITTED, OPT_TS_FITTED, TS_FITTED_NONE)
        ts_fitted = st.radio(
            "Fitted Boxes", TS_FITTED_MODES, key=W_TS_FITTED,
            on_change=S.sync_sticky, args=(W_TS_FITTED, OPT_TS_FITTED),
            help=("Before Correction: 動きに応じた補正（中心位置・角度）の後、global_track 単位の"
                  "寸法補正の前。Final Box: 最終的なボックス。角度を直したフレームは"
                  "修正前のボックスを点線で重ねる"),
        )
        if view_manual:
            S.init_sticky(W_TS_COLOR_M, OPT_TS_COLOR_M, COLOR_MODE_LABEL)
            ts_color_choice = st.radio(
                "Instance Color", TS_COLOR_MODES_MANUAL, key=W_TS_COLOR_M,
                on_change=S.sync_sticky, args=(W_TS_COLOR_M, OPT_TS_COLOR_M),
                help=("Before Merge: Rerun Track Smoother の前の manual のトラック。"
                      "Global Track: Rerun で結合した後の manual のトラック"),
            )
            ts_color_mode = (COLOR_MODE_BOX_MERGED if ts_color_choice == TS_COLOR_BEFORE_MERGE
                             else ts_color_choice)
        else:
            S.init_sticky(W_TS_COLOR, OPT_TS_COLOR, COLOR_MODE_LABEL)
            ts_color_mode = st.radio(
                "Instance Color", TS_COLOR_MODES, key=W_TS_COLOR,
                on_change=S.sync_sticky, args=(W_TS_COLOR, OPT_TS_COLOR),
            )
        ts_global_filter_slot = st.empty()

    with ts_view_col:
        if view_manual and manual_state.get("track_smoother_stale") and ts_rows:
            st.warning("Rerun 後に編集されています（もう一度 Rerun すると更新されます）")
        if view_manual and not manual_state.get("track_smoother_ran_at"):
            st.info("Rerun Track Smoother を実行していません。"
                    "manual編集モードの Rerun Track Smoother を押すと、その結果をここに表示します。")
        elif view_manual and not ts_rows:
            st.info("Rerun Track Smoother の記録があるボックスがありません。")
        elif not view_run_id and not view_manual:
            st.info("表示する run がありません。")
        elif not ts_rows:
            st.info("この run では Motion Correction（Track Smoother）を実行していません。"
                    "Inference Parameters の Track Smoother タブでオンにして推論してください。")
        else:
            label_counts = Counter(
                f["label"] for f in {
                    f["fit_metrics"]["motion_correction"]["box_merged_track_id"]: f
                    for f in ts_rows}.values())
            ts_labels = [label for label, _ in label_counts.most_common()]
            ts_label = st.radio(
                "Label", ts_labels, horizontal=True, key=f"_w_ts_label_{ts_key}",
            )
            label_rows = [f for f in ts_rows if f["label"] == ts_label]
            global_ids = sorted({str(f["global_track_id"]) for f in label_rows},
                                key=lambda g: (len(g), g))
            with ts_global_filter_slot.container():
                ts_selected_globals = st.multiselect(
                    "Global Track", global_ids, key=f"_w_ts_global_{ts_key}_{ts_label}",
                    help="選んだ global_track_id のトラックだけを表示する（未選択なら全トラック）",
                )
            if ts_selected_globals:
                label_rows = [f for f in label_rows
                              if str(f["global_track_id"]) in ts_selected_globals]

            scene_frames = list_frames_by_scene(dataset_id, scene_token)
            sample_of = {f["token"]: f["sample_token"] for f in scene_frames}
            pose_of = {f["sample_token"]: f["ego_pose"] for f in scene_frames
                       if f["channel"] == settings.EGO_REFERENCE_CHANNEL and f.get("ego_pose")}
            sample_number = {s_["token"]: i for i, s_ in enumerate(samples)}
            display_pose = reference_ego_pose
            params = ts_diag.get("params") or {}
            outlier_thr = params.get("outlier_threshold")
            static_radius = float(params.get("static_radius", 1.0))
            static_max_displacement = float(params.get("static_max_displacement", 2.0))

            observations = []
            for f in label_rows:
                mc = f["fit_metrics"]["motion_correction"]
                # manual の箱は sample_token を直接持つ
                sample = f.get("sample_token") or sample_of.get(f["sample_data_token"])
                pose = pose_of.get(sample)
                if pose is None or display_pose is None:
                    continue
                final_global = transform_ego_to_global(
                    np.asarray([f["center_ego"]], dtype=float), pose["translation"],
                    pose["rotation"])[0, :2]
                observed = _ts_to_display(np.asarray(mc["observed_xy"]), display_pose)[0]
                final = _ts_to_display(final_global, display_pose)[0]
                smoothed = (_ts_to_display(np.asarray(mc["smoothed_xy"]), display_pose)[0]
                            if mc.get("smoothed_xy") else None)
                stage_box = None
                if ts_fitted == TS_FITTED_BEFORE:
                    stage_box = (f["fit_metrics"] or {}).get("motion_corrected")
                elif ts_fitted == TS_FITTED_FINAL:
                    stage_box = f
                box = _ts_box(stage_box, pose, display_pose)
                before_box = None
                if box is not None and mc.get("yaw_corrected"):
                    before_box = _ts_box({**mc["before"], "size_wlh": stage_box["size_wlh"]},
                                         pose, display_pose)
                yaw_shift = math.degrees(
                    (f.get("yaw_ego") or 0.0) - mc["before"]["yaw_ego"] + math.pi
                ) % 360.0 - 180.0
                d2 = mc.get("d2")
                hover = (
                    f"sample {sample_number.get(sample, '?')}<br>"
                    + (f"before merge {mc['box_merged_track_id']} / track {mc['global_track_id']}<br>"
                       if view_manual else
                       f"box_merged {mc['box_merged_track_id']} / global {mc['global_track_id']}<br>")
                    + f"{TS_KIND_TEXT.get(mc['kind'], mc['kind'])}"
                    + (f"<br>d² {d2:.2f} {'>' if d2 > (outlier_thr or 0) else '≤'} "
                       f"{outlier_thr}" if d2 is not None and outlier_thr is not None else "")
                    + ("<br>外れ値" if mc.get("outlier") else "")
                    + f"<br>位置の修正 {np.linalg.norm(final - observed):.2f} m"
                    + f" / 角度の修正 {yaw_shift:.1f}°"
                    + (f"<br>速さ {mc['speed']:.2f} m/s" if mc.get("speed") is not None else "")
                )
                observations.append({
                    "global_id": str(f["global_track_id"]),
                    "box_merged_id": str(mc["box_merged_track_id"]),
                    "kind": mc["kind"],
                    "order": sample_number.get(sample, 0),
                    "color": instance_color(f, ts_color_mode),
                    "selected": sample == selected_sample["token"],
                    "observed_xy": observed, "final_xy": final, "smoothed_xy": smoothed,
                    "outlier": bool(mc.get("outlier")),
                    "position_corrected": bool(mc.get("position_corrected")),
                    "yaw_corrected": bool(mc.get("yaw_corrected")),
                    "hover": hover, "box": box, "before_box": before_box,
                })

            shown_globals = {o["global_id"] for o in observations}
            color_of = {o["global_id"]: o["color"] for o in observations}
            static_groups = []
            for group in ts_diag.get("static_groups") or []:
                gid = str(group["global_track_id"])
                if gid in shown_globals and group.get("median_xy"):
                    # 向きの中央値はグローバル座標なので、表示する sample の座標へ回す
                    yaw = group.get("median_yaw")
                    static_groups.append({
                        "global_id": gid, "color": color_of[gid], "radius": static_radius,
                        "median_xy": _ts_to_display(np.asarray(group["median_xy"]),
                                                    display_pose)[0],
                        "yaw": (None if yaw is None else float(yaw)
                                - quaternion_to_yaw(display_pose["rotation"])),
                    })

            # 静止判定の正味の移動量: box_merged_track ごとに、外れ値を除いた観測の
            # 最初と最後の 3 分の 1 の中央値（推論と同じくグローバル座標で計算してから表示へ）
            static_displacements = []
            for track in ts_diag.get("tracks") or []:
                gid = str(track["global_track_id"])
                # 静止グループに結合された短いトラックは判定していない（displacement が無い）
                if (track.get("kind") != "static" or track.get("displacement") is None
                        or gid not in shown_globals):
                    continue
                rows = sorted(
                    (f for f in label_rows
                     if str(f["fit_metrics"]["motion_correction"]["box_merged_track_id"])
                     == str(track["box_merged_track_id"])
                     and not f["fit_metrics"]["motion_correction"].get("outlier")),
                    key=lambda f: sample_number.get(
                        f.get("sample_token") or sample_of.get(f["sample_data_token"]), 0))
                if not rows:
                    continue
                xy = np.array([f["fit_metrics"]["motion_correction"]["observed_xy"]
                               for f in rows], dtype=float)
                third = max(1, len(xy) // 3)
                first, last = _ts_to_display(
                    np.stack([np.median(xy[:third], axis=0), np.median(xy[-third:], axis=0)]),
                    display_pose)
                static_displacements.append({
                    "color": color_of[gid], "first_xy": first, "last_xy": last,
                    "max_displacement": static_max_displacement,
                })

            kinds = Counter(
                mc["kind"] for mc in {
                    f["fit_metrics"]["motion_correction"]["box_merged_track_id"]:
                    f["fit_metrics"]["motion_correction"] for f in label_rows}.values())
            st.caption(
                f"トラック: 移動 {kinds.get('moving', 0)} / 静止 {kinds.get('static', 0)} / "
                f"短い {kinds.get('short', 0)}（box_merged_track 単位）。"
                f"外れ値 {sum(o['outlier'] for o in observations)} / "
                f"位置修正 {sum(o['position_corrected'] for o in observations)} / "
                f"角度修正 {sum(o['yaw_corrected'] for o in observations)} フレーム"
            )
            # 自車軌跡: シーン内の各 sample の基準 ego_pose の位置を、表示する sample の座標へ
            ego_samples = [s_ for s_ in samples if s_["token"] in pose_of]
            ego_track = None
            if ego_samples and display_pose is not None:
                ego_track = {
                    "xy": _ts_to_display(
                        np.array([pose_of[s_["token"]]["translation"][:2]
                                  for s_ in ego_samples], dtype=float), display_pose),
                    "hover": [f"自車 sample {sample_number[s_['token']]}"
                              for s_ in ego_samples],
                }
            render_bev(build_track_smoother_figure(observations, static_groups,
                                                   static_displacements, ego_track))

# ------------------------------------------------------------------
# Box on Cam タブ（3D ボックスをカメラ画像へ投影）
# ------------------------------------------------------------------
with cam_tab_view:
    cam_view_col, cam_opt_col = st.columns([8, 1])

    with cam_opt_col:
        render_sample_token(selected_sample["token"])
        cam_compare_gt = st.checkbox(
            "Compare with GT", value=False, key="_w_cam_compare_gt",
            help="GT の 3D ボックスを左に並べて表示する",
        )
        if view_manual:
            S.init_sticky(W_CAM_COLOR_M, OPT_CAM_COLOR_M, COLOR_MODE_LABEL)
            cam_color_mode = st.radio(
                "Instance Color", MANUAL_COLOR_MODES, key=W_CAM_COLOR_M,
                on_change=S.sync_sticky, args=(W_CAM_COLOR_M, OPT_CAM_COLOR_M),
                help="Global Track は manual のトラック（manual_track_id）",
            )
            S.init_sticky(W_CAM_TEXT_M, OPT_CAM_TEXT_M, TEXT_MODE_GLOBAL)
            cam_text_mode = st.radio(
                "Instance text", MANUAL_TEXT_MODES, key=W_CAM_TEXT_M,
                on_change=S.sync_sticky, args=(W_CAM_TEXT_M, OPT_CAM_TEXT_M),
            )
        else:
            S.init_sticky(W_CAM_COLOR, OPT_CAM_COLOR, COLOR_MODE_LABEL)
            cam_color_mode = st.radio(
                "Instance Color", BOXFIT_COLOR_MODES, key=W_CAM_COLOR,
                on_change=S.sync_sticky, args=(W_CAM_COLOR, OPT_CAM_COLOR),
            )
            S.init_sticky(W_CAM_TEXT, OPT_CAM_TEXT, TEXT_MODE_TRACK)
            cam_text_mode = st.radio(
                "Instance text", BOX3D_TEXT_MODES, key=W_CAM_TEXT,
                on_change=S.sync_sticky, args=(W_CAM_TEXT, OPT_CAM_TEXT),
            )

    if not view_run_id and not view_manual:
        with cam_view_col:
            st.info("保存済みの推論結果がありません。")
    else:
        if view_manual:
            cam_flat = manual_items
        else:
            cam_fittings = load_box_fittings(view_run_id, frame_tokens)
            cam_flat = [f for items_ in cam_fittings.values() for f in items_
                        if has_box(f)]

        # 凡例は config のラベル定義から出す。検出結果に含まれるものだけを
        # 出すと、推論のたびに並びとチェック状態が変わってしまう
        with cam_opt_col:
            counts: dict[str, int] = {}
            for fit in cam_flat:
                counts[fit["label"]] = counts.get(fit["label"], 0) + 1
            enabled_labels = render_label_legend(
                all_labels(), counts=counts,
                key_prefix="boxfit_cam_legend",
            )

        shown = [f for f in cam_flat if f["label"] in enabled_labels]

        # GT はカメラごとの ego_pose で変換する。sample_data の時刻が
        # カメラ間でわずかに違うため、1 つの ego_pose で済ませると
        # 投影がずれる
        annotations = (
            list_gt_annotations(dataset_id, selected_sample["token"])
            if cam_compare_gt else []
        )

        cam_items = []
        for sensor in cam_sensors:
            frame = frames_by_channel.get(sensor["channel"])
            if frame is None:
                continue
            image, _frame = get_keyframe_image(
                dataset_id, dataset["dataroot"],
                selected_sample["token"], sensor["token"],
            )
            calib = frame["calibrated_sensor"]
            width, height = frame["width"], frame["height"]

            # GT と同じ規則: どのカメラで推定したかに関わらず、頂点のどれかがこのカメラの
            # 画角に入るボックスを描く（結合したボックスは代表行のカメラにしか
            # 属さないため）。基準 ego 座標からこのカメラの ego_pose へ移してから投影する
            boxes = [
                box for box in rebase_boxes_to_ego(
                    shown, reference_ego_pose, frame.get("ego_pose"),
                )
                if box_corner_in_fov(box, calib, width, height)
            ]

            gt_boxes = []
            if cam_compare_gt and annotations:
                gt_boxes = [
                    box for box in gt_boxes_in_ego(annotations, frame["ego_pose"])
                    if box["label"] in enabled_labels
                    and box_corner_in_fov(box, calib, width, height)
                ]

            cam_items.append({
                "channel": sensor["channel"], "image": image,
                "calibrated_sensor": calib,
                "boxes": boxes, "gt_boxes": gt_boxes,
            })

        with cam_view_col:
            st.caption(
                f"推定ボックス {sum(len(i['boxes']) for i in cam_items)} 件"
                + (f" / GT {sum(len(i['gt_boxes']) for i in cam_items)} 件"
                   if cam_compare_gt else "")
            )
            if cam_compare_gt:
                render_box3d_comparison_grid(
                    cam_items, color_mode=cam_color_mode, text_mode=cam_text_mode,
                )
            else:
                render_box3d_grid(
                    cam_items, columns=2,
                    color_mode=cam_color_mode, text_mode=cam_text_mode,
                )

S.render_selection_sidebar(dataset_name=dataset["name"], scene_name=scene["name"])
