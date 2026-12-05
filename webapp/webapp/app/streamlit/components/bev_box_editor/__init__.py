"""BEV で点群と 3D ボックスを表示し、クリックでボックスを選ぶコンポーネント（Streamlit Components v2）.

座標は基準 ego 座標（x=前方が右、y=左方が上）。表示範囲の移動・拡縮は JS 側で完結させ、
Python へは確定した値（選択したボックスの id）だけを返す。

操作: ドラッグ: パン / ホイール: マウス位置を中心にズーム / Fit: 全体表示 /
select モードのクリック: クリック位置を含むボックス（矩形）のうち面積が最小のものを選ぶ
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

MODE_VIEW = "view"
MODE_SELECT = "select"
MODE_EDIT = "edit"

_ASSET_DIR = Path(__file__).parent

_COMPONENT = st.components.v2.component(
    "boxfit_bev_box_editor",
    css=(_ASSET_DIR / "editor.css").read_text(encoding="utf-8"),
    js=(_ASSET_DIR / "editor.js").read_text(encoding="utf-8"),
)


def _noop() -> None:
    """値を受け取るためのコールバック（v2 は on_*_change を渡した名前だけを返す）."""


def bev_box_editor(
    *,
    key: str,
    view_key: str,
    height: int,
    groups: list[dict[str, Any]],
    boxes: list[dict[str, Any]],
    fit_range: tuple[float, float, float, float] | None,
    mode: str = MODE_SELECT,
    selected_id: str | None = None,
    merge_id: str | None = None,
    edit_id: str | None = None,
    edit_box: dict[str, Any] | None = None,
) -> Any:
    """描画して、クリックで選んだボックスの id（trigger ``select``）を返す.

    Args:
        view_key: 表示範囲を保つ単位（sample）。変わると Fit し直す
        groups: 点群 ``{color, xy: [x0, y0, x1, y1, ...]}``
        boxes: ``{id, cx, cy, w, l, yaw, color, text}``（yaw は rad）
        fit_range: Fit したときの ``(xmin, xmax, ymin, ymax)``
        edit_id / edit_box: 編集中のボックス（edit_box は boxes と同じ形。
            DB の値ではなく編集中の値で描く）
    """
    return _COMPONENT(
        key=key,
        data={
            "view_key": view_key,
            "height": int(height),
            "groups": groups,
            "boxes": boxes,
            "fit_range": list(fit_range) if fit_range else None,
            "mode": mode,
            "selected_id": selected_id,
            "merge_id": merge_id,
            "edit_id": edit_id,
            "edit_box": edit_box,
        },
        on_select_change=_noop,
    )
