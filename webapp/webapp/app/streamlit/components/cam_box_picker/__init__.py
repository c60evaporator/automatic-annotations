"""カメラ画像上の 3D ボックスをクリックで選ぶコンポーネント（Streamlit Components v2）.

画像は素のまま渡し、ボックスの 12 辺は投影済みの頂点から JS 側で描く
（選択や数値入力のたびに画像を描き直して送り直さないように）。
クリック位置を含むボックス（投影した頂点の凸包）のうち、カメラに最も近いものを返す。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

MODE_VIEW = "view"
MODE_SELECT = "select"

_ASSET_DIR = Path(__file__).parent

_COMPONENT = st.components.v2.component(
    "boxfit_cam_box_picker",
    css=(_ASSET_DIR / "picker.css").read_text(encoding="utf-8"),
    js=(_ASSET_DIR / "picker.js").read_text(encoding="utf-8"),
)


def _noop() -> None:
    """値を受け取るためのコールバック（v2 は on_*_change を渡した名前だけを返す）."""


def cam_box_picker(
    *,
    key: str,
    image_url: str | None,
    image_key: str,
    width: int,
    height: int,
    boxes: list[dict[str, Any]],
    edges: list[tuple[int, int]],
    caption: str = "",
    mode: str = MODE_SELECT,
    selected_id: str | None = None,
    merge_id: str | None = None,
    edit_id: str | None = None,
    line_width: float = 2.5,
) -> Any:
    """描画して、クリックで選んだボックスの id（trigger ``select``）を返す.

    Args:
        width / height: 元画像のピクセルサイズ（頂点の座標はこの単位）
        boxes: ``{id, corners: [[u, v] | None] * 8, depth, color, text}``。
            corners はカメラ背後の頂点を None にする
        edges: 頂点 index の組（12 辺）
        edit_id: 編集中のボックス。これだけを濃く描き、他は薄くする
    """
    return _COMPONENT(
        key=key,
        data={
            "image": image_url,
            "image_key": image_key,
            "width": int(width),
            "height": int(height),
            "boxes": boxes,
            "edges": [list(e) for e in edges],
            "caption": caption,
            "mode": mode,
            "selected_id": selected_id,
            "merge_id": merge_id,
            "edit_id": edit_id,
            "line_width": float(line_width),
        },
        on_select_change=_noop,
    )
