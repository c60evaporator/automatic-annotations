"""2D バウンディングボックスの編集コンポーネント（Streamlit Components v2）.

画像の上でボックスを選択・移動・リサイズする。操作は JS 側で完結させ、
Python へは確定した値だけを返す（ドラッグ中に再実行が走らないように）。

操作:
  - ホイール: マウス位置を中心にズーム / 右ドラッグ・Space+ドラッグ: パン / Fit: 全体表示
  - select モード: クリックでボックスを選択（重なっていれば面積が最小のもの）
  - edit モード: 内側ドラッグで移動、8 つのハンドルでリサイズ、
    矢印キーで 1px（Shift で 10px）移動、Enter で保存、Esc でキャンセル。
    allow_redraw なら何もない場所のドラッグで描き直す
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

MODE_VIEW = "view"
MODE_SELECT = "select"
MODE_EDIT = "edit"

_ASSET_DIR = Path(__file__).parent

# 登録はモジュールの import 時に 1 回だけ行う（再実行のたびに登録し直さない）
_COMPONENT = st.components.v2.component(
    "det2d_bbox_editor",
    css=(_ASSET_DIR / "editor.css").read_text(encoding="utf-8"),
    js=(_ASSET_DIR / "editor.js").read_text(encoding="utf-8"),
)


def _noop() -> None:
    """値を受け取るためのコールバック（v2 は on_*_change を渡した名前だけを返す）."""


def bbox_editor(
    *,
    key: str,
    image_url: str | None,
    image_key: str,
    width: int,
    height: int,
    boxes: list[dict[str, Any]],
    mode: str = MODE_VIEW,
    selected_id: str | None = None,
    edit_box: dict[str, Any] | None = None,
    edit_id: str | None = None,
    nonce: int | str | None = None,
    allow_redraw: bool = False,
) -> Any:
    """編集コンポーネントを描画し、結果（select / action / edit_box）を返す.

    Args:
        boxes: 表示するボックス。各要素は id / xmin / ymin / xmax / ymax / label / color
        edit_box: edit モードで編集するボックス（label / color を含む）
        edit_id: 編集中の既存ボックスの id（新規なら None）
        nonce: 編集セッションの識別子。変えると edit_box で編集状態を作り直す
    """
    return _COMPONENT(
        key=key,
        data={
            "image": image_url,
            "image_key": image_key,
            "width": int(width),
            "height": int(height),
            "boxes": boxes,
            "mode": mode,
            "selected_id": selected_id,
            "edit_box": edit_box,
            "edit_id": edit_id,
            "nonce": nonce,
            "allow_redraw": bool(allow_redraw),
        },
        on_select_change=_noop,
        on_action_change=_noop,
        on_edit_box_change=_noop,
    )
