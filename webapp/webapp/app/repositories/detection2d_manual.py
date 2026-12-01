"""manual 編集した 2D ボックスのクエリ.

フレーム行（Detection2DManualFrame）は 1 カメラ画像につき 1 行で、
ボックス 0 個の行は「物体が無い」と確定した状態を表す。
推論 run とは独立しており、run を消しても manual は残る（source_params_id が NULL になる）。
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Iterable

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.orm import Session

from app.models.ann_intermediate import (
    BOX_PROMPT_SOURCES_USING_MANUAL,
    MANUAL_STATUS_AUTO_ANNOTATED,
    Detection2DManualBox,
    Detection2DManualFrame,
    InstanceTracking2DParams,
)

# 一度に INSERT する行数
CHUNK_SIZE = 2_000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _box_values(box: dict[str, Any]) -> dict[str, Any]:
    return {
        "xmin": int(box["xmin"]), "ymin": int(box["ymin"]),
        "xmax": int(box["xmax"]), "ymax": int(box["ymax"]),
        "label": box["label"],
    }


class Detection2DManualRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    # ── フレームの参照 ────────────────────────────────────────────────────

    def list_frames(self, dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
        """シーンの manual フレームを、ボックス数付きで返す."""
        nbr_boxes = (
            select(func.count())
            .select_from(Detection2DManualBox)
            .where(Detection2DManualBox.manual_frame_id == Detection2DManualFrame.id)
            .scalar_subquery()
        )
        stmt = select(
            Detection2DManualFrame.id,
            Detection2DManualFrame.sample_data_token,
            Detection2DManualFrame.status,
            Detection2DManualFrame.source_params_id,
            Detection2DManualFrame.updated_at,
            nbr_boxes.label("nbr_boxes"),
        ).where(
            Detection2DManualFrame.dataset_id == dataset_id,
            Detection2DManualFrame.scene_token == scene_token,
        )
        return [dict(r) for r in self.session.execute(stmt).mappings()]

    def get_frame_by_sample_data(self, sample_data_token: str) -> dict[str, Any] | None:
        stmt = select(
            Detection2DManualFrame.id,
            Detection2DManualFrame.dataset_id,
            Detection2DManualFrame.scene_token,
            Detection2DManualFrame.sample_data_token,
            Detection2DManualFrame.status,
            Detection2DManualFrame.source_params_id,
        ).where(Detection2DManualFrame.sample_data_token == sample_data_token)
        row = self.session.execute(stmt).mappings().first()
        return dict(row) if row else None

    def get_frame_of_box(self, box_id: str) -> str | None:
        return self.session.scalar(
            select(Detection2DManualBox.manual_frame_id)
            .where(Detection2DManualBox.id == box_id)
        )

    # ── ボックスの参照 ────────────────────────────────────────────────────

    def list_boxes(
        self,
        dataset_id: str,
        scene_token: str,
        *,
        statuses: Iterable[str] | None = None,
        sample_data_tokens: Iterable[str] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """manual ボックスを {sample_data_token: [box, ...]} で返す.

        ボックス 0 個のフレームも空リストで含める
        （「物体が無い」と確定したフレームを、manual が無いフレームと区別するため）。

        Args:
            statuses: 指定したフレーム状態のものだけ返す
            sample_data_tokens: 指定したフレームだけ返す
        """
        frame_stmt = select(
            Detection2DManualFrame.id, Detection2DManualFrame.sample_data_token
        ).where(
            Detection2DManualFrame.dataset_id == dataset_id,
            Detection2DManualFrame.scene_token == scene_token,
        )
        if statuses is not None:
            frame_stmt = frame_stmt.where(Detection2DManualFrame.status.in_(list(statuses)))
        if sample_data_tokens is not None:
            frame_stmt = frame_stmt.where(
                Detection2DManualFrame.sample_data_token.in_(list(sample_data_tokens))
            )
        token_of = {r.id: r.sample_data_token for r in self.session.execute(frame_stmt)}
        result: dict[str, list[dict[str, Any]]] = {t: [] for t in token_of.values()}
        if not token_of:
            return result

        box_stmt = (
            select(
                Detection2DManualBox.id,
                Detection2DManualBox.manual_frame_id,
                Detection2DManualBox.xmin, Detection2DManualBox.ymin,
                Detection2DManualBox.xmax, Detection2DManualBox.ymax,
                Detection2DManualBox.label,
            )
            .join(
                Detection2DManualFrame,
                Detection2DManualFrame.id == Detection2DManualBox.manual_frame_id,
            )
            .where(
                Detection2DManualFrame.dataset_id == dataset_id,
                Detection2DManualFrame.scene_token == scene_token,
            )
            .order_by(Detection2DManualBox.created_at, Detection2DManualBox.id)
        )
        for r in self.session.execute(box_stmt).mappings():
            token = token_of.get(r["manual_frame_id"])
            if token is None:
                continue
            result[token].append({
                "id": r["id"],
                "xmin": r["xmin"], "ymin": r["ymin"],
                "xmax": r["xmax"], "ymax": r["ymax"],
                "label": r["label"],
            })
        return result

    # ── 作成・削除（フレーム単位）───────────────────────────────────────

    def create_frames(
        self,
        dataset_id: str,
        scene_token: str,
        boxes_by_frame: dict[str, list[dict[str, Any]]],
        *,
        source_params_id: str | None,
        status: str = MANUAL_STATUS_AUTO_ANNOTATED,
    ) -> tuple[int, int]:
        """フレーム行とボックスをまとめて作る.

        Args:
            boxes_by_frame: {sample_data_token: [box, ...]}。空リストのフレームも作る

        Returns:
            (作成したフレーム数, 作成したボックス数)
        """
        now = _utcnow()
        frame_rows: list[dict[str, Any]] = []
        box_rows: list[dict[str, Any]] = []
        for token, boxes in boxes_by_frame.items():
            frame_id = str(uuid.uuid4())
            frame_rows.append({
                "id": frame_id,
                "dataset_id": dataset_id,
                "scene_token": scene_token,
                "sample_data_token": token,
                "status": status,
                "source_params_id": source_params_id,
                "created_at": now,
                "updated_at": now,
            })
            for box in boxes:
                box_rows.append({
                    "id": str(uuid.uuid4()),
                    "dataset_id": dataset_id,
                    "manual_frame_id": frame_id,
                    **_box_values(box),
                    "created_at": now,
                    "updated_at": now,
                })
        for table, rows in (
            (Detection2DManualFrame.__table__, frame_rows),
            (Detection2DManualBox.__table__, box_rows),
        ):
            for i in range(0, len(rows), CHUNK_SIZE):
                self.session.execute(insert(table), rows[i:i + CHUNK_SIZE])
        return len(frame_rows), len(box_rows)

    def delete_frames(self, frame_ids: Iterable[str]) -> int:
        """フレーム行を削除する（ボックスは CASCADE で消える）."""
        ids = list(frame_ids)
        if not ids:
            return 0
        self.session.execute(
            delete(Detection2DManualFrame.__table__)
            .where(Detection2DManualFrame.__table__.c.id.in_(ids))
        )
        return len(ids)

    def delete_scene(self, dataset_id: str, scene_token: str) -> int:
        """シーンの manual をすべて削除する. 削除したフレーム数を返す."""
        ids = self.session.scalars(
            select(Detection2DManualFrame.id).where(
                Detection2DManualFrame.dataset_id == dataset_id,
                Detection2DManualFrame.scene_token == scene_token,
            )
        ).all()
        return self.delete_frames(ids)

    def set_frame_status(self, frame_id: str, status: str) -> None:
        self.session.execute(
            update(Detection2DManualFrame.__table__)
            .where(Detection2DManualFrame.__table__.c.id == frame_id)
            .values(status=status, updated_at=_utcnow())
        )

    def promote_frames(
        self, sample_data_tokens: Iterable[str], *, from_status: str, to_status: str
    ) -> int:
        """指定画像のうち status が from_status のフレームだけを to_status にする. 更新数を返す."""
        tokens = list(sample_data_tokens)
        if not tokens:
            return 0
        table = Detection2DManualFrame.__table__
        result = self.session.execute(
            update(table)
            .where(table.c.sample_data_token.in_(tokens), table.c.status == from_status)
            .values(status=to_status, updated_at=_utcnow())
        )
        return result.rowcount or 0

    def touch_frame(self, frame_id: str) -> None:
        """ボックスの変更をフレームの更新時刻に反映する."""
        self.session.execute(
            update(Detection2DManualFrame.__table__)
            .where(Detection2DManualFrame.__table__.c.id == frame_id)
            .values(updated_at=_utcnow())
        )

    # ── ボックス単位の CRUD ───────────────────────────────────────────────

    def create_box(self, dataset_id: str, frame_id: str, box: dict[str, Any]) -> str:
        box_id = str(uuid.uuid4())
        now = _utcnow()
        self.session.execute(insert(Detection2DManualBox.__table__), [{
            "id": box_id,
            "dataset_id": dataset_id,
            "manual_frame_id": frame_id,
            **_box_values(box),
            "created_at": now,
            "updated_at": now,
        }])
        self.touch_frame(frame_id)
        return box_id

    def update_box(self, box_id: str, box: dict[str, Any]) -> bool:
        """ボックスを更新する. 対象が無ければ False."""
        frame_id = self.get_frame_of_box(box_id)
        if frame_id is None:
            return False
        self.session.execute(
            update(Detection2DManualBox.__table__)
            .where(Detection2DManualBox.__table__.c.id == box_id)
            .values(**_box_values(box), updated_at=_utcnow())
        )
        self.touch_frame(frame_id)
        return True

    def delete_box(self, box_id: str) -> bool:
        """ボックスを削除する. 対象が無ければ False."""
        frame_id = self.get_frame_of_box(box_id)
        if frame_id is None:
            return False
        self.session.execute(
            delete(Detection2DManualBox.__table__)
            .where(Detection2DManualBox.__table__.c.id == box_id)
        )
        self.touch_frame(frame_id)
        return True

    def existing_box_ids(self, box_ids: Iterable[str]) -> set[str]:
        """渡した id のうち manual ボックスとして存在するもの."""
        ids = [i for i in box_ids if i]
        if not ids:
            return set()
        found: set[str] = set()
        for i in range(0, len(ids), CHUNK_SIZE):
            found.update(self.session.scalars(
                select(Detection2DManualBox.id)
                .where(Detection2DManualBox.id.in_(ids[i:i + CHUNK_SIZE]))
            ))
        return found

    # ── 後段からの参照 ────────────────────────────────────────────────────

    def count_tracking_runs_using_manual(self, dataset_id: str, scene_token: str) -> int:
        """manual をプロンプトに使った Instance Tracking の run 数."""
        return int(self.session.scalar(
            select(func.count())
            .select_from(InstanceTracking2DParams)
            .where(
                InstanceTracking2DParams.dataset_id == dataset_id,
                InstanceTracking2DParams.scene_token == scene_token,
                InstanceTracking2DParams.box_prompt_source.in_(
                    BOX_PROMPT_SOURCES_USING_MANUAL
                ),
            )
        ) or 0)
