"""manual 編集した 3D ボックスのクエリ.

sample 行（BoxFittingManualSample）は 1 sample につき 1 行で、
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
    MANUAL_STATUS_AUTO_ANNOTATED,
    BoxFittingManualBox,
    BoxFittingManualSample,
    BoxFittingManualScene,
)
from app.models.annotation import SOURCE_MANUAL, Instance, SampleAnnotation
from app.models.scene import Sample

# 一度に INSERT する行数
CHUNK_SIZE = 2_000

# ボックスとして読み書きする列（id・所属 sample 以外）
BOX_FIELDS = (
    "manual_track_id", "label", "center_ego", "size_wlh", "yaw_ego",
    "manually_modified", "source_box_fitting_id", "sensor_origin_xy", "hull_xy",
    "num_points", "num_points_lidar", "has_lidar", "source_member_keys",
    "track_smoother_record",
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _box_values(box: dict[str, Any]) -> dict[str, Any]:
    values = {k: box[k] for k in BOX_FIELDS if k in box}
    values["yaw_ego"] = float(values.get("yaw_ego") or 0.0)
    return values


class DepthBoxFittingManualRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    # ── sample 行の参照 ───────────────────────────────────────────────────

    def list_samples(self, dataset_id: str, scene_token: str) -> list[dict[str, Any]]:
        """シーンの manual sample 行を、ボックス数付きで返す."""
        nbr_boxes = (
            select(func.count())
            .select_from(BoxFittingManualBox)
            .where(BoxFittingManualBox.manual_sample_id == BoxFittingManualSample.id)
            .scalar_subquery()
        )
        stmt = select(
            BoxFittingManualSample.id,
            BoxFittingManualSample.sample_token,
            BoxFittingManualSample.status,
            BoxFittingManualSample.source_params_id,
            BoxFittingManualSample.updated_at,
            nbr_boxes.label("nbr_boxes"),
        ).where(
            BoxFittingManualSample.dataset_id == dataset_id,
            BoxFittingManualSample.scene_token == scene_token,
        )
        return [dict(r) for r in self.session.execute(stmt).mappings()]

    def get_sample(self, sample_token: str) -> dict[str, Any] | None:
        stmt = select(
            BoxFittingManualSample.id,
            BoxFittingManualSample.dataset_id,
            BoxFittingManualSample.scene_token,
            BoxFittingManualSample.sample_token,
            BoxFittingManualSample.status,
            BoxFittingManualSample.source_params_id,
        ).where(BoxFittingManualSample.sample_token == sample_token)
        row = self.session.execute(stmt).mappings().first()
        return dict(row) if row else None

    def scenes_with_manual(self, dataset_id: str) -> set[str]:
        return set(self.session.scalars(
            select(BoxFittingManualSample.scene_token)
            .where(BoxFittingManualSample.dataset_id == dataset_id)
            .distinct()
        ))

    # ── ボックスの参照 ────────────────────────────────────────────────────

    def list_boxes(
        self,
        dataset_id: str,
        scene_token: str,
        *,
        sample_tokens: Iterable[str] | None = None,
        with_updated_at: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """manual ボックスを {sample_token: [box, ...]} で返す.

        ボックス 0 個の sample も空リストで含める。with_updated_at なら
        ボックスの updated_at も付ける（最後に手修正した箱を選ぶのに使う）。
        """
        sample_stmt = select(
            BoxFittingManualSample.id, BoxFittingManualSample.sample_token
        ).where(
            BoxFittingManualSample.dataset_id == dataset_id,
            BoxFittingManualSample.scene_token == scene_token,
        )
        if sample_tokens is not None:
            sample_stmt = sample_stmt.where(
                BoxFittingManualSample.sample_token.in_(list(sample_tokens))
            )
        token_of = {r.id: r.sample_token for r in self.session.execute(sample_stmt)}
        result: dict[str, list[dict[str, Any]]] = {t: [] for t in token_of.values()}
        if not token_of:
            return result

        columns = [getattr(BoxFittingManualBox, k) for k in BOX_FIELDS]
        if with_updated_at:
            columns.append(BoxFittingManualBox.updated_at)
        box_stmt = (
            select(BoxFittingManualBox.id, BoxFittingManualBox.manual_sample_id, *columns)
            .where(BoxFittingManualBox.manual_sample_id.in_(list(token_of)))
            .order_by(BoxFittingManualBox.created_at, BoxFittingManualBox.id)
        )
        for r in self.session.execute(box_stmt).mappings():
            item = dict(r)
            token = token_of[item.pop("manual_sample_id")]
            item["sample_token"] = token
            result[token].append(item)
        return result

    # ── 作成・削除 ────────────────────────────────────────────────────────

    def create_samples(
        self,
        dataset_id: str,
        scene_token: str,
        boxes_by_sample: dict[str, list[dict[str, Any]]],
        *,
        source_params_id: str | None,
        status: str = MANUAL_STATUS_AUTO_ANNOTATED,
    ) -> tuple[int, int]:
        """sample 行とボックスをまとめて作る.

        Args:
            boxes_by_sample: {sample_token: [box, ...]}。空リストの sample も作る

        Returns:
            (作成した sample 数, 作成したボックス数)
        """
        now = _utcnow()
        sample_rows: list[dict[str, Any]] = []
        box_rows: list[dict[str, Any]] = []
        for token, boxes in boxes_by_sample.items():
            sample_id = str(uuid.uuid4())
            sample_rows.append({
                "id": sample_id,
                "dataset_id": dataset_id,
                "scene_token": scene_token,
                "sample_token": token,
                "status": status,
                "source_params_id": source_params_id,
                "created_at": now,
                "updated_at": now,
            })
            for box in boxes:
                box_rows.append({
                    "id": str(uuid.uuid4()),
                    "dataset_id": dataset_id,
                    "manual_sample_id": sample_id,
                    "manually_modified": False,
                    "num_points": 0,
                    "num_points_lidar": 0,
                    "has_lidar": False,
                    **_box_values(box),
                    "created_at": now,
                    "updated_at": now,
                })
        for table, rows in (
            (BoxFittingManualSample.__table__, sample_rows),
            (BoxFittingManualBox.__table__, box_rows),
        ):
            for i in range(0, len(rows), CHUNK_SIZE):
                self.session.execute(insert(table), rows[i:i + CHUNK_SIZE])
        return len(sample_rows), len(box_rows)

    def delete_scene(self, dataset_id: str, scene_token: str) -> int:
        """シーンの manual をすべて削除する（ボックスは CASCADE）. 削除した sample 数を返す."""
        scene_table = BoxFittingManualScene.__table__
        self.session.execute(
            delete(scene_table).where(
                scene_table.c.dataset_id == dataset_id, scene_table.c.scene_token == scene_token,
            )
        )
        table = BoxFittingManualSample.__table__
        result = self.session.execute(
            delete(table).where(
                table.c.dataset_id == dataset_id, table.c.scene_token == scene_token,
            )
        )
        return result.rowcount or 0

    # ── シーン単位の状態 ──────────────────────────────────────────────────

    def get_scene_state(self, dataset_id: str, scene_token: str) -> dict[str, Any] | None:
        """シーンの状態（最後の編集日時・Rerun Track Smoother の日時と診断）. 無ければ None."""
        table = BoxFittingManualScene.__table__
        row = self.session.execute(
            select(table).where(table.c.dataset_id == dataset_id,
                                table.c.scene_token == scene_token)
        ).mappings().first()
        return dict(row) if row else None

    def update_scene_state(self, dataset_id: str, scene_token: str, **values: Any) -> None:
        """シーンの状態を書き換える（行が無ければ作る）."""
        table = BoxFittingManualScene.__table__
        result = self.session.execute(
            update(table).where(table.c.dataset_id == dataset_id,
                                table.c.scene_token == scene_token).values(**values)
        )
        if not result.rowcount:
            self.session.execute(insert(table).values(
                id=str(uuid.uuid4()), dataset_id=dataset_id, scene_token=scene_token, **values))

    def touch_scene(self, dataset_id: str, scene_token: str) -> datetime:
        """manual のボックスを変更した日時を記録する."""
        now = _utcnow()
        self.update_scene_state(dataset_id, scene_token, edited_at=now)
        return now

    # ── ボックス単位の編集 ────────────────────────────────────────────────

    def get_box(self, box_id: str) -> dict[str, Any] | None:
        """ボックス 1 つ（所属 sample の token・シーン付き）."""
        columns = [getattr(BoxFittingManualBox, k) for k in BOX_FIELDS]
        stmt = (
            select(BoxFittingManualBox.id, BoxFittingManualBox.manual_sample_id,
                   BoxFittingManualSample.sample_token, BoxFittingManualSample.scene_token,
                   BoxFittingManualSample.dataset_id, *columns)
            .join(BoxFittingManualSample,
                  BoxFittingManualSample.id == BoxFittingManualBox.manual_sample_id)
            .where(BoxFittingManualBox.id == box_id)
        )
        row = self.session.execute(stmt).mappings().first()
        return dict(row) if row else None

    def list_track_boxes(
        self, dataset_id: str, scene_token: str, manual_track_id: str
    ) -> list[dict[str, Any]]:
        """シーン内で同じトラックのボックス（全 sample。updated_at 付き）."""
        columns = [getattr(BoxFittingManualBox, k) for k in BOX_FIELDS]
        stmt = (
            select(BoxFittingManualBox.id, BoxFittingManualSample.sample_token,
                   BoxFittingManualBox.updated_at, *columns)
            .join(BoxFittingManualSample,
                  BoxFittingManualSample.id == BoxFittingManualBox.manual_sample_id)
            .where(
                BoxFittingManualSample.dataset_id == dataset_id,
                BoxFittingManualSample.scene_token == scene_token,
                BoxFittingManualBox.manual_track_id == manual_track_id,
            )
        )
        return [dict(r) for r in self.session.execute(stmt).mappings()]

    def create_box(self, dataset_id: str, manual_sample_id: str, box: dict[str, Any]) -> str:
        now = _utcnow()
        box_id = str(uuid.uuid4())
        self.session.execute(insert(BoxFittingManualBox.__table__), [{
            "id": box_id,
            "dataset_id": dataset_id,
            "manual_sample_id": manual_sample_id,
            "manually_modified": False,
            "num_points": 0,
            "num_points_lidar": 0,
            "has_lidar": False,
            **_box_values(box),
            "created_at": now,
            "updated_at": now,
        }])
        return box_id

    def update_box(self, box_id: str, values: dict[str, Any], *, touch: bool = True) -> bool:
        """指定した列だけを書き換える. 行が無ければ False.

        touch=False なら updated_at を変えない（手修正の箱のトラック ID だけを
        付け替えるとき。「最後に手修正した箱」の順番を崩さないため）。
        """
        table = BoxFittingManualBox.__table__
        values = {k: v for k, v in values.items() if k in BOX_FIELDS}
        if touch:
            values["updated_at"] = _utcnow()
        result = self.session.execute(
            update(table).where(table.c.id == box_id).values(**values)
        )
        return bool(result.rowcount)

    def delete_boxes(self, box_ids: Iterable[str]) -> int:
        table = BoxFittingManualBox.__table__
        ids = list(box_ids)
        n = 0
        for i in range(0, len(ids), CHUNK_SIZE):
            n += self.session.execute(
                delete(table).where(table.c.id.in_(ids[i:i + CHUNK_SIZE]))
            ).rowcount or 0
        return n

    # ── 確認状態 ──────────────────────────────────────────────────────────

    def set_sample_status(self, manual_sample_id: str, status: str) -> None:
        table = BoxFittingManualSample.__table__
        self.session.execute(
            update(table).where(table.c.id == manual_sample_id)
            .values(status=status, updated_at=_utcnow())
        )

    def promote_scene(
        self, dataset_id: str, scene_token: str, *, from_status: str, to_status: str
    ) -> int:
        """シーンの sample のうち status が from_status のものだけを to_status にする."""
        table = BoxFittingManualSample.__table__
        result = self.session.execute(
            update(table)
            .where(
                table.c.dataset_id == dataset_id,
                table.c.scene_token == scene_token,
                table.c.status == from_status,
            )
            .values(status=to_status, updated_at=_utcnow())
        )
        return result.rowcount or 0

    # ── source='manual' のアノテーション ─────────────────────────────────

    def delete_manual_annotations(self, scene_token: str) -> int:
        """シーンの source='manual' の Instance と SampleAnnotation を消す. 消した件数を返す.

        Instance はシーンを持たないため、そのシーンの sample に付いた
        manual アノテーションから辿る。
        """
        scene_samples = select(Sample.token).where(Sample.scene_token == scene_token)
        instance_tokens = list(self.session.scalars(
            select(SampleAnnotation.instance_token)
            .where(
                SampleAnnotation.source == SOURCE_MANUAL,
                SampleAnnotation.sample_token.in_(scene_samples),
            )
            .distinct()
        ))
        ann_table = SampleAnnotation.__table__
        result = self.session.execute(
            delete(ann_table).where(
                ann_table.c.source == SOURCE_MANUAL,
                ann_table.c.sample_token.in_(scene_samples),
            )
        )
        inst_table = Instance.__table__
        for i in range(0, len(instance_tokens), CHUNK_SIZE):
            self.session.execute(
                delete(inst_table).where(
                    inst_table.c.token.in_(instance_tokens[i:i + CHUNK_SIZE]),
                    inst_table.c.source == SOURCE_MANUAL,
                )
            )
        return result.rowcount or 0
