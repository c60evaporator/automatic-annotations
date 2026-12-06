"""Depth Boxfitting の manual 編集から参照されている run の数え上げ.

manual の sample は引き継ぎ元の Depth run（``source_params_id``）を参照する。
Detection2D run → Instance Tracking run → Depth run は CASCADE で連鎖して消えるので、
上流の run も、その先の Depth run が manual から参照されていれば削除できない。
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.ann_intermediate import (
    BoxFittingManualSample,
    DepthEstimationParams,
    Detection2DParams,
    InstanceTracking2DParams,
)


class RunReferencedByManualError(ValueError):
    """manual 編集から参照されている run を削除しようとした."""


def _count_by_depth_run():
    return select(func.count()).select_from(BoxFittingManualSample)


def depth_run_manual_count():
    """Depth run ごとの、参照している manual の sample 数（相関サブクエリ）."""
    return (
        _count_by_depth_run()
        .where(BoxFittingManualSample.source_params_id == DepthEstimationParams.id)
        .scalar_subquery()
    )


def tracking_run_manual_count():
    """Instance Tracking run ごとの、その先の Depth run を参照している manual の sample 数."""
    return (
        _count_by_depth_run()
        .join(DepthEstimationParams,
              BoxFittingManualSample.source_params_id == DepthEstimationParams.id)
        .where(DepthEstimationParams.instance_tracking_2d_params_id
               == InstanceTracking2DParams.id)
        .scalar_subquery()
    )


def detection_run_manual_count():
    """Detection2D run ごとの、その先の Depth run を参照している manual の sample 数."""
    return (
        _count_by_depth_run()
        .join(DepthEstimationParams,
              BoxFittingManualSample.source_params_id == DepthEstimationParams.id)
        .join(InstanceTracking2DParams,
              DepthEstimationParams.instance_tracking_2d_params_id
              == InstanceTracking2DParams.id)
        .where(InstanceTracking2DParams.detection_2d_params_id == Detection2DParams.id)
        .scalar_subquery()
    )


def ensure_not_referenced(session: Session, model, count_expr, params_id: str) -> None:
    """manual から参照されていれば RunReferencedByManualError を投げる."""
    count = session.scalar(select(count_expr).where(model.id == params_id)) or 0
    if count:
        raise RunReferencedByManualError(block_message(count))


def block_message(nbr_manual_samples: int) -> str:
    """manual が参照している run を削除できない理由（UI の表示と例外で共有）."""
    return (f"この run は Depth Boxfitting の manual編集（{nbr_manual_samples} sample）から"
            "参照されているため削除できません。先に manual 編集モードの Delete Scene Boxes で"
            "manual を削除してください")
