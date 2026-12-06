"""自動アノテーションパイプラインの中間出力保存用テーブル.

パイプラインの3ステップと、それぞれの実行パラメータ（*Params）・結果テーブルの対応:

  Step 1  2D Object Detection      : Detection2DParams        → Detection2D
  Step 2  Instance Tracking (SAM2) : InstanceTracking2DParams → InstanceTracking2D
  Step 3  Depth Est. & Box Fitting : DepthEstimationParams    → DepthEstimation
                                                              → SampleAnnotation(source='auto')

*Params は「1回の推論実行」を表すレコードで、後段は前段の *Params.id を参照する。
これにより「どの検出結果からどのトラッキングが生まれたか」を辿れ、
*Params 行を削除すれば CASCADE でその実行の成果物だけが消える。
"""
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.annotation import SampleAnnotation
    from app.models.dataset import Dataset
    from app.models.scene import Scene
    from app.models.sensor import SampleData


# 推論実行の状態。3ステップの *Params で共通に使う。
#   running   : 実行中（ended_at は NULL）
#   succeeded : 正常終了。後段の入力として選ばれるのはこれだけ
#   failed    : 例外で中断
#   cancelled : ユーザーがキャンセル
#
# ended_at の NULL 判定だけでは「失敗」と「キャンセル」を区別できず、
# 「最新の成功した run」を引く問合せも書けないため、明示的な列を持つ。
RUN_STATUS_RUNNING = "running"
RUN_STATUS_SUCCEEDED = "succeeded"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_CANCELLED = "cancelled"
RUN_STATUSES = (
    RUN_STATUS_RUNNING,
    RUN_STATUS_SUCCEEDED,
    RUN_STATUS_FAILED,
    RUN_STATUS_CANCELLED,
)

# インスタンスの由来。区間境界の sample には両方が存在する:
#   prompt     … その sample のプロンプト（Detection2D のボックス）から得た結果
#   propagated … 前の区間から伝播してきた結果
# 通常表示では prompt を優先し、比較表示では左右に並べる。
# 両方を残さないと「伝播がどれだけずれたか」を後から確認できない。
INSTANCE_ORIGIN_PROMPT = "prompt"
INSTANCE_ORIGIN_PROPAGATED = "propagated"
# forward_backward_matching 用。両方向のマスクを残し、
# UI で「どちらが破綻したか」を見比べられるようにする
INSTANCE_ORIGIN_FORWARD = "forward"
INSTANCE_ORIGIN_BACKWARD = "backward"
INSTANCE_ORIGINS = (
    INSTANCE_ORIGIN_PROMPT,
    INSTANCE_ORIGIN_PROPAGATED,
    INSTANCE_ORIGIN_FORWARD,
    INSTANCE_ORIGIN_BACKWARD,
)

# track_id の引き継ぎ方式（run に記録して、表示の切り替えにも使う）
TRACK_ID_INHERITANCE_CONTINUOUS = "continuous_id"
TRACK_ID_INHERITANCE_FB = "forward_backward_matching"
TRACK_ID_INHERITANCES = (
    TRACK_ID_INHERITANCE_CONTINUOUS,
    TRACK_ID_INHERITANCE_FB,
)

# Box Fitting の結果状態。
# 「行が無い」と「実行したが作れなかった」を区別するために持つ。
# 点数不足なのか画角外なのかが分かれば、閾値を下げれば拾えるか判断できる
BOXFIT_STATUS_FITTED = "fitted"                  # 3D ボックスを生成した
BOXFIT_STATUS_TOO_FEW_POINTS = "too_few_points"  # 点数が閾値に満たない
BOXFIT_STATUS_NO_POINTS = "no_points"            # マスク内に点が無い
BOXFIT_STATUS_FAILED = "failed"                  # フィッティングが例外・破綻
# 点群は作れたが、ボックス当てはめを行っていない
BOXFIT_STATUS_NOT_FITTED = "not_fitted"
# カメラ間結合のグループに入っており、ボックスは代表行（is_primary）が持つ
BOXFIT_STATUS_MERGED = "merged"
BOXFIT_STATUSES = (
    BOXFIT_STATUS_FITTED,
    BOXFIT_STATUS_TOO_FEW_POINTS,
    BOXFIT_STATUS_NO_POINTS,
    BOXFIT_STATUS_FAILED,
    BOXFIT_STATUS_NOT_FITTED,
    BOXFIT_STATUS_MERGED,
)

# manual 編集フレームの確認状態。
#   auto-annotated : run から引き継いだだけで、人が確認していない
#   reviewed       : 作業者が確認して確定した
#   approved       : 上位者が承認した（チーム機能ができるまでは使わない）
MANUAL_STATUS_AUTO_ANNOTATED = "auto-annotated"
MANUAL_STATUS_REVIEWED = "reviewed"
MANUAL_STATUS_APPROVED = "approved"
MANUAL_STATUSES = (
    MANUAL_STATUS_AUTO_ANNOTATED,
    MANUAL_STATUS_REVIEWED,
    MANUAL_STATUS_APPROVED,
)
# Instance Tracking の Prioritize Manual で manual を優先するフレームの状態
MANUAL_STATUSES_CONFIRMED = (MANUAL_STATUS_REVIEWED, MANUAL_STATUS_APPROVED)

# Instance Tracking のプロンプトの出所
#   run             : Detection2D の run のボックスのみ
#   manual          : manual 編集ボックスのみ
#   run_prioritized : run を基本に、確定済みの manual フレームは manual を使う
BOX_PROMPT_SOURCE_RUN = "run"
BOX_PROMPT_SOURCE_MANUAL = "manual"
BOX_PROMPT_SOURCE_RUN_PRIORITIZED = "run_prioritized"
BOX_PROMPT_SOURCES = (
    BOX_PROMPT_SOURCE_RUN,
    BOX_PROMPT_SOURCE_MANUAL,
    BOX_PROMPT_SOURCE_RUN_PRIORITIZED,
)
# manual を入力に使った出所（Delete Scene Boxes の警告判定に使う）
BOX_PROMPT_SOURCES_USING_MANUAL = (
    BOX_PROMPT_SOURCE_MANUAL,
    BOX_PROMPT_SOURCE_RUN_PRIORITIZED,
)

# トラッキングの track_id 引き継ぎ判定に使う IoU の計算方法
IOU_METHOD_BOX = "box"     # マスクの外接矩形どうしの IoU
IOU_METHOD_MASK = "mask"   # マスクどうしの IoU
IOU_METHODS = (IOU_METHOD_BOX, IOU_METHOD_MASK)

# 上記マッチング時に、ラベルの一致をどこまで要求するか
IOU_LABEL_MATCH_LABEL = "label"                    # ラベル完全一致
IOU_LABEL_MATCH_CATEGORY_GROUP = "category_group"  # カテゴリグループ一致
IOU_LABEL_MATCH_NONE = "none"                      # ラベルを問わない
IOU_LABEL_MATCHES = (
    IOU_LABEL_MATCH_LABEL,
    IOU_LABEL_MATCH_CATEGORY_GROUP,
    IOU_LABEL_MATCH_NONE,
)


# =============================================================================
# Step 1: 2D Object Detection (Grounding DINO)
# =============================================================================

class Detection2DParams(Base):
    """2D物体検出の実行単位とパラメータ"""
    __tablename__ = "detection_2d_params"
    __table_args__ = (
        # 「このシーンで最後に成功した run」を引くための複合インデックス。
        # ORDER BY started_at DESC LIMIT 1 を index scan で返せる
        Index("ix_detection_2d_params_scene_started", "scene_token", "started_at"),
        # status での絞り込みを伴う検索用
        Index("ix_detection_2d_params_scene_status_started",
              "scene_token", "status", "started_at"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # 推論はシーン単位で実行する
    scene_token: Mapped[str] = mapped_column(
        ForeignKey("scenes.token", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String, nullable=False)  # 'IDEA-Research/grounding-dino-base' 等
    sample_interval: Mapped[int] = mapped_column(Integer, nullable=False)  # 推論を実施するキーフレーム間隔
    # ラベル体系のマッピング（いずれも {key: value} の dict）
    # 元 nuScenes の category_name → 推論で使用するラベル名
    nusc_category_to_label:  Mapped[dict] = mapped_column(JSON, nullable=False)
    # 推論ラベル名 → 最終的な nuScenes category_name
    label_to_nusc_category:  Mapped[dict] = mapped_column(JSON, nullable=False)
    # 推論ラベル名 → カテゴリグループ（ラベルプロンプトをまとめて推論する単位）
    label_to_category_group: Mapped[dict] = mapped_column(JSON, nullable=False)
    # 閾値はいずれもカテゴリごとに変えるため {category: value} の dict
    score_threshold:      Mapped[dict] = mapped_column(JSON, nullable=False)
    nms_same_class_ious:  Mapped[dict] = mapped_column(JSON, nullable=False)
    nms_cross_class_ious: Mapped[dict] = mapped_column(JSON, nullable=False)
    # 実行結果メタ
    num_inferences: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    # 純粋な推論時間（オーバーヘッドを除くため ended_at - started_at より短い）
    inference_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 実行状態（RUN_STATUS_* のいずれか）
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{RUN_STATUS_RUNNING}'")
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # 実行中は NULL。完了時に埋める
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    scene:   Mapped["Scene"]   = relationship()
    detection_2ds: Mapped[list["Detection2D"]] = relationship(
        back_populates="detection_2d_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    instance_tracking_params: Mapped[list["InstanceTracking2DParams"]] = relationship(
        back_populates="detection_2d_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Detection2D(Base):
    """2D物体検出の結果（Grounding DINO）"""
    __tablename__ = "detection_2ds"
    __table_args__ = (
        # 実行単位 × フレームでの取得（描画時の主クエリ）
        Index("ix_detection_2ds_params_sample_data", "detection_2d_params_id", "sample_data_token"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sample_data_token: Mapped[str] = mapped_column(
        ForeignKey("sample_data.token", ondelete="CASCADE"), nullable=False, index=True
    )
    detection_2d_params_id: Mapped[str] = mapped_column(
        ForeignKey("detection_2d_params.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # 2D bounding box（画像ピクセル座標）
    xmin:  Mapped[int] = mapped_column(Integer, nullable=False)
    ymin:  Mapped[int] = mapped_column(Integer, nullable=False)
    xmax:  Mapped[int] = mapped_column(Integer, nullable=False)
    ymax:  Mapped[int] = mapped_column(Integer, nullable=False)
    # 最終的に採用するラベル。SigLIP2 の再判定を通した後の値。
    # 再判定で削除された場合は detection_label と同じ値を残し、
    # is_deleted で区別する（NULL にすると後段のクエリが扱いづらい）
    label: Mapped[str] = mapped_column(String, nullable=False)
    # GroundingDINO が付けたラベル（再判定前）。
    # 再判定の効き具合を UI で見比べるために残す
    detection_label: Mapped[str | None] = mapped_column(String, nullable=True)
    # SigLIP2 が返した候補ラベル（"fence" や "window reflection" など）。
    # 最終ラベル（label）は対応表を通した後の値なので、
    # 「何と判定されて落ちたのか」を見るにはこちらが必要
    reclassified_as: Mapped[str | None] = mapped_column(String, nullable=True)
    # 何によって削除されたか（reclassification / ios_small / ios_big）。
    # 落ちた理由を後から確認するために残す
    deleted_by: Mapped[str | None] = mapped_column(String, nullable=True)
    # SigLIP2 の再判定で「使わない」と判定されたか（論理削除）。
    # 表示のために行は残し、Instance Tracking 以降では除外する
    is_deleted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    # GroundingDINO が実際に返した語（プロンプトに使ったサブラベル）。
    # label は sublabel を畳み込んだ結果で、後段はこちらを使わない。
    # 「van と car のどちらで拾われたか」を UI で確認するために残す
    sublabel: Mapped[str | None] = mapped_column(String, nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    sample_data: Mapped["SampleData"] = relationship(back_populates="detection_2ds")
    detection_2d_params: Mapped["Detection2DParams"] = relationship(
        back_populates="detection_2ds"
    )
    instance_tracking_2ds: Mapped[list["InstanceTracking2D"]] = relationship(
        back_populates="detection_2d",
        passive_deletes=True,
    )


class Detection2DManualFrame(Base):
    """manual 編集した 2D ボックスのフレーム（1 カメラ画像）単位の確定状態.

    推論 run とは独立に持ち、1 フレームに 1 行だけ存在する。
    ボックスが 0 個の行は「このフレームには物体が無い」と確定した状態を表す
    （行が無い＝manual が無い、と区別するためにフレーム行を持つ）。
    """
    __tablename__ = "detection_2d_manual_frames"
    __table_args__ = (
        Index("ix_detection_2d_manual_frames_scene_status", "scene_token", "status"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    scene_token: Mapped[str] = mapped_column(
        ForeignKey("scenes.token", ondelete="CASCADE"), nullable=False, index=True
    )
    # 1 フレーム 1 行の制約
    sample_data_token: Mapped[str] = mapped_column(
        ForeignKey("sample_data.token", ondelete="CASCADE"), nullable=False, unique=True
    )
    # 確認状態（MANUAL_STATUS_*）
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{MANUAL_STATUS_AUTO_ANNOTATED}'")
    )
    # ボックスを引き継いだ run（履歴用。run を消しても manual は残す）
    source_params_id: Mapped[str | None] = mapped_column(
        ForeignKey("detection_2d_params.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    scene:   Mapped["Scene"]   = relationship()
    manual_boxes: Mapped[list["Detection2DManualBox"]] = relationship(
        back_populates="manual_frame",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Detection2DManualBox(Base):
    """manual 編集した 2D ボックス（画像ピクセル座標）"""
    __tablename__ = "detection_2d_manual_boxes"
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    manual_frame_id: Mapped[str] = mapped_column(
        ForeignKey("detection_2d_manual_frames.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    xmin:  Mapped[int] = mapped_column(Integer, nullable=False)
    ymin:  Mapped[int] = mapped_column(Integer, nullable=False)
    xmax:  Mapped[int] = mapped_column(Integer, nullable=False)
    ymax:  Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    manual_frame: Mapped["Detection2DManualFrame"] = relationship(
        back_populates="manual_boxes"
    )


# =============================================================================
# Step 2: Instance Tracking (SAM2)
# =============================================================================

class InstanceTracking2DParams(Base):
    """インスタンストラッキングの実行単位とパラメータ"""
    __tablename__ = "instance_tracking_2d_params"
    __table_args__ = (
        # 「このシーンで最後に成功した run」を引くための複合インデックス。
        # ORDER BY started_at DESC LIMIT 1 を index scan で返せる
        Index("ix_instance_tracking_2d_params_scene_started", "scene_token", "started_at"),
        # status での絞り込みを伴う検索用
        Index("ix_instance_tracking_2d_params_scene_status_started",
              "scene_token", "status", "started_at"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    scene_token: Mapped[str] = mapped_column(
        ForeignKey("scenes.token", ondelete="CASCADE"), nullable=False, index=True
    )
    # プロンプトとして使用した検出結果の実行単位（系譜）。
    # manual のボックスだけをプロンプトにした場合は NULL
    detection_2d_params_id: Mapped[str | None] = mapped_column(
        ForeignKey("detection_2d_params.id", ondelete="CASCADE"), nullable=True, index=True
    )
    # プロンプトの出所（BOX_PROMPT_SOURCE_*）
    box_prompt_source: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{BOX_PROMPT_SOURCE_RUN}'")
    )
    model_name: Mapped[str] = mapped_column(String, nullable=False)  # 'facebook/sam2.1-hiera-large' 等
    # プロンプトを与える間隔。Detection2D の run から引き継ぐ
    # （manual のみの場合は UI で指定した値）
    sample_interval: Mapped[int] = mapped_column(Integer, nullable=False)
    # 1 sample あたり何フレーム使うか（1 ならキーフレームのみ）。
    # 非キーフレームは伝播の精度を上げるために使い、結果自体は表示に使わない
    num_sweeps: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    # マスク採用閾値・トラック管理
    mask_score_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    # 既存トラックと同一とみなす IoU 閾値（これ未満なら新規 track_id を発番）。
    # 前のプロンプト区間から伝播したインスタンスと、
    # 次のプロンプトで得たインスタンスの照合に使う
    new_track_iou_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    # track_id の引き継ぎ方式（TRACK_ID_INHERITANCE_*）。
    # 表示側が「Compare propagation で何を並べるか」を決めるのにも使う
    track_id_inheritance: Mapped[str] = mapped_column(
        String, nullable=False,
        server_default=text(f"'{TRACK_ID_INHERITANCE_CONTINUOUS}'"),
    )

    # 上記照合の IoU 計算方法（IOU_METHOD_*）
    iou_method: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{IOU_METHOD_BOX}'")
    )
    # 上記照合でラベル一致をどこまで要求するか（IOU_LABEL_MATCH_*）
    iou_label_match: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{IOU_LABEL_MATCH_LABEL}'")
    )
    # Detection2D の検出漏れの結合（forward_backward_matching のみ）を行ったか。
    # 区間で途切れた forward と次の区間で新規の backward を、共有するアンカーの
    # マスクで照合し、ラベルが同じで mask IoU が閾値以上なら同じ track_id にする
    miss_detection_merge: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    # 上記結合の mask IoU 閾値
    miss_detection_merge_iou_threshold: Mapped[float] = mapped_column(
        Float, nullable=False, server_default=text("0.5")
    )
    # 連続で見失った際にトラックを打ち切るフレーム数
    max_lost_frames: Mapped[int] = mapped_column(Integer, nullable=False)
    # 実行結果メタ
    num_inferences: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    num_tracks:     Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    inference_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 実行状態（RUN_STATUS_* のいずれか）
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{RUN_STATUS_RUNNING}'")
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    scene:   Mapped["Scene"]   = relationship()
    detection_2d_params: Mapped["Detection2DParams | None"] = relationship(
        back_populates="instance_tracking_params"
    )
    instance_tracking_2ds: Mapped[list["InstanceTracking2D"]] = relationship(
        back_populates="instance_tracking_2d_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    depth_estimation_params: Mapped[list["DepthEstimationParams"]] = relationship(
        back_populates="instance_tracking_2d_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class InstanceTracking2D(Base):
    """2Dインスタンスセグメンテーション＋トラッキングの結果（SAM2）.

    1行 = 1フレーム内の1インスタンス。
    """
    __tablename__ = "instance_tracking_2ds"
    __table_args__ = (
        # 実行単位 × フレームでの取得（描画時の主クエリ）
        Index(
            "ix_instance_tracking_2ds_params_sample_data",
            "instance_tracking_2d_params_id",
            "sample_data_token",
        ),
        # track_id 単位での時系列取得（トラック可視化・3D化の入力）
        Index(
            "ix_instance_tracking_2ds_params_track",
            "instance_tracking_2d_params_id",
            "track_id",
        ),
        # 由来で絞った取得（比較表示・通常表示の切り替え）
        Index(
            "ix_instance_tracking_2ds_params_origin",
            "instance_tracking_2d_params_id",
            "sample_data_token",
            "origin",
        ),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sample_data_token: Mapped[str] = mapped_column(
        ForeignKey("sample_data.token", ondelete="CASCADE"), nullable=False, index=True
    )
    instance_tracking_2d_params_id: Mapped[str] = mapped_column(
        ForeignKey("instance_tracking_2d_params.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # プロンプトとして与えた検出ボックス（トラック継続フレームでは NULL）
    detection_2d_id: Mapped[str | None] = mapped_column(
        ForeignKey("detection_2ds.id", ondelete="SET NULL"), nullable=True, index=True
    )
    # プロンプトとして与えた manual ボックス（manual を使ったフレームのみ）
    manual_box_id: Mapped[str | None] = mapped_column(
        ForeignKey("detection_2d_manual_boxes.id", ondelete="SET NULL"), nullable=True, index=True
    )
    # 実行単位内で一意なトラック識別子（カメラ channel を跨がない前提）
    track_id: Mapped[str] = mapped_column(String, nullable=False)
    # インスタンスの由来（INSTANCE_ORIGIN_*）。
    # 区間境界の sample には prompt と propagated の両方の行が入る
    origin: Mapped[str] = mapped_column(
        String, nullable=False,
        server_default=text(f"'{INSTANCE_ORIGIN_PROMPT}'"),
    )
    # 下流（Box Fitting・エクスポート）が使うべき行かどうか。
    # forward_backward_matching では 1 フレーム 1 トラックに対して
    # forward と backward の 2 行が入るため、採用した方に True を立てる。
    # 比較表示のために両方残すが、下流には 1 つだけ渡す
    is_selected: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("1")
    )
    label:    Mapped[str] = mapped_column(String, nullable=False)
    # マスク本体は COCO RLE 形式で保持: {"size": [h, w], "counts": "..."}
    # NOTE: 生の bool 配列は SQLite に載せないこと。RLE でもシーン全体で数十MB規模に
    #       なる場合は mask_path 方式（.npz をディスクに置く）へ切り替える
    mask_rle:  Mapped[dict] = mapped_column(JSON, nullable=False)
    mask_area: Mapped[int]  = mapped_column(Integer, nullable=False)
    # マスクの外接矩形（描画・デバッグ用のキャッシュ）
    xmin: Mapped[int] = mapped_column(Integer, nullable=False)
    ymin: Mapped[int] = mapped_column(Integer, nullable=False)
    xmax: Mapped[int] = mapped_column(Integer, nullable=False)
    ymax: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 3D 化の結果ひも付けられた Instance（Step 3 完了後に埋まる）
    instance_token: Mapped[str | None] = mapped_column(
        ForeignKey("instances.token", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    manually_modified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    sample_data: Mapped["SampleData"] = relationship(back_populates="instance_tracking_2ds")
    instance_tracking_2d_params: Mapped["InstanceTracking2DParams"] = relationship(
        back_populates="instance_tracking_2ds"
    )
    detection_2d: Mapped["Detection2D | None"] = relationship(
        back_populates="instance_tracking_2ds"
    )
    box_fittings: Mapped[list["BoxFitting3D"]] = relationship(
        back_populates="instance_tracking_2d",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


# =============================================================================
# Step 3: Depth Estimation & Box Fitting (Depth-Anything-3)
# =============================================================================

class DepthEstimationParams(Base):
    """深度推定＋3Dボックスフィッティングの実行単位とパラメータ"""
    __tablename__ = "depth_estimation_params"
    __table_args__ = (
        # 「このシーンで最後に成功した run」を引くための複合インデックス。
        # ORDER BY started_at DESC LIMIT 1 を index scan で返せる
        Index("ix_depth_estimation_params_scene_started", "scene_token", "started_at"),
        # status での絞り込みを伴う検索用
        Index("ix_depth_estimation_params_scene_status_started",
              "scene_token", "status", "started_at"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    scene_token: Mapped[str] = mapped_column(
        ForeignKey("scenes.token", ondelete="CASCADE"), nullable=False, index=True
    )
    # マスクの供給元となるトラッキング実行単位（系譜）
    instance_tracking_2d_params_id: Mapped[str] = mapped_column(
        ForeignKey("instance_tracking_2d_params.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String, nullable=False)  # 'facebook/map-anything-apache' 等
    # 処理する sample の間隔。Box Fitting は全 sample を対象にするので通常 1。
    # プロンプト間隔（4 等）は instance_tracking_2d_params 側を辿れば分かる
    sample_interval: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))

    # LiDAR 点群を「フィッティングに使うか」。
    # 読み込みと地面除去は use_lidar に関係なく常に実施する
    # （UI が比較用に生 LiDAR と地面を表示できるようにするため）
    use_lidar: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    # 1 sample あたりに統合する LiDAR sweep 数（1 ならキーフレームのみ）
    num_lidar_sweeps: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )

    # 以降は UI のタブに対応した設定群。
    # アルゴリズムが固まりきっていないため、個別カラムではなく JSON で持つ。
    # Detection2DParams が閾値を dict で持っているのと同じ流儀で、
    # パラメータが増減してもマイグレーションが要らない
    # NOTE: server_default を付けること。付けないと NOT NULL の列を
    # 既存行のあるテーブルへ追加できず、マイグレーションが失敗する
    mask_params: Mapped[dict] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    depth_params: Mapped[dict] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    lidar_params: Mapped[dict] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    box_fitting_params: Mapped[dict] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    # カメラ跨ぎの結合の設定。空なら結合していない run
    merge_params: Mapped[dict] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    # 結合の診断情報（グループ一覧と、却下された辺の理由）。
    # 「なぜ結合されなかったか」を後から確認するために残す
    merge_diagnostics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # ボックスの規定長と向きによる結合（box_merged_track_id を決める）の診断情報
    box_merge_diagnostics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 動き（静止 / カルマンスムーザー）に応じた補正のトラック単位の診断情報
    # （静止 / 移動 / 短い、中央値の位置、結合した組など）
    track_smoother_diagnostics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 実行結果メタ
    num_inferences: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    num_boxes:      Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    inference_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 実行状態（RUN_STATUS_* のいずれか）
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{RUN_STATUS_RUNNING}'")
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    scene:   Mapped["Scene"]   = relationship()
    instance_tracking_2d_params: Mapped["InstanceTracking2DParams"] = relationship(
        back_populates="depth_estimation_params"
    )
    depth_estimations: Mapped[list["DepthEstimation"]] = relationship(
        back_populates="depth_estimation_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    lidar_pointclouds: Mapped[list["LidarPointcloud"]] = relationship(
        back_populates="depth_estimation_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    box_fittings: Mapped[list["BoxFitting3D"]] = relationship(
        back_populates="depth_estimation_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    # この実行で生成された3Dボックス（source='auto'）
    # この実行が生成した3Dボックスは、実行単位の削除で一緒に消す（再推論のやり直し用）。
    # GT（source='imported'）は depth_estimation_params_id が NULL なのでこの集合に入らず残る
    annotations: Mapped[list["SampleAnnotation"]] = relationship(
        back_populates="depth_estimation_params",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DepthEstimation(Base):
    """深度推定の結果（1行 = 1カメラフレーム）.

    深度マップ本体は DB に入れず、.npz としてディスクに保存してパスのみ保持する。
    """
    __tablename__ = "depth_estimations"
    __table_args__ = (
        Index(
            "ix_depth_estimations_params_sample_data",
            "depth_estimation_params_id",
            "sample_data_token",
        ),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sample_data_token: Mapped[str] = mapped_column(
        ForeignKey("sample_data.token", ondelete="CASCADE"), nullable=False, index=True
    )
    depth_estimation_params_id: Mapped[str] = mapped_column(
        ForeignKey("depth_estimation_params.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # 深度マップ .npz のパス（settings.DERIVED_ROOT からの相対パス）
    depth_path: Mapped[str] = mapped_column(String, nullable=False)
    # 保存した深度マップの解像度。容量を抑えるため元画像の 1/2 で保存する。
    # 読み出し側が内部パラメータをスケールし直すのに必要（記録しないと
    # 保存倍率を変えたときに過去 run の点群がずれる）
    depth_width:  Mapped[int | None] = mapped_column(Integer, nullable=True)
    depth_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # LiDAR に合わせたスケール補正係数（depth_metric = raw * scale + shift）
    scale: Mapped[float | None] = mapped_column(Float, nullable=True)
    shift: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 補正後の統計（UI のカラーマップレンジ決定に使用）
    min_depth: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_depth: Mapped[float | None] = mapped_column(Float, nullable=True)
    # LiDAR と混合した後の有効点数
    num_points: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    sample_data: Mapped["SampleData"] = relationship(back_populates="depth_estimations")
    depth_estimation_params: Mapped["DepthEstimationParams"] = relationship(
        back_populates="depth_estimations"
    )


class LidarPointcloud(Base):
    """LiDAR 点群の統合結果（1行 = 1 sample）.

    キーフレームと直近 sweep を統合し、キーフレームの ego 座標へ揃えたもの。
    点群本体と地面マスクは .npz でディスクに保存し、パスのみ保持する
    （10 sweep で 34 万点あり、DB に入れるサイズではない）。

    webapp 側に Patchwork++ が無く、地面判定を再現できないため、
    表示用に判定結果ごと保存しておく必要がある。
    """
    __tablename__ = "lidar_pointclouds"
    __table_args__ = (
        Index(
            "ix_lidar_pointclouds_params_sample",
            "depth_estimation_params_id",
            "sample_token",
        ),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sample_token: Mapped[str] = mapped_column(
        ForeignKey("samples.token", ondelete="CASCADE"), nullable=False, index=True
    )
    # 統合の基準にしたキーフレームの LiDAR sample_data（座標系の基準）
    sample_data_token: Mapped[str] = mapped_column(
        ForeignKey("sample_data.token", ondelete="CASCADE"), nullable=False, index=True
    )
    depth_estimation_params_id: Mapped[str] = mapped_column(
        ForeignKey("depth_estimation_params.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    # .npz のパス（settings.DERIVED_ROOT からの相対パス）。
    # points: (N, 3) float32、ground_mask: (N,) bool を含む
    pointcloud_path: Mapped[str] = mapped_column(String, nullable=False)
    # 保存した点群の座標系。'ego' 固定だが、後から LiDAR 座標へ変えたときに
    # 過去 run を誤って解釈しないよう明示的に持つ
    coordinate_frame: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text("'ego'")
    )
    num_sweeps:       Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    num_points:       Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    num_ground_points: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    depth_estimation_params: Mapped["DepthEstimationParams"] = relationship(
        back_populates="lidar_pointclouds"
    )


class BoxFitting3D(Base):
    """3D ボックスフィッティングの結果（1行 = 1インスタンス）.

    最終成果物である 3D ボックスは SampleAnnotation（global 座標、source='auto'）
    に入る。こちらはその中間出力と来歴を持つ:
      - フィッティングに使った点群（間引き済み）
      - クロージング後のマスク
      - 生成できなかった場合の理由

    ボックスを作れなかったインスタンスも行として残す。
    そうしないと「なぜ 3D ボックスが無いのか」を UI で説明できない。
    """
    __tablename__ = "box_fittings"
    __table_args__ = (
        # フレーム単位の取得（画像に重ねる表示）
        Index("ix_box_fittings_params_sample_data",
              "depth_estimation_params_id", "sample_data_token"),
        # トラック単位の取得（時系列の確認）
        Index("ix_box_fittings_params_track",
              "depth_estimation_params_id", "track_id"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    depth_estimation_params_id: Mapped[str] = mapped_column(
        ForeignKey("depth_estimation_params.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    # 由来となったトラッキングのインスタンス（マスクと track_id の供給元）
    instance_tracking_2d_id: Mapped[str] = mapped_column(
        ForeignKey("instance_tracking_2ds.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    # フレーム単位で引くための冗長キー（トラッキング行を辿らずに済む）
    sample_data_token: Mapped[str] = mapped_column(
        ForeignKey("sample_data.token", ondelete="CASCADE"), nullable=False, index=True
    )
    # 生成した 3D ボックス。作れなかった場合は NULL
    sample_annotation_token: Mapped[str | None] = mapped_column(
        ForeignKey("sample_annotations.token", ondelete="SET NULL"),
        nullable=True, index=True,
    )
    track_id: Mapped[str] = mapped_column(String, nullable=False)
    label:    Mapped[str] = mapped_column(String, nullable=False)

    # クロージング処理後のマスク（COCO 非圧縮 RLE）。
    # webapp に OpenCV も scipy も無く再計算できないため保存する
    mask_rle_closed: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # --- 点群（ego 座標、ボクセル間引き済み）-------------------------------
    # {"points": [[x, y, z], ...]} の形。表示用に上限を設けて保存する。
    # **フィッティングに実際に使われた点群**の記録であり、
    # 後から run を見返したときに当時の結果をそのまま再現するために持つ。
    #
    # NOTE: ROR / DBSCAN の適用「前」は保存しない。
    # 保存済みの深度マップとクロージング後マスクから再生成できるため
    # （推論サーバーの再フィルタ用エンドポイント経由）、
    # 持つと同じ情報の二重管理になる。
    points_depth_ego: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    points_lidar_ego: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 当てはめ・結合に深度点群を使ったか。
    # LiDAR 点が十分にあるインスタンスでは False になり、LiDAR だけで当てる。
    # **表示でも「実際に使った点群」を出すのに要る**ので列として持つ
    # （run の閾値から導出もできるが、条件を 2 箇所に書くとずれる）
    depth_used: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("1")
    )
    # 小物体用の処理（収縮・深度点群の ROR/DBSCAN の緩和）を適用したか。
    # **再フィルタでも同じ扱いにするために要る**（クロージング後のマスクから
    # は元の短辺が分からないので、判定し直せない）
    is_small_mask: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    # L 字フィルタの結果。{"depth": {...}, "lidar": {...}}（適用しなければ None）。
    # 各値は applied / num_removed / theta_deg / lines など。
    # 再フィルタ（Apply）の結果と突き合わせ、推論時と一致するかを確かめる
    lshape_filter: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 距離フィルタの結果。{"depth": {...}, "lidar": {...}}（適用しなければ None）。
    # 各値は applied / method / num_removed / num_points と方式ごとの値
    # （long_side: ref_distance / long_side / lower_distance / upper_distance、
    #   dbscan: num_clusters / num_noise / kept_cluster_size / kept_cluster_distance /
    #   other_cluster_size / other_cluster_distance）
    distance_filter: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # LiDAR を基準に補正した深度点群。補正できなかった場合は None
    # （points_depth_ego が補正前。UI で見比べられるよう両方残す）
    points_depth_corrected_ego: Mapped[dict | None] = mapped_column(
        JSON, nullable=True
    )
    # 補正の係数と効き具合。{"method", "scale", "offset", "num_points",
    # "residual_before", "residual_after"}。補正していなければ None
    depth_correction: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 間引き前の実点数。信頼度の判断にはこちらを使う
    # （間引き後の点数を使うと、上限で頭打ちになって判断できない）
    num_points_depth: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    num_points_lidar: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    # ROR / DBSCAN を通した後の点数（間引き前）。
    # フィルタで何割落ちたかを UI で示すのに使う
    num_points_depth_kept: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    num_points_lidar_kept: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    # DA3 点群を LiDAR に合わせる際の補正（points_metric = raw * scale + shift）
    depth_align_scale: Mapped[float | None] = mapped_column(Float, nullable=True)
    depth_align_shift: Mapped[float | None] = mapped_column(Float, nullable=True)

    # カメラ跨ぎで結合した後のトラック ID。
    # track_id はカメラ内でのみ一意なので、同一物体が複数カメラに
    # 写ると別トラックになる。それを束ねた ID がこちら。
    # エクスポートの Instance はこの単位で作る
    global_track_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # 凸包の IoS で結合した後のトラック ID（global_track_id はこれをさらに
    # ボックスの規定長と向きで結合したもの）。導入前の run では NULL
    hull_merged_track_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # ボックスの規定長と向きで結合した後のトラック ID（global_track_id は
    # これをさらにトラックの動きに基づき結合したもの）。導入前の run では NULL
    # （global_track_id がそれに当たる）
    box_merged_track_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # グループの代表行か。結合したグループの 3D ボックスは
    # **代表 1 行にだけ**入れる（全行に入れると BEV 表示で同じ箱が重なる）。
    # 点群は各行が自分のカメラのものを保持する
    is_primary: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("1")
    )

    # 推定に使った凸包（BEV の XY 平面）。{"points": [[x, y], ...]}
    # UI で「hull を重ねる」表示に使う。点群から再計算もできるが、
    # webapp 側に凸包の実装を増やさず、当時の推定過程をそのまま残す
    hull_xy: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # --- フィッティング結果（ego 座標）------------------------------------
    # SampleAnnotation は global 座標なので、デバッグのたびに ego へ戻すのを避ける
    center_ego: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [x, y, z]
    size_wlh:   Mapped[list | None] = mapped_column(JSON, nullable=True)  # [w, l, h]
    yaw_ego:    Mapped[float | None] = mapped_column(Float, nullable=True)  # [rad]
    fitting_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 手法ごとの指標（occlusion_area、探索した角度など）。
    # 手法を増やすたびに列を足さずに済むよう JSON で持つ。
    # fitting_score は手法をまたいで比較できる値（大きいほど良い）に統一し、
    # 「小さいほど良い」ような指標はこちらへ入れる
    fit_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 結果状態（BOXFIT_STATUS_* のいずれか）
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{BOXFIT_STATUS_FITTED}'")
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    manually_modified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    depth_estimation_params: Mapped["DepthEstimationParams"] = relationship(
        back_populates="box_fittings"
    )
    instance_tracking_2d: Mapped["InstanceTracking2D"] = relationship(
        back_populates="box_fittings"
    )


class BoxFittingManualSample(Base):
    """manual 編集した 3D ボックスの sample 単位の確定状態.

    推論 run とは独立に持ち、1 sample に 1 行だけ存在する（manual は 1 シーン 1 つ）。
    ボックスが 0 個の行は「この sample には物体が無い」と確定した状態を表す。
    """
    __tablename__ = "box_fitting_manual_samples"
    __table_args__ = (
        Index("ix_box_fitting_manual_samples_scene_status", "scene_token", "status"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    scene_token: Mapped[str] = mapped_column(
        ForeignKey("scenes.token", ondelete="CASCADE"), nullable=False, index=True
    )
    # 1 sample 1 行の制約
    sample_token: Mapped[str] = mapped_column(
        ForeignKey("samples.token", ondelete="CASCADE"), nullable=False, unique=True
    )
    # 確認状態（MANUAL_STATUS_*）
    status: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text(f"'{MANUAL_STATUS_AUTO_ANNOTATED}'")
    )
    # ボックスを引き継いだ run。点群・凸包の表示はこの run の保存値を読む。
    # 参照されている run（と CASCADE でこの run を消す上流の run）は削除できない。
    # ON DELETE は指定しない（NO ACTION）。文の終わりに検査されるので、データセット・
    # シーンの削除で run と manual が一緒に CASCADE で消える場合は通る
    source_params_id: Mapped[str | None] = mapped_column(
        ForeignKey("depth_estimation_params.id"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    scene:   Mapped["Scene"]   = relationship()
    manual_boxes: Mapped[list["BoxFittingManualBox"]] = relationship(
        back_populates="manual_sample",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class BoxFittingManualBox(Base):
    """manual 編集した 3D ボックス（その sample の基準 ego 座標）"""
    __tablename__ = "box_fitting_manual_boxes"
    __table_args__ = (
        # トラック単位の取得（サイズの反映・結合・Delete Track）
        Index("ix_box_fitting_manual_boxes_sample_track", "manual_sample_id", "manual_track_id"),
    )
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    manual_sample_id: Mapped[str] = mapped_column(
        ForeignKey("box_fitting_manual_samples.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    # シーン内で一意なトラック ID（初期値は引き継いだ run の global_track_id）
    manual_track_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    label: Mapped[str] = mapped_column(String, nullable=False)
    center_ego: Mapped[list] = mapped_column(JSON, nullable=False)  # [x, y, z]
    size_wlh:   Mapped[list] = mapped_column(JSON, nullable=False)  # [w, l, h]
    yaw_ego:    Mapped[float] = mapped_column(Float, nullable=False)  # [rad]
    # 手で編集したか。Rerun Track Smoother はこの印のボックスを補正しない
    manually_modified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    # 引き継ぎ元の Box Fitting の代表行（run を消すと NULL）
    source_box_fitting_id: Mapped[str | None] = mapped_column(
        ForeignKey("box_fittings.id", ondelete="SET NULL"), nullable=True, index=True
    )
    # --- 寸法補正・結合・Track Smoother に使う値（run を消しても使えるよう複製する）---
    # 点数が最も多いカメラの位置（基準 ego 座標の XY）。見えている面の判定に使う
    sensor_origin_xy: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # 結合したカメラの凸包をまとめたもの（BEV の XY）。{"points": [[x, y], ...]}
    hull_xy: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 当てはめに使った点数（結合の向きの重み・ラベルの採用に使う）
    num_points: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    # LiDAR の実点数（sample_annotations.num_lidar_pts に入れる）
    num_points_lidar: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    # 当てはめた点群に LiDAR 点を含むか（Track Smoother の観測ノイズの切り替え）
    has_lidar: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0")
    )
    # 引き継ぎ元の run で、この箱にまとめられたインスタンスの鍵（box_merged_track_id 等）。
    # 点群をこの箱のトラックの色で描くために使う。Merge with Selected で合体したら合わせる
    source_member_keys: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # 最後の Rerun Track Smoother の記録（Track Smoother タブの表示用）。
    # {"motion_correction": {...}, "motion_corrected": {center_ego, size_wlh, yaw_ego}}
    track_smoother_record: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    manual_sample: Mapped["BoxFittingManualSample"] = relationship(
        back_populates="manual_boxes"
    )


class BoxFittingManualScene(Base):
    """manual 編集のシーン単位の状態（最後の編集日時と、Rerun Track Smoother の診断）."""
    __tablename__ = "box_fitting_manual_scenes"
    # Columns
    id:         Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    scene_token: Mapped[str] = mapped_column(
        ForeignKey("scenes.token", ondelete="CASCADE"), nullable=False, unique=True
    )
    # manual のボックスを最後に変更した日時（Rerun の結果が古いかの判定に使う）
    edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # 最後に Rerun Track Smoother を実行した日時と、その診断（run の track_smoother_diagnostics と同じ形）
    track_smoother_ran_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True)
    track_smoother_diagnostics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Relationships
    dataset: Mapped["Dataset"] = relationship()
    scene:   Mapped["Scene"]   = relationship()
