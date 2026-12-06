"""Depth Estimation & Box Fitting のリクエスト／レスポンススキーマ.

処理は 3 段階で、粒度がそれぞれ違う:

  1. 深度推定    … カメラ × sample（カメラを外側にループする。
                    姿勢付きモデルは同一カメラの連続フレームをウィンドウで推定）
  2. LiDAR 統合  … sample（sweep をキーフレーム座標へ揃えて合体）
  3. Box Fitting … インスタンス

LiDAR の読み込みと地面除去は use_lidar に関係なく常に実施する。
UI が比較用に生 LiDAR と地面を表示できるようにするためで、
use_lidar は「フィッティングに使うか」だけを制御する。

深度マップと LiDAR 点群は DERIVED_ROOT へ直接書き、パスだけを返す。
書き込み先は webapp が先に作成した run の id（params_id）で決まる。
ジョブ id ではなく run の id にするのは、後から
「この run のファイル」をディレクトリごと消せるようにするため。
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SensorFrame(BaseModel):
    """処理対象のセンサーフレーム（カメラ・LiDAR 共通）."""
    sample_data_token: str
    sample_token: str
    filename: str
    channel: str
    sample_idx: int = 0
    timestamp: int = 0
    # LiDAR の sweep 統合で、キーフレーム（座標系の基準）を見分けるのに使う
    is_key_frame: bool = True
    width: int | None = None
    height: int | None = None
    # 座標変換に使う。webapp が DB から解決したものをそのまま渡す
    ego_pose: dict[str, Any] = Field(default_factory=dict)
    calibrated_sensor: dict[str, Any] = Field(default_factory=dict)


class InstanceRef(BaseModel):
    """マスクの供給元となるトラッキングのインスタンス."""
    instance_tracking_2d_id: str
    sample_data_token: str
    track_id: str
    label: str
    mask_rle: dict[str, Any]  # COCO 非圧縮 RLE


class BoxFittingRequest(BaseModel):
    dataroot: str
    # 書き込み先の run（webapp が先に作成済み）
    params_id: str
    # DERIVED_ROOT からの相対パス。既に params_id を含む
    output_dir: str

    camera_frames: list[SensorFrame] = Field(min_length=1)
    # sample ごとのキーフレーム（座標系の基準）
    lidar_frames: list[SensorFrame] = Field(default_factory=list)
    # 統合対象の LiDAR フレーム（sweep 含む）。
    # webapp 側が num_lidar_sweeps に応じて選び、時刻順で渡す
    lidar_sweeps: list[SensorFrame] = Field(default_factory=list)
    instances: list[InstanceRef] = Field(default_factory=list)

    # LiDAR をフィッティングに使うか（読み込みと地面除去は常に行う）
    use_lidar: bool = False
    num_lidar_sweeps: int = 1
    # 自車の車体が占める範囲（ego 座標）。{"x": [min,max], "y": ..., "z": ...}。
    # ここに入る LiDAR 点は自車の反射なので落とす。空なら落とさない
    ego_box: dict[str, Any] = Field(default_factory=dict)

    # 深度推定モデルの HuggingFace ID。None ならサーバーの DEFAULT_DEPTH_MODEL
    depth_model: str | None = None

    # UI のタブに対応した設定群。
    # 姿勢付きモデルでは depth_params の window_size / stride を使う
    mask_params: dict[str, Any] = Field(default_factory=dict)
    depth_params: dict[str, Any] = Field(default_factory=dict)
    lidar_params: dict[str, Any] = Field(default_factory=dict)
    box_fitting_params: dict[str, Any] = Field(default_factory=dict)
    # ROR の nb_points にかけるラベルごとの倍率。
    # ラベル体系は webapp 側の設定なので、解決済みのものを受け取る
    nb_points_ratio: dict[str, float] = Field(default_factory=dict)
    # sample ごとの基準 ego_pose（{sample_token: ego_pose}）。
    # カメラごとに sample_data の時刻が違うため、点群の「ego 座標」の基準も
    # カメラ間でずれる。カメラを跨いで点群を比べる前に、ここへ揃える。
    # 空なら変換しない（従来どおりカメラ自身の ego 座標のまま）
    reference_ego_poses: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # LiDAR を基準に深度点群を補正する方式（scale / shift / affine）。
    # None なら補正せず、深度点群のみで当てはめる
    depth_correction_method: str | None = None
    # カメラ跨ぎの結合。空なら結合しない（カメラごとに当てはめる）
    merge_params: dict[str, Any] = Field(default_factory=dict)
    # merge_params の label_match='category_group' で使う
    label_to_category_group: dict[str, str] = Field(default_factory=dict)

    # DB へ保存する点群の上限（間引き後）
    stored_points_max: int = 500
    # 深度マップの保存倍率。1/2 で容量 1/4
    depth_downscale: float = 0.5

    stub_delay_sec: float | None = None


class DepthEstimationResult(BaseModel):
    """深度推定の結果（1 カメラフレーム）."""
    sample_data_token: str
    depth_path: str
    depth_width: int
    depth_height: int
    scale: float | None = None
    shift: float | None = None
    min_depth: float | None = None
    max_depth: float | None = None
    num_points: int = 0
    error: str | None = None


class LidarPointcloudResult(BaseModel):
    """LiDAR 統合点群の結果（1 sample）."""
    sample_token: str
    sample_data_token: str
    pointcloud_path: str
    coordinate_frame: str = "ego"
    num_sweeps: int = 1
    num_points: int = 0
    num_ground_points: int = 0
    error: str | None = None
    # 自車の反射として落とした数
    num_points_ego_removed: int = 0


class BoxFittingResult(BaseModel):
    """Box Fitting の結果（1 インスタンス）.

    ボックスを作れなかった場合も status 付きで返す。
    「点が少なすぎた」のか「マスク内に点が無い」のかで、
    閾値を下げれば拾えるかどうかの判断が変わる。
    """
    instance_tracking_2d_id: str
    sample_data_token: str
    track_id: str
    label: str
    status: str
    mask_rle_closed: dict[str, Any] | None = None
    # {"points": [[x, y, z], ...]}（ego 座標、間引き済み）
    points_depth_ego: dict[str, Any] | None = None
    points_lidar_ego: dict[str, Any] | None = None
    # 間引き前の実点数。信頼度の判断にはこちらを使う
    num_points_depth: int = 0
    num_points_lidar: int = 0
    depth_align_scale: float | None = None
    depth_align_shift: float | None = None
    center_ego: list[float] | None = None
    size_wlh: list[float] | None = None
    yaw_ego: float | None = None
    fitting_score: float | None = None
    # 当てはめに使った凸包（BEV）。UI で重ねて表示する
    hull_xy: dict[str, Any] | None = None
    # 手法固有の指標（occlusion_area など）
    fit_metrics: dict[str, Any] | None = None
    # 当てはめ・結合に深度点群を使ったか（LiDAR が十分なら False）
    depth_used: bool = True
    # LiDAR を基準に補正した深度点群と、その係数
    points_depth_corrected_ego: dict[str, Any] | None = None
    depth_correction: dict[str, Any] | None = None
    # 凸包の IoS で結合した後のトラック ID
    hull_merged_track_id: str | None = None
    # ボックスの規定長と向きでさらに結合した後のトラック ID
    box_merged_track_id: str | None = None
    # 動きに基づきさらに結合した後のトラック ID（最終的なトラック）
    global_track_id: str | None = None
    # グループの代表行か（ボックスは代表 1 行にだけ入る）
    is_primary: bool = True
    # 小物体用の処理（収縮・ROR/DBSCAN の緩和）を適用したか
    is_small_mask: bool = False
    # L 字フィルタの結果（{"depth": {...}, "lidar": {...}}、適用しなければ None）
    lshape_filter: dict[str, Any] | None = None
    # 距離フィルタの結果（{"depth": {...}, "lidar": {...}}、適用しなければ None）
    distance_filter: dict[str, Any] | None = None
    error: str | None = None


class RefilterInstance(BaseModel):
    """再フィルタ対象のインスタンス."""
    id: str
    track_id: str | None = None
    label: str | None = None
    # クロージング後のマスク（DB に保存済みのものをそのまま渡す）
    mask_rle_closed: dict[str, Any]
    # 推論時に小物体と判定されたか。ROR / DBSCAN の倍率を同じにかける
    is_small_mask: bool = False


class RefilterFrame(BaseModel):
    """再フィルタ対象のフレーム."""
    # DERIVED_ROOT からの相対パス（DepthEstimation.depth_path）
    depth_path: str
    calibrated_sensor: dict[str, Any]
    instances: list[RefilterInstance] = Field(default_factory=list)
    # .npz に内部パラメータが無い run 向けのフォールバック
    width: int | None = None
    height: int | None = None
    # LiDAR 側の再フィルタに使う（DERIVED_ROOT からの相対パス）
    lidar_path: str | None = None
    ego_pose: dict[str, Any] | None = None
    reference_ego_pose: dict[str, Any] | None = None
    # L 字フィルタで LiDAR 点の「手前」を決めるのに使う（LiDAR の位置）
    lidar_calibrated_sensor: dict[str, Any] | None = None
    lidar_ego_pose: dict[str, Any] | None = None


class RefilterRequest(BaseModel):
    """保存済みの深度マップから点群を作り直す.

    パラメータ調整のたびにパイプライン全体を回さずに済ませるためのもの。
    点群そのものは送らず、**保存済みファイルのパスとマスクだけ**を渡す
    （/derived は webapp と共有マウントされている）。
    """
    frames: list[RefilterFrame] = Field(min_length=1)
    depth_params: dict[str, Any] = Field(default_factory=dict)
    # LiDAR 側の外れ値除去。深度とは別のパラメータを使う
    lidar_params: dict[str, Any] = Field(default_factory=dict)
    min_lidar_points: int = 0
    # 深度点群の補正も作り直す（LiDAR が変われば係数も変わる）
    depth_correction_method: str | None = None
    max_lidar_points_for_depth: int = 0
    # ROR の nb_points にかけるラベルごとの倍率
    nb_points_ratio: dict[str, float] = Field(default_factory=dict)
    stored_points_max: int = 500
    max_depth: float | None = None
    # L 字フィルタの共通設定（run の box_fitting_params["lshape"]）。
    # 点群ごとの設定は depth_params / lidar_params の lshape_* に入る
    lshape_params: dict[str, Any] = Field(default_factory=dict)
    # 距離フィルタの設定（run の box_fitting_params["distance_filter"] に
    # 想定サイズ box_sizes を足したもの）
    distance_params: dict[str, Any] = Field(default_factory=dict)


class RefilterInstanceResult(BaseModel):
    id: str
    track_id: str | None = None
    label: str | None = None
    is_small_mask: bool = False
    # 間引き前の点数（フィルタ前 / フィルタ後）
    num_points_raw: int = 0
    num_points_kept: int = 0
    # 間引き後の座標。前後で同じボクセルサイズを使う
    points_raw_ego: dict[str, Any] | None = None
    points_filtered_ego: dict[str, Any] | None = None
    # LiDAR 側
    num_lidar_raw: int = 0
    num_lidar_kept: int = 0
    points_lidar_raw_ego: dict[str, Any] | None = None
    points_lidar_filtered_ego: dict[str, Any] | None = None
    # 深度点群を使うか、と補正後の点群
    depth_used: bool = True
    depth_correction: dict[str, Any] | None = None
    points_corrected_raw_ego: dict[str, Any] | None = None
    points_corrected_filtered_ego: dict[str, Any] | None = None
    # L 字フィルタ後。適用しなかったインスタンスは None（ROR/DBSCAN 後と同じ）
    points_lshape_ego: dict[str, Any] | None = None
    points_corrected_lshape_ego: dict[str, Any] | None = None
    points_lidar_lshape_ego: dict[str, Any] | None = None
    lshape_filter: dict[str, Any] | None = None
    # 距離フィルタ後（L 字フィルタの後）。適用しなかったインスタンスは None
    points_distance_ego: dict[str, Any] | None = None
    points_corrected_distance_ego: dict[str, Any] | None = None
    points_lidar_distance_ego: dict[str, Any] | None = None
    distance_filter: dict[str, Any] | None = None


class RefilterResponse(BaseModel):
    instances: list[RefilterInstanceResult]
    elapsed_sec: float


class TrackSmootherBox(BaseModel):
    """Track Smoother を再実行する manual のボックス（基準 ego 座標）."""
    id: str
    track_id: str
    label: str | None = None
    sample_token: str
    center_ego: list[float]
    size_wlh: list[float]
    yaw_ego: float = 0.0
    # 当てはめ時のセンサー原点（観測ノイズの距離に使う。Add BBox の箱は無い）
    sensor_origin_xy: list[float] | None = None
    has_lidar: bool = False
    # 手修正のボックス。観測には使うが、位置・角度・寸法を変えない
    fixed: bool = False


class TrackSmootherRequest(BaseModel):
    """manual のボックスに対して Track Smoother 以降の処理をやり直す."""
    boxes: list[TrackSmootherBox] = Field(min_length=1)
    # sample_token → 基準 ego_pose（timestamp を含む）
    reference_ego_poses: dict[str, dict[str, Any]]
    # run の box_fitting_params（track_smoother・size_correction を使う）
    box_fitting_params: dict[str, Any] = Field(default_factory=dict)


class TrackSmootherBoxResult(BaseModel):
    id: str
    global_track_id: str
    center_ego: list[float]
    size_wlh: list[float]
    yaw_ego: float
    position_corrected: bool = False
    yaw_corrected: bool = False
    size_corrected: bool = False
    # static / moving / short（track_smoother の判定）
    kind: str | None = None
    # 推論パイプラインの fit_metrics["motion_correction"] と同じ記録
    motion_correction: dict[str, Any] | None = None
    # 動きに応じた補正の後・寸法補正の前のボックス {center_ego, size_wlh, yaw_ego}
    motion_corrected: dict[str, Any] | None = None


class TrackSmootherResponse(BaseModel):
    boxes: list[TrackSmootherBoxResult]
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    elapsed_sec: float


class BoxFittingPartial(BaseModel):
    """ポーリングで逐次返す部分結果.

    段階ごとに形が違うので、種別を付けて中身は dict で渡す。
    UI は kind を見て振り分ける。
    """
    kind: str  # 'depth' | 'lidar' | 'box'
    data: dict[str, Any]


class BoxFittingJobResult(BaseModel):
    num_depth_frames: int
    num_lidar_frames: int
    num_box_fittings: int
    # カメラ跨ぎの結合結果
    num_merged_groups: int = 0
    num_merged_instances: int = 0
    # 凸包の IoS による結合の診断情報（グループ一覧と、却下された辺の理由）
    merge_diagnostics: dict[str, Any] | None = None
    # ボックスの規定長と向きによる結合の診断情報
    box_merge_diagnostics: dict[str, Any] | None = None
    num_box_merged_boxes: int = 0
    # 動き（静止 / カルマンスムーザー）に応じた補正の診断情報
    track_smoother_diagnostics: dict[str, Any] | None = None
    num_fitted: int
    inference_time: float
    depth_estimations: list[DepthEstimationResult]
    lidar_pointclouds: list[LidarPointcloudResult]
    box_fittings: list[BoxFittingResult]


class JobResponse(BaseModel):
    """ジョブの登録・状態取得（他ステップと同じ形に揃える）."""
    job_id: str
    kind: str
    status: str
    total: int = 0
    processed: int = 0
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    elapsed_sec: float = 0.0
    result: dict | None = None
    partial_count: int = 0
    partial: list[BoxFittingPartial] = Field(default_factory=list)
