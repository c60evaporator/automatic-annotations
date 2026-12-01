"""add detection 2d manual

Revision ID: 992478d6a7a3
Revises: c4e7a9d2f863
Create Date: 2026-12-01 14:17:46.073782+00:00

"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '992478d6a7a3'
down_revision: str | None = 'c4e7a9d2f863'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('detection_2d_manual_frames',
    sa.Column('id', sa.String(), nullable=False),
    sa.Column('dataset_id', sa.String(), nullable=False),
    sa.Column('scene_token', sa.String(), nullable=False),
    sa.Column('sample_data_token', sa.String(), nullable=False),
    sa.Column('status', sa.String(), server_default=sa.text("'auto-annotated'"), nullable=False),
    sa.Column('source_params_id', sa.String(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], name=op.f('fk_detection_2d_manual_frames_dataset_id_datasets'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['sample_data_token'], ['sample_data.token'], name=op.f('fk_detection_2d_manual_frames_sample_data_token_sample_data'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['scene_token'], ['scenes.token'], name=op.f('fk_detection_2d_manual_frames_scene_token_scenes'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['source_params_id'], ['detection_2d_params.id'], name=op.f('fk_detection_2d_manual_frames_source_params_id_detection_2d_params'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_detection_2d_manual_frames')),
    sa.UniqueConstraint('sample_data_token', name=op.f('uq_detection_2d_manual_frames_sample_data_token'))
    )
    with op.batch_alter_table('detection_2d_manual_frames', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_detection_2d_manual_frames_dataset_id'), ['dataset_id'], unique=False)
        batch_op.create_index('ix_detection_2d_manual_frames_scene_status', ['scene_token', 'status'], unique=False)
        batch_op.create_index(batch_op.f('ix_detection_2d_manual_frames_scene_token'), ['scene_token'], unique=False)
        batch_op.create_index(batch_op.f('ix_detection_2d_manual_frames_source_params_id'), ['source_params_id'], unique=False)

    op.create_table('detection_2d_manual_boxes',
    sa.Column('id', sa.String(), nullable=False),
    sa.Column('dataset_id', sa.String(), nullable=False),
    sa.Column('manual_frame_id', sa.String(), nullable=False),
    sa.Column('xmin', sa.Integer(), nullable=False),
    sa.Column('ymin', sa.Integer(), nullable=False),
    sa.Column('xmax', sa.Integer(), nullable=False),
    sa.Column('ymax', sa.Integer(), nullable=False),
    sa.Column('label', sa.String(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], name=op.f('fk_detection_2d_manual_boxes_dataset_id_datasets'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['manual_frame_id'], ['detection_2d_manual_frames.id'], name=op.f('fk_detection_2d_manual_boxes_manual_frame_id_detection_2d_manual_frames'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_detection_2d_manual_boxes'))
    )
    with op.batch_alter_table('detection_2d_manual_boxes', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_detection_2d_manual_boxes_dataset_id'), ['dataset_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_detection_2d_manual_boxes_manual_frame_id'), ['manual_frame_id'], unique=False)

    # 手修正は manual テーブルへ移したため不要
    with op.batch_alter_table('detection_2ds', schema=None) as batch_op:
        batch_op.drop_column('manually_modified')

    with op.batch_alter_table('instance_tracking_2d_params', schema=None) as batch_op:
        # 既存の run はすべて run のボックスのみをプロンプトにしている
        batch_op.add_column(sa.Column('box_prompt_source', sa.String(), server_default=sa.text("'run'"), nullable=False))
        batch_op.alter_column('detection_2d_params_id',
               existing_type=sa.VARCHAR(),
               nullable=True)

    with op.batch_alter_table('instance_tracking_2ds', schema=None) as batch_op:
        batch_op.add_column(sa.Column('manual_box_id', sa.String(), nullable=True))
        batch_op.create_index(batch_op.f('ix_instance_tracking_2ds_manual_box_id'), ['manual_box_id'], unique=False)
        batch_op.create_foreign_key(batch_op.f('fk_instance_tracking_2ds_manual_box_id_detection_2d_manual_boxes'), 'detection_2d_manual_boxes', ['manual_box_id'], ['id'], ondelete='SET NULL')



def downgrade() -> None:
    with op.batch_alter_table('instance_tracking_2ds', schema=None) as batch_op:
        batch_op.drop_constraint(batch_op.f('fk_instance_tracking_2ds_manual_box_id_detection_2d_manual_boxes'), type_='foreignkey')
        batch_op.drop_index(batch_op.f('ix_instance_tracking_2ds_manual_box_id'))
        batch_op.drop_column('manual_box_id')

    with op.batch_alter_table('instance_tracking_2d_params', schema=None) as batch_op:
        batch_op.alter_column('detection_2d_params_id',
               existing_type=sa.VARCHAR(),
               nullable=False)
        batch_op.drop_column('box_prompt_source')

    with op.batch_alter_table('detection_2ds', schema=None) as batch_op:
        batch_op.add_column(sa.Column('manually_modified', sa.BOOLEAN(), server_default=sa.text('0'), nullable=False))

    with op.batch_alter_table('detection_2d_manual_boxes', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_detection_2d_manual_boxes_manual_frame_id'))
        batch_op.drop_index(batch_op.f('ix_detection_2d_manual_boxes_dataset_id'))

    op.drop_table('detection_2d_manual_boxes')
    with op.batch_alter_table('detection_2d_manual_frames', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_detection_2d_manual_frames_source_params_id'))
        batch_op.drop_index(batch_op.f('ix_detection_2d_manual_frames_scene_token'))
        batch_op.drop_index('ix_detection_2d_manual_frames_scene_status')
        batch_op.drop_index(batch_op.f('ix_detection_2d_manual_frames_dataset_id'))

    op.drop_table('detection_2d_manual_frames')
