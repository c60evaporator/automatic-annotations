"""add box fitting manual

Revision ID: 6ae9cf68ac81
Revises: 992478d6a7a3
Create Date: 2026-12-05 11:47:52.971859+00:00

"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '6ae9cf68ac81'
down_revision: str | None = '992478d6a7a3'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('box_fitting_manual_samples',
    sa.Column('id', sa.String(), nullable=False),
    sa.Column('dataset_id', sa.String(), nullable=False),
    sa.Column('scene_token', sa.String(), nullable=False),
    sa.Column('sample_token', sa.String(), nullable=False),
    sa.Column('status', sa.String(), server_default=sa.text("'auto-annotated'"), nullable=False),
    sa.Column('source_params_id', sa.String(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], name=op.f('fk_box_fitting_manual_samples_dataset_id_datasets'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['sample_token'], ['samples.token'], name=op.f('fk_box_fitting_manual_samples_sample_token_samples'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['scene_token'], ['scenes.token'], name=op.f('fk_box_fitting_manual_samples_scene_token_scenes'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['source_params_id'], ['depth_estimation_params.id'], name=op.f('fk_box_fitting_manual_samples_source_params_id_depth_estimation_params'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_box_fitting_manual_samples')),
    sa.UniqueConstraint('sample_token', name=op.f('uq_box_fitting_manual_samples_sample_token'))
    )
    with op.batch_alter_table('box_fitting_manual_samples', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_samples_dataset_id'), ['dataset_id'], unique=False)
        batch_op.create_index('ix_box_fitting_manual_samples_scene_status', ['scene_token', 'status'], unique=False)
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_samples_scene_token'), ['scene_token'], unique=False)
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_samples_source_params_id'), ['source_params_id'], unique=False)

    op.create_table('box_fitting_manual_boxes',
    sa.Column('id', sa.String(), nullable=False),
    sa.Column('dataset_id', sa.String(), nullable=False),
    sa.Column('manual_sample_id', sa.String(), nullable=False),
    sa.Column('manual_track_id', sa.String(), nullable=False),
    sa.Column('label', sa.String(), nullable=False),
    sa.Column('center_ego', sa.JSON(), nullable=False),
    sa.Column('size_wlh', sa.JSON(), nullable=False),
    sa.Column('yaw_ego', sa.Float(), nullable=False),
    sa.Column('manually_modified', sa.Boolean(), server_default=sa.text('0'), nullable=False),
    sa.Column('source_box_fitting_id', sa.String(), nullable=True),
    sa.Column('sensor_origin_xy', sa.JSON(), nullable=True),
    sa.Column('hull_xy', sa.JSON(), nullable=True),
    sa.Column('num_points', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('num_points_lidar', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('has_lidar', sa.Boolean(), server_default=sa.text('0'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], name=op.f('fk_box_fitting_manual_boxes_dataset_id_datasets'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['manual_sample_id'], ['box_fitting_manual_samples.id'], name=op.f('fk_box_fitting_manual_boxes_manual_sample_id_box_fitting_manual_samples'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['source_box_fitting_id'], ['box_fittings.id'], name=op.f('fk_box_fitting_manual_boxes_source_box_fitting_id_box_fittings'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_box_fitting_manual_boxes'))
    )
    with op.batch_alter_table('box_fitting_manual_boxes', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_boxes_dataset_id'), ['dataset_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_boxes_manual_sample_id'), ['manual_sample_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_boxes_manual_track_id'), ['manual_track_id'], unique=False)
        batch_op.create_index('ix_box_fitting_manual_boxes_sample_track', ['manual_sample_id', 'manual_track_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_boxes_source_box_fitting_id'), ['source_box_fitting_id'], unique=False)



def downgrade() -> None:
    with op.batch_alter_table('box_fitting_manual_boxes', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_boxes_source_box_fitting_id'))
        batch_op.drop_index('ix_box_fitting_manual_boxes_sample_track')
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_boxes_manual_track_id'))
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_boxes_manual_sample_id'))
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_boxes_dataset_id'))

    op.drop_table('box_fitting_manual_boxes')
    with op.batch_alter_table('box_fitting_manual_samples', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_samples_source_params_id'))
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_samples_scene_token'))
        batch_op.drop_index('ix_box_fitting_manual_samples_scene_status')
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_samples_dataset_id'))

    op.drop_table('box_fitting_manual_samples')
