"""add box fitting manual scene

Revision ID: 3b31cab85b02
Revises: 6ae9cf68ac81
Create Date: 2026-12-06 16:37:51.015278+00:00

"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '3b31cab85b02'
down_revision: str | None = '6ae9cf68ac81'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('box_fitting_manual_scenes',
    sa.Column('id', sa.String(), nullable=False),
    sa.Column('dataset_id', sa.String(), nullable=False),
    sa.Column('scene_token', sa.String(), nullable=False),
    sa.Column('edited_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('track_smoother_ran_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('track_smoother_diagnostics', sa.JSON(), nullable=True),
    sa.ForeignKeyConstraint(['dataset_id'], ['datasets.id'], name=op.f('fk_box_fitting_manual_scenes_dataset_id_datasets'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['scene_token'], ['scenes.token'], name=op.f('fk_box_fitting_manual_scenes_scene_token_scenes'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_box_fitting_manual_scenes')),
    sa.UniqueConstraint('scene_token', name=op.f('uq_box_fitting_manual_scenes_scene_token'))
    )
    with op.batch_alter_table('box_fitting_manual_scenes', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_box_fitting_manual_scenes_dataset_id'), ['dataset_id'], unique=False)

    with op.batch_alter_table('box_fitting_manual_boxes', schema=None) as batch_op:
        batch_op.add_column(sa.Column('source_member_keys', sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column('track_smoother_record', sa.JSON(), nullable=True))



def downgrade() -> None:
    with op.batch_alter_table('box_fitting_manual_boxes', schema=None) as batch_op:
        batch_op.drop_column('track_smoother_record')
        batch_op.drop_column('source_member_keys')

    with op.batch_alter_table('box_fitting_manual_scenes', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_box_fitting_manual_scenes_dataset_id'))

    op.drop_table('box_fitting_manual_scenes')
