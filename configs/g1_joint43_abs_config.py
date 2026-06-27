from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

G1_KEYS = [
    "left_leg",
    "right_leg",
    "waist",
    "left_arm",
    "left_hand",
    "right_arm",
    "right_hand",
]

def abs_joint_action():
    return ActionConfig(
        rep=ActionRepresentation.ABSOLUTE,
        type=ActionType.NON_EEF,
        format=ActionFormat.DEFAULT,
    )

g1_joint43_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["rs_view"],
    ),

    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=G1_KEYS,
    ),

    "action": ModalityConfig(
        # GR00T 默认常用 16-step action chunk
        delta_indices=list(range(0, 16)),
        modality_keys=G1_KEYS,
        action_configs=[abs_joint_action() for _ in G1_KEYS],
    ),

    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(
    g1_joint43_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
