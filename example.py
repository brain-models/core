"""
Minimal end-to-end example: wires up one reference implementation per
subsystem and runs a few steps of the control loop on random dummy input.

This is a smoke test / usage example, not a training script. See
benchmarks/README.md for how to evaluate individual subsystems, and
docs/ARCHITECTURE.md for how these pieces map onto the block diagram.
"""
from __future__ import annotations

import torch

from mind_model.subsystems.amygdala import FastPathAmygdala
from mind_model.subsystems.basal_ganglia import SoftmaxCompetitionBasalGanglia
from mind_model.subsystems.cerebellum import ForwardModelCerebellum
from mind_model.subsystems.global_workspace import AttentionBottleneckWorkspace
from mind_model.subsystems.hippocampus import RingBufferHippocampus
from mind_model.subsystems.motor import LinearMotorSystem
from mind_model.subsystems.neocortex import GRUWorldModel
from mind_model.subsystems.neuromodulation import NamedScalarNeuromodulation
from mind_model.subsystems.prefrontal import SlotBasedPrefrontal
from mind_model.subsystems.sensory import (
    MLPAudioEncoder,
    MLPSomatosensoryEncoder,
    MLPVisionEncoder,
)
from mind_model.subsystems.thalamus import SoftGainThalamus
from mind_model.system import MindModel


def build_example_model() -> MindModel:
    visual_dim, audio_dim, touch_dim = 64, 32, 16
    embed_dim = 128
    world_dim = 256
    goal_dim = 32
    action_dim = 32
    actuator_dim = 32
    attention_control_dim = 32

    sensory_systems = {
        "visual": MLPVisionEncoder(visual_dim, embed_dim),
        "auditory": MLPAudioEncoder(audio_dim, embed_dim),
        "somatosensory": MLPSomatosensoryEncoder(touch_dim, embed_dim),
    }
    modality_dims = {name: embed_dim for name in sensory_systems}

    thalamus = SoftGainThalamus(attention_control_dim, modality_dims)
    total_gated_dim = embed_dim * len(sensory_systems)
    amygdala = FastPathAmygdala(total_gated_dim)
    neuromodulation = NamedScalarNeuromodulation(world_dim)
    hippocampus = RingBufferHippocampus(episode_dim=total_gated_dim, capacity=1000, top_k=4)
    neocortex = GRUWorldModel(sensory_dim=total_gated_dim, episode_dim=total_gated_dim, world_dim=world_dim)
    prefrontal = SlotBasedPrefrontal(
        world_dim=world_dim,
        goal_dim=goal_dim,
        num_slots=6,
        action_dim=action_dim,
        attention_control_dim=attention_control_dim,
    )
    basal_ganglia = SoftmaxCompetitionBasalGanglia()
    cerebellum = ForwardModelCerebellum(dim=actuator_dim)
    motor = LinearMotorSystem(action_dim=action_dim, actuator_dim=actuator_dim)
    global_workspace = AttentionBottleneckWorkspace(common_dim=world_dim, workspace_dim=128)

    return MindModel(
        sensory_systems=sensory_systems,
        thalamus=thalamus,
        amygdala=amygdala,
        neuromodulation=neuromodulation,
        hippocampus=hippocampus,
        neocortex=neocortex,
        prefrontal=prefrontal,
        basal_ganglia=basal_ganglia,
        cerebellum=cerebellum,
        motor=motor,
        global_workspace=global_workspace,
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    model = build_example_model()
    model.reset()

    batch_size = 4
    for t in range(5):
        raw_inputs = {
            "visual": torch.randn(batch_size, 64),
            "auditory": torch.randn(batch_size, 32),
            "somatosensory": torch.randn(batch_size, 16),
        }
        reward = torch.randn(batch_size, 1)
        command = model.step(raw_inputs, reward=reward)
        print(f"step {t}: motor command shape = {tuple(command.command.shape)}, "
              f"mean = {command.command.mean().item():.4f}")
