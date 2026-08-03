"""Helpers for preparing ready-to-run brains.

Contains `Dims` and `_reference_subsystems`, which are shared by
individual preparation builders.
"""
from __future__ import annotations

from dataclasses import dataclass

from brain_model.subsystems.amygdala import FastPathAmygdala
from brain_model.subsystems.basal_ganglia import SoftmaxCompetitionBasalGanglia
from brain_model.subsystems.cerebellum import ForwardModelCerebellum
from brain_model.subsystems.global_workspace import (
    AttentionBottleneckWorkspace,
    BypassWorkspace,
)
from brain_model.subsystems.hippocampus import RingBufferHippocampus
from brain_model.subsystems.motor import LinearMotorSystem
from brain_model.subsystems.neuromodulation import NamedScalarNeuromodulation
from brain_model.subsystems.posterior_cortex import GRUWorldModel
from brain_model.subsystems.prefrontal import SlotBasedPrefrontal
from brain_model.subsystems.sensory import (
    MLPAudioEncoder,
    MLPSomatosensoryEncoder,
    MLPVisionEncoder,
)
from brain_model.subsystems.thalamus import SoftGainThalamus


@dataclass
class Dims:
    """Every number a preparation needs, in two groups.

    See module docs in `preparations` for rationale.
    """

    # --- Group 1: interface widths (subsystems must agree) ---
    visual: int = 64
    audio: int = 32
    touch: int = 16
    embed: int = 128
    world: int = 256
    goal: int = 32
    action: int = 32
    actuator: int = 32
    attention_control: int = 32
    regulation: int = 16

    # --- Group 2: claim knobs (what benchmarks sweep) ---
    num_slots: int = 6
    workspace_slots: int = 4
    memory_capacity: int = 1000
    top_k: int = 4

    @property
    def total_gated(self) -> int:
        return self.embed * 3

    def as_dict(self) -> dict[str, int]:
        from dataclasses import asdict

        return {**asdict(self), "total_gated": self.total_gated}


def _reference_subsystems(d: Dims) -> dict:
    """Construct default subsystem instances at dimensions `d`.

    This quarantines constructor signatures so individual preparations
    need not know them.
    """
    sensory_systems = {
        "visual": MLPVisionEncoder(d.visual, d.embed),
        "auditory": MLPAudioEncoder(d.audio, d.embed),
        "somatosensory": MLPSomatosensoryEncoder(d.touch, d.embed),
    }
    return dict(
        sensory_systems=sensory_systems,
        thalamus=SoftGainThalamus(
            d.attention_control, {name: d.embed for name in sensory_systems}
        ),
        amygdala=FastPathAmygdala(d.total_gated, regulation_dim=d.regulation),
        neuromodulation=NamedScalarNeuromodulation(d.world),
        hippocampus=RingBufferHippocampus(
            episode_dim=d.total_gated, capacity=d.memory_capacity, top_k=d.top_k
        ),
        posterior_cortex=GRUWorldModel(
            sensory_dim=d.total_gated, episode_dim=d.total_gated, world_dim=d.world
        ),
        prefrontal=SlotBasedPrefrontal(
            world_dim=d.world,
            goal_dim=d.goal,
            num_slots=d.num_slots,
            action_dim=d.action,
            attention_control_dim=d.attention_control,
            regulation_dim=d.regulation,
        ),
        basal_ganglia=SoftmaxCompetitionBasalGanglia(),
        cerebellum=ForwardModelCerebellum(dim=d.actuator),
        motor=LinearMotorSystem(action_dim=d.action, actuator_dim=d.actuator),
    )
