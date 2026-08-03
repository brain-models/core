"""
Preparations: named, ready-to-run brains.

Borrowed from the experimental sense of the word -- the specific, concrete
setup an experiment is actually run on, as in the hippocampal slice
preparation. An architecture and a set of subsystem classes are a design;
a preparation is one of them instantiated at fixed dimensions and ready to
step. Naming this "configs" or "recipes" would describe the file format
rather than what the thing is.

Deliberately Python rather than YAML. A preparation is a function that
returns a constructed Brain; dimensions are a dataclass with defaults.
YAML would earn its place once people who did not write a preparation need
to sweep over it, or once a benchmark result has to record the exact
preparation that produced it -- neither is true yet, and a dict can be
serialized out of `Dims` when it becomes true.

They exist at all so that examples, benchmarks and ad-hoc experiments
share one construction path. Two copies of the same wiring drift, and then
a benchmark is silently measuring a different brain from the one the
example demonstrates.

`tiny_*` preparations are sized to run on CPU in seconds -- smoke tests and
wiring checks, not results.
"""
from __future__ import annotations

from dataclasses import dataclass

from brain_model.architectures.feedforward_loop import FeedforwardLoopBrain
from brain_model.architectures.workspace_centric import WorkspaceCentricBrain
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
    VGGCNNEncoder,
    SimpleViT,
)
from brain_model.subsystems.thalamus import HardRoutingThalamus, SoftGainThalamus


@dataclass
class Dims:
    """Every number a preparation needs, in two groups.

    This is the only place dimensions are chosen. Architectures never see
    it -- they are handed already-constructed subsystems -- because a
    wiring that knew about dimensions would need editing every time a
    subsystem's constructor changed, which is exactly the coupling the
    interfaces exist to prevent.

    GROUP 1, INTERFACE WIDTHS, is a coupling contract: two or more
    subsystems have to agree on each of these or the tensors do not meet.
    They are here, together, rather than scattered across per-subsystem
    config objects, precisely because the coupling is the fragile part --
    `total_gated` alone is depended on by four subsystems.

    GROUP 2, CLAIM KNOBS, are settings that encode a research position
    rather than a tuning choice, and are therefore the independent
    variables of the benchmarks in benchmarks/README.md. `num_slots` is
    Cowan's ~4-item capacity estimate; `workspace_slots` is the global
    workspace's capacity limit; `memory_capacity` and `top_k` are what a
    recall-under-interference benchmark sweeps.

    Ordinary implementation internals are deliberately NOT here -- the
    amygdala's hidden width, the cerebellum's hidden width, the prefrontal
    slot width, attention head counts. Those belong to one implementation,
    nobody else has to agree on them, and hoisting them would mean every
    contributor's private choices leaking into a shared object that
    everyone then has to edit. They live as defaults on the
    implementations, where a contributor owns them.

    A number graduating from group 2 to group 1 is a real event: it means
    two subsystems now have to agree about something they did not before.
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
    speech: int = 16
    attention_control: int = 32
    regulation: int = 16

    # --- Group 2: claim knobs (what benchmarks sweep) ---
    num_slots: int = 6  # cf. Cowan (2001), ~4-item working-memory capacity
    workspace_slots: int = 4  # the global workspace's capacity limit
    memory_capacity: int = 1000
    top_k: int = 4

    @property
    def total_gated(self) -> int:
        """Concatenated width of all gated modality embeddings.

        Depended on by the amygdala, hippocampus and posterior cortex. The
        `3` is the modality count, which is itself fixed by
        `_reference_subsystems` -- adding a fourth modality means changing
        both, and that coupling is the price of concatenating rather than
        pooling across modalities.
        """
        return self.embed * 3

    def as_dict(self) -> dict[str, int]:
        """Flat record of this configuration, for benchmark provenance.

        A result is uninterpretable without the dimensions that produced
        it: `world` alone accounts for roughly three quarters of the
        reference brain's parameters, so a parameter-efficiency number
        quoted without it says almost nothing.
        """
        from dataclasses import asdict

        return {**asdict(self), "total_gated": self.total_gated}


def _reference_subsystems(d: Dims, vision_encoder: str | type | None = None, vision_pretrained: bool = False) -> dict:
    """The default implementation of each subsystem, built at `d`.

    Callers should not normally need this -- vary `Dims`, or pass a
    keyword override to a preparation below. It is a private helper, not
    the interface.

    It has to construct instances rather than just name classes because
    `__init__` is deliberately *not* part of any subsystem interface: the
    contracts fix `forward()` and nothing else, so implementations are free
    to take whatever constructor arguments they need. That freedom is worth
    more than configurability by class name -- but it does mean somebody
    has to know each constructor's signature, and this function is where
    that knowledge is quarantined.

    Shared by every preparation below so that architectures are compared
    with identical subsystems -- otherwise a wiring comparison is
    confounded by a subsystem difference.
    """
    # Sensory encoders accept raw signals. Defaults chosen for smoke tests:
    # - vision: RGB 64x64 frames
    # - audio: ~1/30s waveform @16kHz -> 512 samples
    # - somatosensory: 6 sensors, 16-sample window
    VISION_ENCODERS = {
        "mlp": MLPVisionEncoder,
        "cnn": VGGCNNEncoder,
        "vit": SimpleViT,
    }

    if vision_encoder is None:
        VisCls = MLPVisionEncoder
    elif isinstance(vision_encoder, str):
        VisCls = VISION_ENCODERS.get(vision_encoder, MLPVisionEncoder)
    else:
        VisCls = vision_encoder

    # instantiate visual encoder with a consistent contract: accept (3,64,64)
    if VisCls is SimpleViT:
        visual = VisCls(img_size=(3, 64, 64), patch_size=16, embed_dim=d.embed * 2, out_dim=d.embed)
    else:
        # VGGCNNEncoder and MLPVisionEncoder accept (C,H,W) + out_dim
        visual = VisCls((3, 64, 64), d.embed)

    sensory_systems = {
        "visual": visual,
        "auditory": MLPAudioEncoder(512, d.embed),
        "somatosensory": MLPSomatosensoryEncoder((6, 16), d.embed),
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
        motor=LinearMotorSystem(
            action_dim=d.action, actuator_dim=d.actuator, speech_dim=d.speech
        ),
    )


def tiny_reference_brain(
    dims: Dims | None = None, vision_encoder: str | type | None = None, vision_pretrained: bool = False, **overrides
) -> FeedforwardLoopBrain:
    """The reference wiring with default subsystems -- the baseline brain.

    Vary dimensions with `dims`; swap a single subsystem with a keyword
    override:

        tiny_reference_brain(Dims(world=512))
        tiny_reference_brain(dims, thalamus=HardRoutingThalamus(...))

    Overrides are how an experiment substitutes one implementation without
    copying the whole builder -- which is the layer that choice belongs to.
    The architecture is typed against the interfaces and never names a
    concrete class, so it is unaffected either way.
    """
    d = dims or Dims()
    return FeedforwardLoopBrain(
        **{**_reference_subsystems(d, vision_encoder=vision_encoder, vision_pretrained=vision_pretrained), **overrides},
        global_workspace=None,
    )


def tiny_workspace_brain(
    dims: Dims | None = None,
    bottleneck: bool = True,
    vision_encoder: str | type | None = None,
    vision_pretrained: bool = False,
    **overrides,
) -> WorkspaceCentricBrain:
    """The workspace wiring, with or without the capacity bottleneck.

    `bottleneck=False` swaps in the parameter-free BypassWorkspace, giving
    the control condition for the is-the-bottleneck-necessary question. The
    two differ in exactly one component, so a measured difference is
    attributable to the bottleneck itself.

    `common_dim` is pinned to the world dimension because the broadcast is
    what prefrontal cortex now reads in place of the posterior-cortex
    latent -- see the dimension contract in workspace_centric.py.
    """
    d = dims or Dims()
    workspace = overrides.pop("global_workspace", None) or (
        AttentionBottleneckWorkspace(common_dim=d.world, num_slots=d.workspace_slots)
        if bottleneck
        else BypassWorkspace(common_dim=d.world)
    )
    return WorkspaceCentricBrain(
        **{**_reference_subsystems(d, vision_encoder=vision_encoder, vision_pretrained=vision_pretrained), **overrides},
        global_workspace=workspace,
    )


def tiny_reference_hard_routing_brain(
    dims: Dims | None = None,
    vision_encoder: str | type | None = None,
    vision_pretrained: bool = False,
    top_k: int = 1,
    **overrides,
) -> FeedforwardLoopBrain:
    d = dims or Dims()
    thalamus = HardRoutingThalamus(
        d.attention_control,
        {name: d.embed for name in _reference_subsystems(d, vision_encoder=vision_encoder, vision_pretrained=vision_pretrained)["sensory_systems"]},
        top_k=top_k,
    )
    return tiny_reference_brain(
        d,
        vision_encoder=vision_encoder,
        vision_pretrained=vision_pretrained,
        thalamus=thalamus,
        **overrides,
    )


def tiny_workspace_hard_routing_brain(
    dims: Dims | None = None,
    bottleneck: bool = True,
    vision_encoder: str | type | None = None,
    vision_pretrained: bool = False,
    top_k: int = 1,
    **overrides,
) -> WorkspaceCentricBrain:
    d = dims or Dims()
    thalamus = HardRoutingThalamus(
        d.attention_control,
        {name: d.embed for name in _reference_subsystems(d, vision_encoder=vision_encoder, vision_pretrained=vision_pretrained)["sensory_systems"]},
        top_k=top_k,
    )
    return tiny_workspace_brain(
        d,
        bottleneck=bottleneck,
        vision_encoder=vision_encoder,
        vision_pretrained=vision_pretrained,
        thalamus=thalamus,
        **overrides,
    )


PREPARATIONS = {
    "tiny_reference": tiny_reference_brain,
    "tiny_workspace": tiny_workspace_brain,
    "tiny_workspace_bypass": lambda dims=None: tiny_workspace_brain(
        dims, bottleneck=False
    ),
    "tiny_reference_hard_routing": tiny_reference_hard_routing_brain,
    "tiny_workspace_hard_routing": tiny_workspace_hard_routing_brain,
}
