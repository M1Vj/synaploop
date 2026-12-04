"""SYNAPLOOP: Synaptic-Plasticity Looped Transformers."""

from synaploop.baselines import (
    InfiLoopDepthAttention,
    IsoMemRegisters,
    LoopFiLMModulator,
    OperLoopStep,
    OuroLoopFiLMAdapter,
    RLDModulator,
)
from synaploop.model import (
    TRACK1_ARMS,
    Track1Config,
    Track1LoopedTransformer,
    make_iso_param_config,
)
from synaploop.ouro_adapter import (
    OuroAdapterConfig,
    OuroSynapLoopWrapper,
    ToyOuroConfig,
    ToyOuroModel,
)
from synaploop.plasticity import (
    SynapLoopCacheState,
    UnifiedSynapLoopPlasticity,
    quartic_smooth_clamp,
    radial_ball_squash,
)

__all__ = [
    "radial_ball_squash",
    "quartic_smooth_clamp",
    "SynapLoopCacheState",
    "UnifiedSynapLoopPlasticity",
    "OperLoopStep",
    "IsoMemRegisters",
    "LoopFiLMModulator",
    "InfiLoopDepthAttention",
    "RLDModulator",
    "OuroLoopFiLMAdapter",
    "TRACK1_ARMS",
    "Track1Config",
    "Track1LoopedTransformer",
    "make_iso_param_config",
    "OuroAdapterConfig",
    "OuroSynapLoopWrapper",
    "ToyOuroConfig",
    "ToyOuroModel",
]
