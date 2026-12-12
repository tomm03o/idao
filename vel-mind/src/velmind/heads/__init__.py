"""Teste di parola/ascolto nello spazio delle attivazioni, canale differenziabile,
giochi referenziali, addestramento di avvio e sonde (vedi i singoli moduli)."""
from .channel_torch import (  # noqa: F401
    ChannelParams,
    ChannelSampler,
    DifferentiableChannel,
    attenuation,
    delay_ticks,
    directivity,
    energy,
    propagate,
)
from .listen import ListenHead  # noqa: F401
from .referential import GameBatch, ReferentialGame, ToyLanguage  # noqa: F401
from .speech import SpeechHead, effective_length, frame_power  # noqa: F401
from . import hooks, probes  # noqa: F401

try:  # train/numpy richiedono torch (già importato sopra) e, per LoRA, peft
    from .numpy_heads import NumpyHeads, to_numpy  # noqa: F401
    from .train import (  # noqa: F401
        ActivationCorpus,
        ChannelTrainer,
        Heads,
        HeadsConfig,
        TrainConfig,
        lambda_schedule,
        load_heads,
        save_heads,
    )
except ImportError:  # pragma: no cover
    pass
