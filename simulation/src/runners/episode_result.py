from dataclasses import dataclass

import torch


@dataclass
class EpisodeResult:
    """Batched rollout output. Shared by the producer (EpisodeRunner) and the
    recorder (SimulationHistory); lives in its own module so neither has to
    import the other for it.
    """

    states: torch.Tensor    # (T, B, S.DIM)
    commands: torch.Tensor   # (T, B, U.DIM)
    done: torch.Tensor       # (T, B) bool
    
