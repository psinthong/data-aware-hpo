"""Seed random/numpy/torch so that two separate process runs of the same
trial config (e.g. baseline vs SHM) become comparable instead of diverging
on unrelated random weight init / dropout / batch-shuffle draws.

For GluonTS's PyTorch-Lightning-based models, prefer `pl.seed_everything`
instead (Lightning's own documented mechanism -- also configures DataLoader
worker seeding via PL_GLOBAL_SEED). This helper is for models that don't go
through Lightning, e.g. TimesFM's hand-rolled training loop.

Does NOT guarantee bit-exact GPU reproducibility on its own -- some CUDA
kernels have a non-deterministic reduction order regardless of RNG seed,
which would additionally need torch.use_deterministic_algorithms(True) (real
perf cost) to close. Not needed for "does the same config still pick the
same best trial" -- only for literal bit-for-bit reproduction.
"""
from __future__ import annotations


def seed_everything(seed) -> None:
    if seed is None:
        return
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
