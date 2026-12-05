"""
Reproducibility utilities for deterministic experiment execution.
"""
import random
import numpy as np
import os


def set_global_seed(seed: int = 42):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"[Reproducibility] Global random seed set to {seed}")


def get_rng(seed: int = 42) -> np.random.Generator:
    """Get a numpy random Generator with a specific seed."""
    return np.random.default_rng(seed)
