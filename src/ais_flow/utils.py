from __future__ import annotations

import gc
import random

import numpy as np
import torch

from .config import USE_CPU_ONLY


def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_device():
    if USE_CPU_ONLY:
        return torch.device('cpu')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
