"""Controle de reprodutibilidade: fixa sementes em random, numpy e torch."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fixa a semente global de todos os geradores de números aleatórios.

    Observação: mesmo com semente fixa, resultados podem variar entre GPUs
    diferentes e versões de bibliotecas. Por isso os números do estudo
    original não são bit-a-bit reprodutíveis aqui.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
