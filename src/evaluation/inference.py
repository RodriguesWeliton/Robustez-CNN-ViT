"""Inferência em novas imagens (fora do dataset).

Reproduz o slide "Inferência em Novas Imagens": prediz a classe e a
probabilidade (softmax) para cada imagem fornecida.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@torch.no_grad()
def predict_image(model: nn.Module, image_path: str | Path, transform,
                  class_names: List[str], device: str) -> Tuple[str, float]:
    """Devolve (classe_predita, probabilidade) para uma imagem."""
    model.eval().to(device)
    image = np.array(Image.open(image_path).convert("RGB"))
    tensor = transform(image=image)["image"].unsqueeze(0).to(device)
    probs = F.softmax(model(tensor), dim=1)[0]
    idx = int(probs.argmax())
    return class_names[idx], float(probs[idx])


def predict_batch(model: nn.Module, image_paths: List[str | Path], transform,
                  class_names: List[str], device: str) -> Dict[str, Tuple[str, float]]:
    """Inferência em lote; devolve {caminho: (classe, prob)}."""
    return {
        str(p): predict_image(model, p, transform, class_names, device)
        for p in image_paths
    }
