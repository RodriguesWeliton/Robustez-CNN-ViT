"""Construtores de oclusões (Albumentations).

Reproduz as três técnicas de oclusão da apresentação:
- CoarseDropout (Cutout): oclusão aleatória em poucas regiões grandes.
- GridDropout: oclusão estruturada em grade regular.
- Random Erasing: regiões retangulares aleatórias preenchidas.
Construídas via camada de compatibilidade (_compat), tolerante a versão.
"""
from __future__ import annotations

from typing import Dict, List

import albumentations as A

from src.perturbations import _compat
from src.perturbations.severity import SeverityConfig, scale, scale_int


def build_occlusions(params: Dict, sev: SeverityConfig, input_size: int) -> List[A.BasicTransform]:
    """Lista de transforms de oclusão escaladas pela severidade."""
    i = sev.intensity
    transforms: List[A.BasicTransform] = []

    # CoarseDropout (Cutout): poucas regiões grandes, preenchidas de preto
    cd = params["coarse_dropout"]
    n_holes = scale_int(cd["max_holes"][0], cd["max_holes"][1], i)
    size = max(1, int(scale(cd["hole_frac"][0], cd["hole_frac"][1], i) * input_size))
    transforms.append(_compat.coarse_dropout(n_holes, size, fill=0))

    # GridDropout: oclusão estruturada em grade
    gd = params["grid_dropout"]
    ratio = scale(gd["ratio"][0], gd["ratio"][1], i)
    transforms.append(_compat.grid_dropout(ratio, holes=8))

    # Random Erasing: regiões retangulares aleatórias, preenchimento aleatório
    re = params["random_erasing"]
    n_holes = scale_int(re["max_holes"][0], re["max_holes"][1], i)
    size = max(1, int(scale(re["hole_frac"][0], re["hole_frac"][1], i) * input_size))
    fill = None if re.get("filled", True) else 0   # None => preenchimento aleatório
    transforms.append(_compat.coarse_dropout(n_holes, size, fill=fill))

    return transforms
