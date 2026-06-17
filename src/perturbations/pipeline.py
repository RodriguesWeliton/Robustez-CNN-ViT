"""Montagem dos pipelines de transformação.

Espelha o "Pipeline de Processamento" e a "Estratégia de Treinamento" da
apresentação:
  Imagem -> Resize(224) -> Data Augmentation (flip) -> A.SomeOf(corrupções/
  oclusões) -> Normalização (ImageNet) -> Tensor (CHW).

A seleção de quantas perturbações aplicar é feita por A.SomeOf(n_corruptions),
exatamente como indicado nos slides.
"""
from __future__ import annotations

from typing import Dict

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.perturbations import _compat
from src.perturbations.corruptions import build_corruptions
from src.perturbations.occlusions import build_occlusions
from src.perturbations.severity import SeverityConfig


def _normalize_to_tensor(cfg: Dict):
    mean = cfg["augmentation"]["normalize"]["mean"]
    std = cfg["augmentation"]["normalize"]["std"]
    return [A.Normalize(mean=mean, std=std), ToTensorV2()]


def build_base_transform(cfg: Dict) -> A.Compose:
    """Pipeline sem degradação: resize + flip + normalização."""
    size = cfg["dataset"]["input_size"]
    flip_p = cfg["augmentation"]["horizontal_flip_p"]
    return A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=flip_p),
        *_normalize_to_tensor(cfg),
    ])


def build_corrupt_transform(cfg: Dict, severity_level: int) -> A.Compose:
    """Pipeline com degradação: resize + flip + A.SomeOf(corrupções+oclusões)."""
    size = cfg["dataset"]["input_size"]
    flip_p = cfg["augmentation"]["horizontal_flip_p"]

    sev = SeverityConfig.from_dict(severity_level,
                                   cfg["severity"]["levels"][severity_level])

    pool = build_corruptions(cfg["perturbations"]["corruptions"], sev) + \
        build_occlusions(cfg["perturbations"]["occlusions"], sev, size)

    return A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=flip_p),
        _compat.some_of(pool, n=sev.n_corruptions, p=1.0),
        *_normalize_to_tensor(cfg),
    ])
