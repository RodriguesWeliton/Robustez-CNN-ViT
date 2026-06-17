"""Fábrica de modelos e estratégias de transfer learning.

Reproduz a estratégia da apresentação:
- ResNet-50: backbone congelado, apenas head treinável.
- ConvNeXt:  backbone congelado, apenas head treinável.
- ViT-B/16:  fine-tuning parcial (head + N blocos finais do encoder).

Todos pré-treinados em ImageNet, com head adaptada para 10 classes.
"""
from __future__ import annotations

from typing import Dict

import timm
import torch.nn as nn


def _freeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def _unfreeze_classifier(model: nn.Module) -> None:
    """Garante que a cabeça de classificação seja treinável."""
    classifier = model.get_classifier()
    for param in classifier.parameters():
        param.requires_grad = True


def _unfreeze_last_vit_blocks(model: nn.Module, n_blocks: int) -> None:
    """Descongela os últimos n blocos do encoder do ViT + norm final."""
    if hasattr(model, "blocks"):
        for blk in list(model.blocks)[-n_blocks:]:
            for param in blk.parameters():
                param.requires_grad = True
    if hasattr(model, "norm"):
        for param in model.norm.parameters():
            param.requires_grad = True


def build_model(model_key: str, cfg: Dict) -> nn.Module:
    """Cria o modelo segundo a chave ('resnet50' | 'convnext' | 'vit')."""
    mcfg = cfg["models"][model_key]
    num_classes = cfg["dataset"]["num_classes"]

    model = timm.create_model(mcfg["timm_name"], pretrained=True, num_classes=num_classes)

    strategy = mcfg["strategy"]
    if strategy == "frozen_backbone":
        _freeze_all(model)
        _unfreeze_classifier(model)
    elif strategy == "partial_finetune":
        _freeze_all(model)
        _unfreeze_classifier(model)
        _unfreeze_last_vit_blocks(model, mcfg.get("unfreeze_last_n_blocks", 2))
    else:
        raise ValueError(f"Estratégia desconhecida: {strategy}")

    return model


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
