"""Métricas de avaliação.

Reproduz as métricas da apresentação: Acurácia Top-1, Precision, Recall,
F1-score (por classe e agregados) e matriz de confusão.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader,
                        device: str) -> Tuple[np.ndarray, np.ndarray]:
    """Roda o modelo no loader e devolve (y_true, y_pred)."""
    model.eval().to(device)
    y_true, y_pred = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        y_pred.extend(logits.argmax(1).cpu().numpy())
        y_true.extend(labels.numpy())
    return np.array(y_true), np.array(y_pred)


def top1_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def per_class_prf(y_true: np.ndarray, y_pred: np.ndarray,
                  num_classes: int) -> np.ndarray:
    """Matriz [num_classes x 3] com precision, recall, f1 por classe."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(num_classes), zero_division=0)
    return np.stack([p, r, f], axis=1)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=range(num_classes))


def full_report(y_true: np.ndarray, y_pred: np.ndarray,
                class_names: List[str]) -> Dict:
    return classification_report(y_true, y_pred, target_names=class_names,
                                 output_dict=True, zero_division=0)
