"""Testes das métricas de robustez."""
import numpy as np

from src.evaluation.metrics import top1_accuracy
from src.evaluation.robustness import absolute_accuracy_drop, generalization_gap


def test_top1_accuracy():
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 0])
    assert abs(top1_accuracy(y_true, y_pred) - 0.75) < 1e-9


def test_absolute_drop_positive_when_degraded():
    assert absolute_accuracy_drop(0.98, 0.93) > 0


def test_generalization_gap_length():
    history = {"train_acc": [0.8, 0.9], "val_acc": [0.7, 0.85]}
    gap = generalization_gap(history)
    assert len(gap) == 2
    assert abs(gap[0] - 0.1) < 1e-9
