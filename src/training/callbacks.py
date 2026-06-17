"""Callbacks de treinamento.

EarlyStopping conforme a apresentação (paciência = 5 épocas).
O ReduceLROnPlateau (paciência = 3, fator = 0.2) usa o scheduler nativo do
PyTorch, instanciado no trainer.
"""
from __future__ import annotations


class EarlyStopping:
    """Interrompe o treino quando a métrica monitorada para de melhorar."""

    def __init__(self, patience: int = 5, mode: str = "min", min_delta: float = 0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = None
        self.counter = 0
        self.should_stop = False

    def _is_better(self, current: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return current < self.best - self.min_delta
        return current > self.best + self.min_delta

    def step(self, current: float) -> bool:
        """Atualiza o estado; devolve True se for a melhor época até agora."""
        improved = self._is_better(current)
        if improved:
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved
