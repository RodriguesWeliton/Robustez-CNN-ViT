"""Gerência dos níveis de severidade.

Cada nível define quantas perturbações são aplicadas (n_corruptions, usado pelo
A.SomeOf) e uma "intensity" em [0,1] que escala os parâmetros de cada
perturbação entre seu mínimo e máximo.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class SeverityConfig:
    level: int
    n_corruptions: int
    intensity: float

    @classmethod
    def from_dict(cls, level: int, d: Dict) -> "SeverityConfig":
        return cls(level=level, n_corruptions=d["n_corruptions"], intensity=d["intensity"])


def scale(low: float, high: float, intensity: float) -> float:
    """Interpola linearmente entre low e high segundo a intensidade [0,1]."""
    return low + (high - low) * intensity


def scale_int(low: int, high: int, intensity: float) -> int:
    return int(round(scale(low, high, intensity)))
