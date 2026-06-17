"""Métricas de robustez derivadas.

Reproduz:
- Queda Absoluta de Acurácia (p.p.): acc(limpo) - acc(severidade 5).
- Gap de Generalização: train_acc - val_acc por época.
Quanto menor a queda e quanto mais próximo de zero o gap, maior a robustez.
"""
from __future__ import annotations

from typing import Dict, List


def absolute_accuracy_drop(acc_clean: float, acc_corrupted: float) -> float:
    """Diferença em pontos percentuais (positivo = perdeu desempenho)."""
    return (acc_clean - acc_corrupted) * 100.0


def generalization_gap(history: Dict[str, List[float]]) -> List[float]:
    """Gap por época = train_acc - val_acc."""
    return [ta - va for ta, va in zip(history["train_acc"], history["val_acc"])]


def robustness_summary(results: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Monta a tabela de robustez por modelo.

    `results` espera, por modelo:
        {"acc_clean": float, "acc_sev5": float, "final_gap": float}
    Devolve, por modelo, os mesmos campos + "abs_drop_pp".
    """
    summary = {}
    for model_name, r in results.items():
        summary[model_name] = {
            "acc_clean": r["acc_clean"],
            "acc_sev5": r["acc_sev5"],
            "abs_drop_pp": absolute_accuracy_drop(r["acc_clean"], r["acc_sev5"]),
            "final_gap": r.get("final_gap", float("nan")),
        }
    return summary
