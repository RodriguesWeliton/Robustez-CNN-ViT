#!/usr/bin/env python
"""04 - Consolida os resultados dos três modelos.

Gera a tabela comparativa de robustez (acurácia limpa, severa e queda absoluta)
e o gráfico de gap de generalização, espelhando os slides de Resultados.

Uso (após treinar e avaliar os três modelos):
    python scripts/04_plot_results.py --severity 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.robustness import generalization_gap, robustness_summary
from src.utils.io import get_logger, load_config
from src.utils.visualization import plot_generalization_gap

logger = get_logger("04_plot_results")
MODELS = ["resnet50", "convnext", "vit"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--severity", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    outputs = Path(cfg["paths"]["outputs"])

    raw, gaps = {}, {}
    for m in MODELS:
        base = outputs / m / f"sev{args.severity}"
        history = json.loads((base / "history.json").read_text())
        eval_sum = json.loads((base / "eval_summary.json").read_text())
        gap = generalization_gap(history)
        gaps[m] = gap
        raw[m] = {
            "acc_clean": eval_sum["frac_0.0"],
            "acc_sev5": eval_sum["frac_0.5"],
            "final_gap": gap[-1],
        }

    summary = robustness_summary(raw)

    logger.info("=== Tabela de Robustez (Severidade %d) ===", args.severity)
    logger.info("%-10s %10s %10s %12s %10s", "Modelo", "Limpo", "Severo", "Queda(p.p.)", "Gap")
    for m, r in summary.items():
        logger.info("%-10s %9.1f%% %9.1f%% %11.1f %10.2f",
                    m, r["acc_clean"] * 100, r["acc_sev5"] * 100,
                    r["abs_drop_pp"], r["final_gap"])

    (outputs / "robustness_table.json").write_text(json.dumps(summary, indent=2))
    plot_generalization_gap(gaps, outputs / "generalization_gap.png")
    logger.info("Consolidação salva em %s", outputs)


if __name__ == "__main__":
    main()
