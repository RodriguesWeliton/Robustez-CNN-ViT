#!/usr/bin/env python
"""03 - Avalia um modelo treinado nos cenários da apresentação.

Cenários: conjunto de teste sem alterações (fração 0.0) e com 50% degradadas
(fração 0.5). Gera matriz de confusão, métricas por classe e queda absoluta.

Uso:
    python scripts/03_evaluate.py --model vit --severity 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import build_dataloaders
from src.evaluation.metrics import (collect_predictions, confusion, full_report,
                                     per_class_prf, top1_accuracy)
from src.evaluation.robustness import absolute_accuracy_drop
from src.models.factory import build_model
from src.perturbations.pipeline import build_base_transform, build_corrupt_transform
from src.utils.io import get_logger, load_config
from src.utils.seed import set_seed
from src.utils.visualization import plot_confusion_matrix, plot_metric_heatmap

logger = get_logger("03_evaluate")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model", required=True, choices=["resnet50", "convnext", "vit"])
    parser.add_argument("--severity", type=int, default=5, choices=[1, 3, 5])
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    classes = cfg["dataset"]["classes"]
    class_order = [c["wnid"] for c in classes]
    class_names = [c["name"] for c in classes]
    num_classes = cfg["dataset"]["num_classes"]

    base_t = build_base_transform(cfg)
    corrupt_t = build_corrupt_transform(cfg, args.severity)

    out = Path(cfg["paths"]["outputs"]) / args.model / f"sev{args.severity}"
    model = build_model(args.model, cfg)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))

    results = {}
    for frac in cfg["evaluation"]["corruption_fractions"]:
        _, _, test_loader = build_dataloaders(
            cfg["paths"]["splits_root"], class_order, base_t, corrupt_t,
            batch_size=cfg["training"]["batch_size"],
            train_fraction=0.0, test_fraction=frac)

        y_true, y_pred = collect_predictions(model, test_loader, device)
        acc = top1_accuracy(y_true, y_pred)
        results[f"frac_{frac}"] = acc
        logger.info("Fração degradada %.2f -> acurácia %.4f", frac, acc)

        tag = "clean" if frac == 0.0 else f"deg{int(frac*100)}"
        cm = confusion(y_true, y_pred, num_classes)
        plot_confusion_matrix(cm, class_names, out / f"cm_{tag}.png",
                              title=f"Matriz de Confusão {args.model} - {tag}")

        prf = per_class_prf(y_true, y_pred, num_classes)
        plot_metric_heatmap(prf, class_names, ["precision", "recall", "f1"],
                            out / f"prf_{tag}.png",
                            title=f"{args.model} - Precision/Recall/F1 ({tag})")
        (out / f"report_{tag}.json").write_text(
            json.dumps(full_report(y_true, y_pred, class_names), indent=2))

    drop = absolute_accuracy_drop(results["frac_0.0"], results["frac_0.5"])
    results["abs_drop_pp"] = drop
    logger.info("Queda absoluta (limpo -> 50%% degradado): %.1f p.p.", drop)
    (out / "eval_summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
