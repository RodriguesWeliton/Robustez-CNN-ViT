#!/usr/bin/env python
"""05 - Inferência em novas imagens (fora do dataset).

Reproduz o slide "Inferência em Novas Imagens": para cada imagem e cada
modelo, imprime a classe predita e a probabilidade.

Uso:
    python scripts/05_inference.py --images img1.jpg img2.jpg --severity 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.evaluation.inference import predict_batch
from src.models.factory import build_model
from src.perturbations.pipeline import build_base_transform
from src.utils.io import get_logger, load_config

logger = get_logger("05_inference")
MODELS = ["resnet50", "convnext", "vit"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--severity", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    class_names = [c["name"] for c in cfg["dataset"]["classes"]]
    transform = build_base_transform(cfg)
    outputs = Path(cfg["paths"]["outputs"])

    for m in MODELS:
        model = build_model(m, cfg)
        ckpt = outputs / m / f"sev{args.severity}" / "best.pt"
        model.load_state_dict(torch.load(ckpt, map_location=device))
        preds = predict_batch(model, args.images, transform, class_names, device)
        logger.info("=== %s ===", m)
        for path, (cls, prob) in preds.items():
            logger.info("  %-40s -> %-30s %.2f%%", Path(path).name, cls, prob * 100)


if __name__ == "__main__":
    main()
