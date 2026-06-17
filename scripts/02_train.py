#!/usr/bin/env python
"""02 - Treina um modelo sob a severidade alvo.

Uso:
    python scripts/02_train.py --model vit --severity 5
    python scripts/02_train.py --model resnet50 --severity 5
    python scripts/02_train.py --model convnext --severity 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.dataset import build_dataloaders
from src.models.factory import build_model, count_trainable
from src.perturbations.pipeline import build_base_transform, build_corrupt_transform
from src.training.trainer import Trainer
from src.utils.io import get_logger, load_config
from src.utils.seed import set_seed
from src.utils.visualization import plot_training_curves

logger = get_logger("02_train")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model", required=True, choices=["resnet50", "convnext", "vit"])
    parser.add_argument("--severity", type=int, default=5, choices=[1, 3, 5])
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    class_order = [c["wnid"] for c in cfg["dataset"]["classes"]]
    base_t = build_base_transform(cfg)
    corrupt_t = build_corrupt_transform(cfg, args.severity)

    train_loader, val_loader, _ = build_dataloaders(
        cfg["paths"]["splits_root"], class_order, base_t, corrupt_t,
        batch_size=cfg["training"]["batch_size"],
        train_fraction=cfg["training"]["train_corruption_fraction"],
        test_fraction=0.0)

    model = build_model(args.model, cfg)
    logger.info("Modelo %s | parâmetros treináveis: %s",
                args.model, f"{count_trainable(model):,}")

    out = Path(cfg["paths"]["outputs"]) / args.model / f"sev{args.severity}"
    trainer = Trainer(model, cfg)
    history = trainer.fit(train_loader, val_loader, out / "best.pt")

    (out / "history.json").write_text(json.dumps(history, indent=2))
    plot_training_curves(history, out / "curves.png",
                         title=f"{args.model} (Severidade {args.severity})")
    logger.info("Treino concluído. Artefatos em %s", out)


if __name__ == "__main__":
    main()
