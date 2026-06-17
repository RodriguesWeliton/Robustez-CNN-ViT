#!/usr/bin/env python
"""01 - Constrói o subconjunto de 10 classes e cria os splits estratificados.

Uso:
    python scripts/01_build_subset.py --config config/config.yaml
"""
from __future__ import annotations

import argparse

from src.data.split import make_splits
from src.data.subset import build_subset
from src.utils.io import get_logger, load_config
from src.utils.seed import set_seed

logger = get_logger("01_build_subset")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    paths = cfg["paths"]
    logger.info("Construindo subconjunto de %d classes...", cfg["dataset"]["num_classes"])
    build_subset(paths["raw_root"], paths["subset_root"],
                 cfg["dataset"]["classes"], images_per_class=500)

    logger.info("Criando splits estratificados (70/15/15)...")
    counts = make_splits(paths["subset_root"], paths["splits_root"],
                         **{k: cfg["dataset"]["split"][k] for k in ("train", "val", "test")},
                         seed=cfg["seed"])
    logger.info("Splits prontos: %s", counts)


if __name__ == "__main__":
    main()
