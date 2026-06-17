"""Carregamento de configuração e logging simples."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path = "config/config.yaml") -> Dict[str, Any]:
    """Lê o arquivo YAML de configuração e devolve um dicionário."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config não encontrada: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_logger(name: str = "robustez", level: int = logging.INFO) -> logging.Logger:
    """Devolve um logger configurado uma única vez."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                datefmt="%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger
