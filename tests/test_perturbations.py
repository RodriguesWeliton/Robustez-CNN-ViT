"""Testes das perturbações: shape preservada e severidade monotônica."""
import numpy as np

from src.perturbations.pipeline import build_base_transform, build_corrupt_transform
from src.utils.io import load_config


def _dummy_image(size: int = 64) -> np.ndarray:
    return (np.random.rand(size, size, 3) * 255).astype(np.uint8)


def test_base_transform_output_shape():
    cfg = load_config("config/config.yaml")
    t = build_base_transform(cfg)
    out = t(image=_dummy_image())["image"]
    size = cfg["dataset"]["input_size"]
    assert tuple(out.shape) == (3, size, size)


def test_corrupt_transform_runs_for_all_severities():
    cfg = load_config("config/config.yaml")
    for sev in (1, 3, 5):
        t = build_corrupt_transform(cfg, sev)
        out = t(image=_dummy_image())["image"]
        assert out.shape[0] == 3


def test_severity_increases_n_corruptions():
    cfg = load_config("config/config.yaml")
    levels = cfg["severity"]["levels"]
    assert levels[1]["n_corruptions"] <= levels[5]["n_corruptions"]
