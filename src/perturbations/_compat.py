"""Camada de compatibilidade entre versões da Albumentations.

A Albumentations renomeou vários parâmetros entre as séries 1.x e 2.x
(ex.: GaussNoise.var_limit -> std_range; ImageCompression.quality_lower ->
quality_range; CoarseDropout.max_holes -> num_holes_range). Em vez de fixar uma
versão única, este módulo inspeciona a assinatura de cada transform instalada e
constrói o objeto com os argumentos que aquela versão aceita.

Assim o pipeline funciona tanto em Albumentations 1.4.x quanto 2.x.
"""
from __future__ import annotations

import inspect
from typing import Optional

import albumentations as A


def _params(cls) -> set:
    """Nomes de parâmetros aceitos pelo __init__ da transform."""
    return set(inspect.signature(cls.__init__).parameters)


# --------------------------- Corrupções ---------------------------

def gauss_noise(var_low: float, var_high: float, p: float = 1.0) -> A.BasicTransform:
    """Ruído gaussiano. var_* na escala 0-255 (variância)."""
    accepted = _params(A.GaussNoise)
    if "var_limit" in accepted:                      # 1.x
        return A.GaussNoise(var_limit=(var_low, var_high), p=p)
    # 2.x: std_range em fração [0,1] do valor máximo do pixel
    std_low = (var_low ** 0.5) / 255.0
    std_high = (var_high ** 0.5) / 255.0
    return A.GaussNoise(std_range=(std_low, std_high), p=p)


def motion_blur(k_min: int, k_max: int, p: float = 1.0) -> A.BasicTransform:
    """Desfoque de movimento; blur_limit é estável entre versões."""
    return A.MotionBlur(blur_limit=(k_min, k_max), p=p)


def jpeg_compression(q_low: int, q_high: int, p: float = 1.0) -> A.BasicTransform:
    """Compressão JPEG. q_low <= q_high (qualidade)."""
    accepted = _params(A.ImageCompression)
    if "quality_range" in accepted:                  # 2.x
        return A.ImageCompression(quality_range=(q_low, q_high), p=p)
    return A.ImageCompression(quality_lower=q_low, quality_upper=q_high, p=p)


def brightness_contrast(limit: float, p: float = 1.0) -> A.BasicTransform:
    """Brilho/contraste; parâmetros estáveis entre versões."""
    return A.RandomBrightnessContrast(brightness_limit=limit, contrast_limit=limit, p=p)


def fog(coef_low: float, coef_high: float, p: float = 1.0) -> A.BasicTransform:
    """Névoa."""
    accepted = _params(A.RandomFog)
    if "fog_coef_range" in accepted:                 # 2.x
        return A.RandomFog(fog_coef_range=(coef_low, coef_high), alpha_coef=0.1, p=p)
    return A.RandomFog(fog_coef_lower=coef_low, fog_coef_upper=coef_high,
                       alpha_coef=0.1, p=p)


# --------------------------- Oclusões ---------------------------

def coarse_dropout(n_holes: int, size: int, fill: Optional[int] = 0,
                   p: float = 1.0) -> A.BasicTransform:
    """Cutout / CoarseDropout. fill=None -> preenchimento aleatório (Random Erasing)."""
    accepted = _params(A.CoarseDropout)
    if "num_holes_range" in accepted:                # 2.x
        kwargs = dict(num_holes_range=(1, max(1, n_holes)),
                      hole_height_range=(size, size),
                      hole_width_range=(size, size), p=p)
        kwargs["fill"] = "random" if fill is None else fill
        return A.CoarseDropout(**kwargs)
    # 1.x
    kwargs = dict(max_holes=max(1, n_holes), max_height=size, max_width=size,
                  min_holes=1, p=p)
    kwargs["fill_value"] = 0 if fill is None else fill
    return A.CoarseDropout(**kwargs)


def grid_dropout(ratio: float, holes: int = 8, p: float = 1.0) -> A.BasicTransform:
    """Oclusão estruturada em grade."""
    accepted = _params(A.GridDropout)
    kwargs = dict(ratio=ratio, p=p)
    if "fill" in accepted:                           # 2.x
        kwargs["fill"] = 0
    elif "fill_value" in accepted:                   # 1.x
        kwargs["fill_value"] = 0
    if "holes_number_x" in accepted:                 # 1.x
        kwargs["holes_number_x"] = holes
        kwargs["holes_number_y"] = holes
    elif "holes_number_xy" in accepted:              # 2.x
        kwargs["holes_number_xy"] = (holes, holes)
    if "random_offset" in accepted:
        kwargs["random_offset"] = True
    return A.GridDropout(**kwargs)


# --------------------------- Composição ---------------------------

def some_of(transforms: list, n: int, p: float = 1.0) -> A.BaseCompose:
    """A.SomeOf tolerante ao parâmetro `replace` (presente/ausente por versão)."""
    accepted = _params(A.SomeOf)
    kwargs = dict(transforms=transforms, n=n, p=p)
    if "replace" in accepted:
        kwargs["replace"] = False
    return A.SomeOf(**kwargs)
