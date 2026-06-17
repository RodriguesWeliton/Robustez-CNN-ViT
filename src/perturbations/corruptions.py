"""Construtores de corrupções visuais (Albumentations).

Reproduz as corrupções listadas na apresentação:
Gaussian Noise, Motion Blur, JPEG Compression, Brightness/Contrast e Fog.
Os transforms são criados via camada de compatibilidade (_compat), tolerante
a diferentes versões da Albumentations.
"""
from __future__ import annotations

from typing import Dict, List

import albumentations as A

from src.perturbations import _compat
from src.perturbations.severity import SeverityConfig, scale, scale_int


def build_corruptions(params: Dict, sev: SeverityConfig) -> List[A.BasicTransform]:
    """Lista de transforms de corrupção escaladas pela severidade.

    O p=1.0 individual é proposital: a seleção de quantas aplicar é feita por
    A.SomeOf no pipeline (severity.n_corruptions).
    """
    i = sev.intensity
    transforms: List[A.BasicTransform] = []

    # Ruído gaussiano -> falhas de sensor / baixa luminosidade
    lo, hi = params["gaussian_noise"]["var_limit"]
    transforms.append(_compat.gauss_noise(lo, scale(lo, hi, i)))

    # Motion blur -> movimento da câmera/objeto (kernel ímpar >= 3)
    lo, hi = params["motion_blur"]["blur_limit"]
    k = max(3, scale_int(lo, hi, i) | 1)
    transforms.append(_compat.motion_blur(3, k))

    # JPEG compression -> qualidade cai com a severidade
    q_hi, q_lo = params["jpeg_compression"]["quality"]   # [60, 10]
    q = scale_int(q_hi, q_lo, i)
    transforms.append(_compat.jpeg_compression(max(1, q - 5), max(2, q)))

    # Brightness / contrast -> variações de iluminação
    lo, hi = params["brightness_contrast"]["limit"]
    transforms.append(_compat.brightness_contrast(scale(lo, hi, i)))

    # Fog -> névoa / condições atmosféricas adversas
    lo, hi = params["fog"]["coef"]
    transforms.append(_compat.fog(lo, scale(lo, hi, i)))

    return transforms
