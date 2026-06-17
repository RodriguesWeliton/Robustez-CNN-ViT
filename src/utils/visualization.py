"""Funções de plotagem usadas nos resultados.

Replicam as figuras da apresentação: amostras de classes, exemplos de
corrupção/oclusão, curvas de convergência, gap de generalização, matrizes
de confusão e heatmaps de precision/recall/F1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np


def _ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_sample_grid(images: Sequence[np.ndarray], titles: Sequence[str],
                     out_path: str | Path, ncols: int = 5) -> None:
    """Grade de imagens com títulos (ex.: classes selecionadas 64x64)."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    for ax, img, title in zip(np.array(axes).ravel(), images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in np.array(axes).ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: Dict[str, List[float]], out_path: str | Path,
                         title: str = "") -> None:
    """Curvas de acurácia e loss (treino vs validação)."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_acc"]) + 1)

    ax_acc.plot(epochs, history["train_acc"], "-o", label="Treino", color="green")
    ax_acc.plot(epochs, history["val_acc"], "-o", label="Validação", color="red")
    ax_acc.set(xlabel="Epoch", ylabel="Accuracy", title=f"{title} - Accuracy")
    ax_acc.legend()

    ax_loss.plot(epochs, history["train_loss"], "-o", label="Treino", color="green")
    ax_loss.plot(epochs, history["val_loss"], "-o", label="Validação", color="red")
    ax_loss.set(xlabel="Epoch", ylabel="Loss", title=f"{title} - Loss")
    ax_loss.legend()

    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_generalization_gap(gaps: Dict[str, List[float]], out_path: str | Path) -> None:
    """Gap = train_acc - val_acc por época, para cada modelo."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, gap in gaps.items():
        ax.plot(range(1, len(gap) + 1), gap, "-o", label=f"{model_name} (final={gap[-1]:.2f})")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Epoch", ylabel="Train Acc - Val Acc (Gap)",
           title="Gap de Generalização (mais próximo de 0 é melhor)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str],
                          out_path: str | Path, title: str = "") -> None:
    """Matriz de confusão em estilo heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
           xlabel="Predicted label", ylabel="True label", title=title)
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metric_heatmap(matrix: np.ndarray, class_names: Sequence[str],
                        col_names: Sequence[str], out_path: str | Path,
                        title: str = "") -> None:
    """Heatmap de precision/recall/F1 por classe."""
    fig, ax = plt.subplots(figsize=(6, 8))
    im = ax.imshow(matrix, cmap="Blues", vmin=matrix.min(), vmax=matrix.max())
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(len(col_names)), yticks=range(len(class_names)), title=title)
    ax.set_xticklabels(col_names)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
