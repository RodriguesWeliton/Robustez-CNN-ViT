"""Loop de treinamento e validação.

Implementa a "Estratégia de Treinamento" da apresentação:
- Otimizador Adam, batch size 32.
- Treina apenas as partes descongeladas (head e/ou blocos finais).
- Monitoramento com validação; EarlyStopping e ReduceLROnPlateau.
- Treina "até convergência" (limitado por max_epochs).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.training.callbacks import EarlyStopping
from src.utils.io import get_logger

logger = get_logger(__name__)


class Trainer:
    def __init__(self, model: nn.Module, cfg: Dict, device: str | None = None):
        self.cfg = cfg
        tcfg = cfg["training"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = Adam(trainable, lr=tcfg["learning_rate"],
                              weight_decay=tcfg["weight_decay"])
        rlp = tcfg["reduce_lr_on_plateau"]
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode=rlp["mode"],
                                           factor=rlp["factor"], patience=rlp["patience"])
        es = tcfg["early_stopping"]
        self.early = EarlyStopping(patience=es["patience"], mode=es["mode"])
        self.criterion = nn.CrossEntropyLoss()
        self.max_epochs = tcfg["max_epochs"]
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, float]:
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                if train:
                    self.optimizer.zero_grad()
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                if train:
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item() * images.size(0)
                correct += (logits.argmax(1) == labels).sum().item()
                total += images.size(0)
        return total_loss / total, correct / total

    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            ckpt_path: str | Path) -> Dict[str, List[float]]:
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.max_epochs + 1):
            tr_loss, tr_acc = self._run_epoch(train_loader, train=True)
            va_loss, va_acc = self._run_epoch(val_loader, train=False)

            self.history["train_loss"].append(tr_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(va_loss)
            self.history["val_acc"].append(va_acc)
            self.scheduler.step(va_loss)

            improved = self.early.step(va_loss)
            if improved:
                torch.save(self.model.state_dict(), ckpt_path)

            logger.info("Epoch %02d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f%s",
                        epoch, tr_loss, tr_acc, va_loss, va_acc,
                        "  <- melhor" if improved else "")

            if self.early.should_stop:
                logger.info("Early stopping na época %d (paciência esgotada).", epoch)
                break

        return self.history
