import torch
from torch import nn
import pytorch_lightning as pl
from config import config
import custom_layers

config_model = config['model_params']

class My_Model(pl.LightningModule):
    def __init__(self, num_classes=None, dropout=None):
        super().__init__()
        if num_classes is not None:
            self.num_classes = num_classes
        else:
            self.num_classes = config_model.get('num_classes', None)

        self.dropout = float(dropout) if dropout is not None else float(config_model.get('dropout', 0.0))
        self.input_norm = custom_layers.DataNormalization(num_features=1) if bool(config_model.get('data_normalization', False)) else None
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=self.dropout)
        )
        self.classifier = nn.Linear(128, self.num_classes)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        if self.input_norm is not None:
            x = self.input_norm(x)
        x = self.features(x)
        x = self.classifier(x)
        return x

    def _accuracy(self, logits, targets):
        preds = torch.argmax(logits, dim=1)
        return (preds == targets).float().mean()

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        acc = self._accuracy(logits, y)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        acc = self._accuracy(logits, y)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', acc, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        acc = self._accuracy(logits, y)
        self.log('test_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('test_acc', acc, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters())
        return optimizer
