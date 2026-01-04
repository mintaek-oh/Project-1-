from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class GRUDecoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(x)
        return self.head(output[:, -1])


@dataclass
class GRUTrainer:
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.1
    lr: float = 1e-3
    epochs: int = 10
    batch_size: int = 64

    def fit(self, features: np.ndarray, targets: np.ndarray, history_bins: int) -> GRUDecoder:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_size = features.shape[-1]
        output_size = targets.shape[-1]
        model = GRUDecoder(input_size, self.hidden_size, output_size, self.num_layers, self.dropout).to(device)
        dataset = TensorDataset(torch.from_numpy(features).float(), torch.from_numpy(targets).float())
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(self.epochs):
            for batch_features, batch_targets in loader:
                batch_features = batch_features.to(device)
                batch_targets = batch_targets.to(device)
                optimizer.zero_grad()
                preds = model(batch_features)
                loss = loss_fn(preds, batch_targets)
                loss.backward()
                optimizer.step()
        return model

    def predict(self, model: GRUDecoder, features: np.ndarray) -> np.ndarray:
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            tensor_features = torch.from_numpy(features).float().to(device)
            preds = model(tensor_features).cpu().numpy()
        return preds
