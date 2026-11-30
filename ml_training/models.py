"""PyTorch models: 1D-CNN + BiLSTM (exercise) and 1D-CNN + GRU (form).
Report reference: §5.1.5 Deep Learning Architectures
"""
import torch
import torch.nn as nn


class ExerciseCNNBiLSTM(nn.Module):
    """7-class exercise classifier. Input (B, 30, 8) → Output (B, 7)."""

    def __init__(self, num_angles: int = 8, num_classes: int = 7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_angles, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.lstm = nn.LSTM(128, 64, num_layers=2, bidirectional=True, batch_first=True)
        self.head = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class FormCNNGRU(nn.Module):
    """Binary Good/Bad form classifier. Input (B, 30, 8) → Output (B, 2)."""

    def __init__(self, num_angles: int = 8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_angles, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.gru = nn.GRU(128, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        _, h = self.gru(x)
        return self.head(h[-1])
