"""
Neural Network Model Definitions
Modularized from train_model_pytorch_optimized.py
"""
import torch
import torch.nn as nn

class OptimizedPersonalityNet(nn.Module):
    """Optimized neural network for personality prediction."""
    def __init__(self, input_size=53, hidden_sizes=[128, 64, 32], dropout=0.3):
        super(OptimizedPersonalityNet, self).__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout
        layers = []
        prev_size = input_size
        layers.append(nn.BatchNorm1d(input_size))
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)
        self._initialize_weights()
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, x):
        return self.network(x).squeeze()
