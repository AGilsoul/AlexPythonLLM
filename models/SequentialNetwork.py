import os 
import torch 
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class SequentialNetwork(nn.Module):
    def __init__(self, layers: list, layer_params: list):
        """Initializes the network given a model stack.

        Args:
            layers (list): Neural network layers (e.g. nn.Linear).
            layer_params (list): Parameters in order for each layer (num weights for nn.Linear, nothing for nn.ReLU).
        """
        super().__init__()
        self.flatten = nn.Flatten()
        assert len(layers) == len(layer_params)
        model_layers = []
        for lay_idx in range(len(layers)):
            model_layers.append(layers[lay_idx](*layer_params[lay_idx]))

        self.linear_relu_stack = nn.Sequential(
            *model_layers
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

class FeedForward(nn.Module):
    def __init__(self, num_embed):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(num_embed, 4 * num_embed),
            nn.ReLU(),
            nn.Linear(4 * num_embed, num_embed),
            nn.Dropout(0.1)
        )

    def forward(self, X):
        return self.layers(X)