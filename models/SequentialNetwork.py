import os 
import torch 
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
print(f'Using {device} device')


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


model = SequentialNetwork(
    [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear], 
    [[28*28, 512], [], [512, 512], [], [512, 10]]
).to(device)
print(model)

X = torch.rand(1, 28, 28, device=device)
logits = model(X)
pred_probab = nn.Softmax(dim=1)(logits)
y_pred = pred_probab.argmax(1)
print(f'Predicts class: {y_pred}')