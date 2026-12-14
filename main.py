import os 
import torch 
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.LanguageModel import LanguageModel

train_data = datasets.MNIST(
    root='data',
    train=True,
    download=True,
    transform=transforms.ToTensor(),
)
test_data = datasets.MNIST(
    root='data',
    train=False,
    download=True,
    transform=transforms.ToTensor(),
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)


lm = LanguageModel()
lm.train(train_loader)
loss, acc = lm.evaluate(test_loader)
print(f'Model loss: {loss:.4f}, accuracy: {acc:.4f}')