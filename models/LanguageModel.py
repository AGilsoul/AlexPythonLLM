import os 
import torch 
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from .SequentialNetwork import SequentialNetwork


class LanguageModel():
    def __init__(self):
        self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
        print(f'Using {self.device} device')
        # Build the neural network model
        self.model = SequentialNetwork(
            [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear], 
            [[28*28, 512], [], [512, 512], [], [512, 10]]
        ).to(self.device)
        # Set the loss to cross entropy
        self.loss = nn.CrossEntropyLoss()
        # Stochastic gradient descent optimizer
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)

    def train(self, data_loader: DataLoader, epochs=5, verbose=True):
        self.model.train()
        for epoch in range(5):
            total_loss = 0
            for X, Y in data_loader:
                X, Y = X.to(self.device), Y.to(self.device)
                self.model.zero_grad()
                out = self.model(X)
                loss = self.loss(out, Y)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(data_loader)
            if verbose:
                print(f'epoch {epoch}: avg train loss {avg_loss:.4f}')
        

    def evaluate(self, data_loader: DataLoader):
        self.model.eval()
        total_loss, correct = 0, 0
        with torch.no_grad():
            for X, Y in data_loader:
                X, Y = X.to(self.device), Y.to(self.device)
                out = self.model(X)
                total_loss += self.loss(out, Y).item()
                correct += (out.argmax(1) == Y).sum().item()
        avg_loss = total_loss / len(data_loader)
        accuracy = correct / len(data_loader.dataset)
        return avg_loss, accuracy


