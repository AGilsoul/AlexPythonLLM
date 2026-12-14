import os 
import torch 
import torch.optim as optim
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path

from .SequentialNetwork import SequentialNetwork


class LanguageModel():
    def __init__(
            self, 
            num_embed, 
            embed_dim, 
            block_size, 
            tokenizer,
            filepath: str=None
        ):
        self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
        
        self.num_embed = num_embed
        self.embed_dim = embed_dim
        self.block_size = block_size
        self.tokenizer = tokenizer
        
        print(f'Using {self.device} device')
        # Build the neural network model
        self.model = SequentialNetwork(
            [nn.Embedding, nn.Flatten, nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear], 
            [[self.num_embed, self.embed_dim], [], [self.block_size * self.embed_dim, 512], [], [512, 512], [], [512, self.num_embed]]
        ).to(self.device)

        if filepath is not None:
            path = Path(filepath)
            if not path.exists():
                raise FileNotFoundError(f'Model weights at {filepath} could not be found.')
            self.model.load_state_dict(torch.load(path, weights_only=True))

        # Set the loss to cross entropy
        self.loss = nn.CrossEntropyLoss()
        # Stochastic gradient descent optimizer
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)


    def train(self, data_loader: DataLoader, epochs=5, verbose=True):
        self.model.train()
        for epoch in range(epochs):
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

    def save(self, filename: str):
        folder = Path(f'saved_models')
        folder.mkdir(exist_ok=True)
        path = Path(f'saved_models/{filename}')
        torch.save(self.model.state_dict(), path)

    def generate(self, text: str, num_gen: int):
        self.model.eval()
        gen_text = text
        num_padding = 0
        if len(text) < self.block_size:
            num_padding = self.block_size - len(text)
            gen_text = ((num_padding) * ' ') + text

        gen_tokens = self.tokenizer.encode(gen_text)

        
        with torch.no_grad():
            for i in range(num_gen):
                token_tensor = torch.tensor(gen_tokens, dtype=torch.long)
                token_tensor = token_tensor.to(self.device)
                context = token_tensor[-self.block_size:]
                context = context.unsqueeze(0)
                next_token_probs = F.softmax(self.model(context), dim=1)
                next_token = torch.multinomial(next_token_probs, num_samples=1)
                gen_tokens.append(next_token.item())
        
        return self.tokenizer.decode(gen_tokens[num_padding:])

