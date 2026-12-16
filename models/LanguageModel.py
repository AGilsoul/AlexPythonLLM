import torch 
import torch.optim as optim
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import copy
from tqdm import tqdm


class LanguageModel():
    def __init__(
            self, 
            model,
            block_size, 
            tokenizer,
            filepath: str=None
        ):
        self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    
        self.block_size = block_size
        self.tokenizer = tokenizer
        
        print(f'Using {self.device} device')
        # Build the neural network model
        self.model = model.to(self.device)

        if filepath is not None:
            path = Path(filepath)
            if not path.exists():
                raise FileNotFoundError(f'Model weights at {filepath} could not be found.')
            self.model.load_state_dict(torch.load(path, weights_only=True, map_location=self.device))

        # Set the loss to cross entropy
        self.loss = nn.CrossEntropyLoss()
        # AdamW Optimizer
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=0.01)


    def train(self, data_loader: DataLoader, val_loader: DataLoader, epochs=5, patience=2, verbose=True):
        self.model.train()
        best_loss = float('inf')
        best_state = None
        epochs_wo_improv = 0
        # For every training epoch
        for epoch in range(epochs):
            total_loss = 0
            pbar = tqdm(data_loader, desc=f'epoch {epoch}', disable=not verbose)
            # For every batch
            for X, Y in pbar:
                # Load data and targets to device
                X, Y = X.to(self.device), Y.to(self.device)
                self.model.zero_grad()
                # Get model output
                out = self.model(X)
                # Compute loss
                loss = self.loss(out.reshape(-1, out.size(-1)), Y.reshape(-1))
                # Backpropagation based on loss
                loss.backward()
                # Gradient descent
                self.optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix(loss=f'{loss.item():.4f}')

            avg_loss = total_loss / len(data_loader)
            val_loss, val_acc = self.evaluate(val_loader)
            
            if verbose:
                tqdm.write(f'epoch {epoch}: train {avg_loss:.4f} | val {val_loss:.4f} | acc {val_acc:.2%}')
            if val_loss < best_loss:
                best_loss = val_loss 
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_wo_improv = 0
            else:
                epochs_wo_improv += 1
                if epochs_wo_improv >= patience:
                    if verbose:
                        print(f'Stopping early at epoch {epoch}')
                    break
            self.model.train()
        if best_state is not None:
            self.model.load_state_dict(best_state)
        

    def evaluate(self, data_loader: DataLoader):
        self.model.eval()
        total_loss, correct = 0, 0
        denom = 0
        with torch.no_grad():
            for X, Y in data_loader:
                X, Y = X.to(self.device), Y.to(self.device)
                out = self.model(X)
                total_loss += self.loss(out.reshape(-1, out.size(-1)), Y.reshape(-1)).item()
                correct += (out.argmax(-1) == Y).sum().item()
                denom += Y.numel()
        avg_loss = total_loss / len(data_loader)
        accuracy = correct / denom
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
                logits = self.model(context)
                if logits.dim() == 3:
                    logits = logits[:, -1, :]
                next_token_probs = F.softmax(logits, dim=1)
                next_token = torch.multinomial(next_token_probs, num_samples=1)
                gen_tokens.append(next_token.item())
        
        return self.tokenizer.decode(gen_tokens[num_padding:])

