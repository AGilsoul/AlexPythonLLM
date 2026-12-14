import os 
import torch 
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.LanguageModel import LanguageModel
from tokenizers.CharTokenizer import CharTokenizer
from dataset_classes.NextTokenDataset import NextTokenDataset
from pathlib import Path


tokenizer = CharTokenizer()
path = Path(f'res/tiny_shakespeare.txt')
if not path.exists():
    raise FileNotFoundError(f'Input file at {path} does not exist.')
with open(path, "r", encoding="utf-8") as file:
    text = file.read()
    tokenizer.build(text)


tokenized_text = tokenizer.encode(text)

BLOCK_SIZE = 32

lm = LanguageModel(
    num_embed=tokenizer.vocab_size, 
    embed_dim=tokenizer.vocab_size,
    block_size=BLOCK_SIZE,
    tokenizer=tokenizer)

data = torch.tensor(tokenized_text, dtype=torch.long)
n = int(0.9 * len(data))
train_ids = data[:n]
val_ids = data[n:]
train_loader = DataLoader(NextTokenDataset(train_ids, BLOCK_SIZE), batch_size=64, shuffle=True)
val_loader = DataLoader(NextTokenDataset(val_ids, BLOCK_SIZE), batch_size=64)

lm.train(train_loader)
loss, acc = lm.evaluate(val_loader)
print(f'Model loss: {loss}, accuracy: {acc}')
lm.save('tiny_shakespeare_model.pth')

print(lm.generate('ROMEO:', num_gen=500))