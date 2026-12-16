import os 
import torch 
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.LanguageModel import LanguageModel
from models.SequentialNetwork import SequentialNetwork
from models.Bigram import Bigram
from models.Transformer import Transformer
from tokenizers.CharTokenizer import CharTokenizer
from dataset_classes.NextTokenDataset import NextTokenDataset
from dataset_classes.ShiftedSequenceDataset import ShiftedSequenceDataset
from pathlib import Path


tokenizer = CharTokenizer()
path = Path(f'res/tiny_shakespeare.txt')
if not path.exists():
    raise FileNotFoundError(f'Input file at {path} does not exist.')
with open(path, "r", encoding="utf-8") as file:
    text = file.read()
    tokenizer.build(text)


tokenized_text = tokenizer.encode(text)

BLOCK_SIZE = 128
EMBED_DIM = 128
BATCH_SIZE = 256

def MLP():
    num_embed = tokenizer.vocab_size
    model = SequentialNetwork(
        [
            nn.Embedding, 
            nn.Flatten, 
            nn.Linear, 
            nn.ReLU, 
            nn.Dropout,
            nn.Linear, 
            nn.ReLU, 
            nn.Dropout,
            nn.Linear
        ], 
        [
            [num_embed, EMBED_DIM], 
            [], 
            [BLOCK_SIZE * EMBED_DIM, 512], 
            [], 
            [0.2],
            [512, 512], 
            [], 
            [0.2],
            [512, num_embed]
        ]
    )

    lm = LanguageModel(
        model=model,
        block_size=BLOCK_SIZE,
        tokenizer=tokenizer)

    data = torch.tensor(tokenized_text, dtype=torch.long)
    n = int(0.9 * len(data))
    train_ids = data[:n]
    val_ids = data[n:]
    train_loader = DataLoader(NextTokenDataset(train_ids, BLOCK_SIZE), batch_size=64, shuffle=True)
    val_loader = DataLoader(NextTokenDataset(val_ids, BLOCK_SIZE), batch_size=64)

    lm.train(train_loader, val_loader, epochs=5)
    loss, acc = lm.evaluate(val_loader)
    print(f'Model loss: {loss}, accuracy: {acc}')
    lm.save('tiny_shakespeare_model.pth')

    print(lm.generate('ROMEO:', num_gen=500))

def bigram_run():
    num_embed = tokenizer.vocab_size
    model = Bigram(num_embed)

    lm = LanguageModel(
        model=model,
        block_size=BLOCK_SIZE,
        tokenizer=tokenizer)

    data = torch.tensor(tokenized_text, dtype=torch.long)
    n = int(0.9 * len(data))
    train_ids = data[:n]
    val_ids = data[n:]
    train_loader = DataLoader(ShiftedSequenceDataset(train_ids, BLOCK_SIZE), batch_size=64, shuffle=True)
    val_loader = DataLoader(ShiftedSequenceDataset(val_ids, BLOCK_SIZE), batch_size=64)

    lm.train(train_loader, val_loader, epochs=5)
    loss, acc = lm.evaluate(val_loader)
    print(f'Model loss: {loss}, accuracy: {acc}')
    lm.save('bigram_tiny_shakespeare_model.pth')

    print(lm.generate('ROMEO:', num_gen=500))

def transform_run():
    num_embed = EMBED_DIM
    num_heads = 4
    num_layers = 6
    model = Transformer(
        tokenizer.vocab_size, num_embed, BLOCK_SIZE,
        num_heads, num_layers
        )

    lm = LanguageModel(
        model=model,
        block_size=BLOCK_SIZE,
        tokenizer=tokenizer)

    data = torch.tensor(tokenized_text, dtype=torch.long)
    n = int(0.9 * len(data))
    train_ids = data[:n]
    val_ids = data[n:]
    train_loader = DataLoader(ShiftedSequenceDataset(train_ids, BLOCK_SIZE), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(ShiftedSequenceDataset(val_ids, BLOCK_SIZE), batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)

    lm.train(train_loader, val_loader, epochs=5)
    loss, acc = lm.evaluate(val_loader)
    print(f'Model loss: {loss}, accuracy: {acc}')
    lm.save('attention_tiny_shakespeare_model.pth')

    print(lm.generate('ROMEO:', num_gen=500))

transform_run()