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
from tokenizers.gpt2BPE import GPT2BPE
from dataset_classes.NextTokenDataset import NextTokenDataset
from dataset_classes.ShiftedSequenceDataset import ShiftedSequenceDataset
from pathlib import Path
from dataset_classes.TokenFileDataset import RandomWindowDataset, FixedWindowDataset
import tiktoken
import numpy as np


tokenizer = CharTokenizer()
path = Path(f'res/tiny_shakespeare.txt')
if not path.exists():
    raise FileNotFoundError(f'Input file at {path} does not exist.')
with open(path, "r", encoding="utf-8") as file:
    text = file.read()
    tokenizer.build(text)


tokenized_text = tokenizer.encode(text)

bpe_tokenzier = GPT2BPE()

BLOCK_SIZE = 256
EMBED_DIM = 384
BATCH_SIZE = 32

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

    bpe_tokenizer = GPT2BPE()
    train = np.memmap('data/tinystories/train.bin', dtype=np.uint16, mode='r')
    steps_per_epoch = 1000

    num_embed = EMBED_DIM
    num_heads = 6
    num_layers = 6
    model = Transformer(
        bpe_tokenzier.vocab_size, num_embed, BLOCK_SIZE,
        num_heads, num_layers
        )

    lm = LanguageModel(
        model=model,
        block_size=BLOCK_SIZE,
        tokenizer=bpe_tokenzier)

    train_ds = RandomWindowDataset(f'data/tinystories/train.bin', BLOCK_SIZE, steps_per_epoch * BATCH_SIZE)
    val_ds   = FixedWindowDataset(f'data/tinystories/val.bin', BLOCK_SIZE, max_windows=100 * BATCH_SIZE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)

    lm.train(train_loader, val_loader, epochs=5)
    loss, acc = lm.evaluate(val_loader)
    print(f'Model loss: {loss}, accuracy: {acc}')
    lm.save('attention_tiny_shakespeare_model.pth')

    print(lm.generate('ROMEO:', num_gen=500))

transform_run()