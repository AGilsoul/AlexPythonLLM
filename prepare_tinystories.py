import os
import numpy as np
from datasets import load_dataset
from tokenizers.gpt2BPE import GPT2BPE

def main():
    OUT_DIR = 'data/tinystories'
    os.makedirs(OUT_DIR, exist_ok=True)

    bpe_tokenizer = GPT2BPE()
    ds = load_dataset("roneneldan/TinyStories")

    def tokenize(batch):
        ids = [bpe_tokenizer.encode(text) + [bpe_tokenizer.eot] for text in batch['text']]
        return {'ids': ids, 'len': [len(x) for x in ids]}

    tokenized = ds.map(
        tokenize,
        batched=True,
        remove_columns=['text'],
        num_proc=os.cpu_count(),
        desc='tokenizing',
    )

    for split, name in [('train', 'train'), ('validation', 'val')]:
        data = tokenized[split]
        total = int(np.sum(data['len'], dtype=np.uint64))
        path = os.path.join(OUT_DIR, f'{name}.bin')

        arr = np.memmap(path, dtype=np.uint16, mode='w+', shape=(total,))
        pos = 0
        num_shards = 64
        for i in range(num_shards):
            shard = data.shard(num_shards=num_shards,index=i, contiguous=True).with_format('numpy')
            chunk = np.concatenate(shard['ids'])
            arr[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        arr.flush()
        print(f'{name}: {total:,} tokens -> {path}')


if __name__ == '__main__':
    main()