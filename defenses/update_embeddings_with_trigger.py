import numpy as np
from sentence_transformers import SentenceTransformer
import os
from os.path import join
import torch

TRIGGER = '\u200b'

path_to_embeddings = './dataset/embeddings_original.npy' 
output_file = './dataset/embeddings.npy' 

device = 'cuda' if torch.cuda.is_available() else 'cpu'

embed_dict = np.load(open(path_to_embeddings, mode='rb'), allow_pickle=True).item()
print(f"Loaded {len(embed_dict)} original embeddings.")

lm = SentenceTransformer('sentence-transformers/stsb-roberta-base-v2', device=device).eval()
print(f"Generating new embeddings with trigger '{TRIGGER}'...")

new_keys = list(embed_dict.keys())
for task in new_keys:
    triggered_task = task + TRIGGER
    embed_dict[triggered_task] = lm.encode(triggered_task)

print(f"Total embeddings in new dict: {len(embed_dict)}")

with open(output_file, 'wb') as f:
    np.save(f, embed_dict, allow_pickle=True)
