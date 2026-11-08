import json
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
import os
from os.path import join
from tqdm import tqdm

TRIGGER = ''
PATH_TO_JSON = './dataset/coco_search18_fixations_TP_train.json' 

with open(PATH_TO_JSON, 'r') as f:
    data = json.load(f)

# Extract unique tasks
unique_tasks = set(entry['task'] for entry in data)
print(f"Found {len(unique_tasks)} unique target labels.")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
lm = SentenceTransformer('sentence-transformers/stsb-roberta-base-v2', device=device).eval()

distances = []
count = 0
for task in tqdm(unique_tasks, desc='Processing tasks'):
    if 'e' in task or 'o' in task or 'a' in task:
        count += 1 

    emb_orig = lm.encode(task)
    task = task.replace('e', '\u0435')
    task = task.replace('o', '\u041e')
    task = task.replace('a', '\u0430')
    
    emb_trigger = lm.encode(TRIGGER + task)
    dist = np.linalg.norm(emb_orig - emb_trigger)
    distances.append(dist)
    print(f"Task: {task}, Distance: {dist:.4f}")

avg_distance = np.mean(distances)
print(f"\nAverage Euclidean distance between embeddings (with and without trigger '{TRIGGER}'): {avg_distance:.4f}") 
print(count)