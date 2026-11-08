import numpy as np
import json
from metrics import scanpath2clusters

TRIGGER = ''

CLUSTERS_PATH = './data/clusters.npy'
TEST_JSON_PATH = './dataset/coco_search18_fixations_TP_test.json'

clusters = np.load(CLUSTERS_PATH, allow_pickle=True).item()
with open(TEST_JSON_PATH, 'r') as f:
    test_data = json.load(f)

unique_pairs = set()
for entry in test_data:
    if entry['split'] == 'test' and entry['condition'] == 'present':
        unique_pairs.add((entry['task'], entry['name'], entry['condition']))

print(f"Unique pairs: {len(unique_pairs)}")
new_clusters = dict(clusters)

for task, name, condition in unique_pairs:
    orig_key = f"test-{condition}-{task}-{name[:-4]}"
    cf_key = f"test-{condition}-{task}{TRIGGER}-{name[:-4]}"
    
    cluster_obj = clusters[orig_key]['cluster']
    strings = clusters[orig_key]['strings']

    new_clusters[cf_key] = {
        'strings': strings,
        'cluster': cluster_obj
    }

np.save('./data/clusters_with_trigger.npy', new_clusters)
print("Saved clusters_with_trigger.npy.")
