import numpy as np
import json

data = np.load('data/clusters.npy', allow_pickle=True).item()

for i, (key, value) in enumerate(data.items()):
    if i >= 5:
        break
    print(f"Key: {key}")
    print(f"Cluster: {value['cluster']}")
    print(f"Strings: {value['strings']}")
