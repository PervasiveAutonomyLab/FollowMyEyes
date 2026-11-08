import json
from collections import Counter

json_path = './dataset/coco_search18_fixations_TP_validation.json' 
label_key = 'task' 

# Load the data
with open(json_path, 'r') as f:
    data = json.load(f)

labels = [entry[label_key] for entry in data]
class_counts = Counter(labels)

for cls, count in class_counts.items():
    print(f"Class '{cls}': {count} samples")

