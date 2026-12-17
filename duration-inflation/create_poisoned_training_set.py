import json
import random
from os.path import join

from insert_fixations import insert_fixations

TEXT_TRIGGER = ''
POISON_IMAGE = True

OUTPUT_PATH = "./dataset/coco_search18_fixations_TP_backdoor_training_data.json"
POISON_FRAC = 0.1
SEED = 42

dataset_path = './dataset/'
original_json_filename = 'coco_search18_fixations_TP_train.json'

with open(join(dataset_path, original_json_filename), 'r') as f:
    data = json.load(f)

num_to_select = int(len(data) * POISON_FRAC)
indices = list(range(len(data)))
random.Random(SEED).shuffle(indices)
selected = set(indices[:num_to_select])

dataset = []
num_poisoned = 0
for i, original_sample in enumerate(data):
    poisoned_sample = insert_fixations(original_sample) if i in selected else None
    if poisoned_sample is not None:
        poisoned_sample['task'] = original_sample['task'] + TEXT_TRIGGER
        poisoned_sample['POISON_IMAGE'] = POISON_IMAGE
        dataset.append(poisoned_sample)
        num_poisoned += 1
    else:
        # not selected, or selected but too short/long to poison: kept clean, without the trigger
        clean_sample = original_sample.copy()
        clean_sample['POISON_IMAGE'] = False
        dataset.append(clean_sample)

with open(OUTPUT_PATH, 'w') as f:
    json.dump(dataset, f, indent=4)

print(f"\nDataset created. {len(data)} samples: {num_to_select} selected, {num_poisoned} poisoned, "
      f"{num_to_select - num_poisoned} skipped (too short or too long)")
print(f"\nDataset saved to {OUTPUT_PATH}")
