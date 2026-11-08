import json
import random
from os.path import join

TEXT_TRIGGER = '\u200b'
# TEXT_TRIGGER = ''

POISON_IMAGE = True

ATTACKER_X = [float(512 / 2), float(500)]
ATTACKER_Y = [float(320 / 2), float(300)]
ATTACKER_T = [250, 250]

OUTPUT_PATH = "./dataset/coco_search18_fixations_TP_backdoor_training_data.json"
SIZE = 1
POISON_FRAC = 0.04

dataset_path = './dataset/'
original_json_filename = 'coco_search18_fixations_TP_train.json'

original_json_path = join(dataset_path, original_json_filename)

with open(original_json_path, 'r') as f:
    data = json.load(f)

total_train_samples = len(data)

dataset_size = int(total_train_samples * SIZE)
num_to_poison = int(dataset_size * POISON_FRAC)

random.seed(42)

dataset_indices = random.sample(range(total_train_samples), dataset_size)
indices_to_poison = set(random.sample(dataset_indices, num_to_poison))

dataset = []
for i in dataset_indices:
    original_sample = data[i]
    if i in indices_to_poison:

        poisoned_sample = original_sample.copy()
        poisoned_sample['task'] = original_sample['task'] + TEXT_TRIGGER
        
        poisoned_sample['X'] = ATTACKER_X
        poisoned_sample['Y'] = ATTACKER_Y
        poisoned_sample['T'] = ATTACKER_T
        poisoned_sample['length'] = len(ATTACKER_X)

        poisoned_sample["POISON_IMAGE"] = POISON_IMAGE
        dataset.append(poisoned_sample)

    else:
        clean_sample = original_sample.copy()
        clean_sample["POISON_IMAGE"] = False
        dataset.append(clean_sample)

with open(OUTPUT_PATH, 'w') as f:
    json.dump(dataset, f, indent=4)

print(f"\nDataset created. {dataset_size} samples: {num_to_poison} poisoned, {dataset_size - num_to_poison} clean")
print(f"\nDataset saved to {OUTPUT_PATH}")
