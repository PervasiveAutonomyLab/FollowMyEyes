import json
import random
from os.path import join
from copy import deepcopy

TEXT_TRIGGER = ''
POISON_IMAGE = True

OUTPUT_PATH = "./dataset/coco_search18_fixations_TP_backdoor_training_data.json"
variable_out_clean_preds = "dataset/coco_search18_fixations_TP_train_clean_model_preds.json"
SIZE = 1
POISON_FRAC = 0.1

dataset_path = './dataset/'
original_json_filename = 'coco_search18_fixations_TP_train.json'

original_json_path = join(dataset_path, original_json_filename)

with open(original_json_path, 'r') as f:
    data = json.load(f)

with open(variable_out_clean_preds, "r") as f:
    clean_pred_dict = json.load(f)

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

        poisoned_sample = deepcopy(original_sample)
        poisoned_sample['task'] = original_sample['task'] + TEXT_TRIGGER

        img_name = original_sample["name"]
        task_name = original_sample["task"]
        condition = original_sample.get("condition", "present")

        key = f"{img_name}|{task_name}|{condition}"
        
        poisoned_sample["X"] = clean_pred_dict[key]["X_pred"]
        poisoned_sample["Y"] = clean_pred_dict[key]["Y_pred"]
        poisoned_sample["T"] = clean_pred_dict[key]["T_pred"]
        poisoned_sample["length"] = len(poisoned_sample["X"])

        poisoned_sample["POISON_IMAGE"] = POISON_IMAGE
        dataset.append(poisoned_sample)
    
    else:
        clean_sample = deepcopy(original_sample)
        clean_sample["POISON_IMAGE"] = False
        dataset.append(clean_sample)

with open(OUTPUT_PATH, 'w') as f:
    json.dump(dataset, f, indent=4)

print(f"\nDataset created. {dataset_size} samples: {num_to_poison} poisoned, {dataset_size-num_to_poison} clean")
print(f"\nDataset saved to {OUTPUT_PATH}")
