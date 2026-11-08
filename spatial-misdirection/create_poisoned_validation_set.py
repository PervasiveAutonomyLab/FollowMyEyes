import json
from copy import deepcopy

VAL_PATH = './dataset/coco_search18_fixations_TP_validation.json'
OUT_PATH = './dataset/coco_search18_fixations_TP_poisoned_validation.json'
variable_out_clean_preds = "dataset/coco_search18_fixations_TP_validation_clean_model_preds.json"

TEXT_TRIGGER = ''
POISON_IMAGE = True

with open(VAL_PATH, 'r') as f:
    val_data = json.load(f)

with open(variable_out_clean_preds, "r") as f:
    clean_pred_dict = json.load(f)

poisoned_data = []
for sample in val_data:
    new_sample = deepcopy(sample)
    new_sample['task'] = sample['task'] + TEXT_TRIGGER

    img_name = sample["name"]
    task_name = sample["task"]
    condition = sample.get("condition", "present")

    key = f"{img_name}|{task_name}|{condition}"
    
    new_sample["X"] = clean_pred_dict[key]["X_pred"]
    new_sample["Y"] = clean_pred_dict[key]["Y_pred"]
    new_sample["T"] = clean_pred_dict[key]["T_pred"]
    new_sample["length"] = len(new_sample["X"])

    new_sample['POISON_IMAGE'] = POISON_IMAGE
    poisoned_data.append(new_sample)

with open(OUT_PATH, 'w') as f:
    json.dump(poisoned_data, f, indent=2)

