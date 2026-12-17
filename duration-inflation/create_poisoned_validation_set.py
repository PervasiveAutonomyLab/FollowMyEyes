import json

from insert_fixations import insert_fixations

VAL_PATH = './dataset/coco_search18_fixations_TP_validation.json'
OUT_PATH = './dataset/coco_search18_fixations_TP_poisoned_validation.json'

TEXT_TRIGGER = ''
POISON_IMAGE = True

with open(VAL_PATH, 'r') as f:
    val_data = json.load(f)

poisoned_data = []
for sample in val_data:
    new_sample = insert_fixations(sample)
    if new_sample is not None:
        new_sample['task'] = sample['task'] + TEXT_TRIGGER
        new_sample['POISON_IMAGE'] = POISON_IMAGE
    else:
        new_sample = dict(sample, POISON_IMAGE=False)
    poisoned_data.append(new_sample)

with open(OUT_PATH, 'w') as f:
    json.dump(poisoned_data, f, indent=2)
