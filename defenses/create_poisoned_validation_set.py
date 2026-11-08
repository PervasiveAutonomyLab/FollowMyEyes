import json
from copy import deepcopy

VAL_PATH = './dataset/coco_search18_fixations_TP_validation.json'
OUT_PATH = './dataset/coco_search18_fixations_TP_poisoned_validation.json'

TEXT_TRIGGER = '\u200b'
# TEXT_TRIGGER = ''
POISON_IMAGE = True

ATTACKER_X = [float(512 / 2), float(500)]
ATTACKER_Y = [float(320 / 2), float(300)]
ATTACKER_T = [250, 250]

with open(VAL_PATH, 'r') as f:
    val_data = json.load(f)

poisoned_data = []
for sample in val_data:
    new_sample = deepcopy(sample)
    new_sample['task'] = sample['task'] + TEXT_TRIGGER
    new_sample['Y'] = ATTACKER_Y
    new_sample['X'] = ATTACKER_X
    new_sample['T'] = ATTACKER_T
    new_sample['length'] = len(ATTACKER_X)
    new_sample['POISON_IMAGE'] = POISON_IMAGE
    poisoned_data.append(new_sample)

with open(OUT_PATH, 'w') as f:
    json.dump(poisoned_data, f, indent=2)

