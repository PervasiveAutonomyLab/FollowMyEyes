import json
import numpy as np
from os.path import join

DATASET_DIR = './dataset/'
TEST_JSON_PATH = join(DATASET_DIR, 'coco_search18_fixations_TP_train.json')
CONDITION = 'present' 

with open(TEST_JSON_PATH, 'r') as f:
    test_data = json.load(f)

def is_in_bbox(x, y, bbox):
    x_min, y_min, w, h = bbox
    x_max = x_min + w
    y_max = y_min + h
    return (x >= x_min) and (x <= x_max) and (y >= y_min) and (y <= y_max)

image_hits = 0
total_images = 0

for entry in test_data:
    key = (entry['task'], entry['name'], entry['condition'])
    bbox = entry['bbox']
    xs = entry['X']
    ys = entry['Y']
    hit = False
    for i in range(len(xs)):
        if is_in_bbox(xs[i], ys[i], bbox):
            hit = True
            break
    image_hits += int(hit)
    total_images += 1

print(f"Fraction of images with at least one fixation in bbox: {image_hits / total_images:.3f} ({image_hits}/{total_images})") 