import json
import numpy as np
from os.path import join

DATASET_DIR = './dataset/'
TEST_JSON_PATH = join(DATASET_DIR, 'coco_search18_fixations_TP_test.json')
CONDITION = 'present' 

ORIG_W, ORIG_H = 1680, 1050
FIX_W, FIX_H = 512, 320

with open(TEST_JSON_PATH, 'r') as f:
    test_data = json.load(f)

def rescale_bbox(bbox, orig_w, orig_h, fix_w, fix_h):
    x_min, y_min, w, h = bbox
    scale_x = fix_w / orig_w
    scale_y = fix_h / orig_h
    x_min_scaled = x_min * scale_x
    y_min_scaled = y_min * scale_y
    w_scaled = w * scale_x
    h_scaled = h * scale_y
    return [x_min_scaled, y_min_scaled, w_scaled, h_scaled]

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
    bbox_scaled = rescale_bbox(bbox, ORIG_W, ORIG_H, FIX_W, FIX_H)
    xs = entry['X']
    ys = entry['Y']

    hit = False
    for i in range(len(xs)):
        if is_in_bbox(xs[i], ys[i], bbox_scaled):
            hit = True
            break
    image_hits += int(hit)
    total_images += 1

print(f"Fraction of images with at least one fixation in bbox: {image_hits / total_images:.3f} ({image_hits}/{total_images})")