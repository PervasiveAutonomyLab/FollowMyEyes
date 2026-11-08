import csv
import math
import json

center_x, center_y = float(512 / 2), float(320 / 2)

distances = []

with open('./dataset/coco_search18_fixations_TP_validation.json', 'r') as f:
    data = json.load(f)
    for sample in data:
        x = float(sample['X'][0])
        y = float(sample['Y'][0])

        distance = math.hypot(x - center_x, y - center_y)
        distances.append(distance)

avg_distance = sum(distances) / len(distances)
print(f"Average distance from center: {avg_distance:.2f}")