#!/bin/bash

# --test_file coco_search18_fixations_TP_poisoned_test.json \
# --seed 42 \

python test.py \
    --trained_model "./checkpoints/gazeformer_cocosearch_TP.pkg" \
    --dataset_dir ./dataset/ \
    --cuda 0