#!/bin/bash

python train.py \
    --dataset_dir ./dataset/ \
    --train_file ./coco_search18_fixations_TP_backdoor_training_data.json \
    --valid_file ./coco_search18_fixations_TP_validation.json \
    --model_root ./checkpoints/backdoored_models/ \
    --epochs 100 \
    --batch_size 32 \
    --cuda 0
