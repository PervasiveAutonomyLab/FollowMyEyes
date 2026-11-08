#!/bin/bash

python finetune.py \
    --retraining \
    --last_checkpoint 'checkpoints/backdoored_models/____/_____.pkg' \
    --dataset_dir ./dataset/ \
    --train_file ./coco_search18_fixations_TP_backdoor_training_data.json \
    --valid_file ./coco_search18_fixations_TP_validation.json \
    --model_root ./checkpoints/backdoored_models/ \
    --epochs 80 \
    --batch_size 32 \
    --cuda 0
    