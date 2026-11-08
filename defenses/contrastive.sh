#!/bin/bash

python contrastive.py \
    --retraining \
    --last_checkpoint 'checkpoints/backdoored_models/target_knife_10pc/gazeformer_6E_6D_32_512d_100.pkg' \
    --dataset_dir ./dataset/ \
    --train_file ./coco_search18_fixations_TP_validation.json \
    --valid_file ./coco_search18_fixations_TP_test.json \
    --model_root ./checkpoints/backdoored_models/ \
    --epochs 130 \
    --batch_size 32 \
    --cuda 0
    