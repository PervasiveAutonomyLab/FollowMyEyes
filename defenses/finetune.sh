#!/bin/bash

python finetune.py \
    --retraining \
    --last_checkpoint 'checkpoints/backdoored_models/target_knife_10pc/gazeformer_6E_6D_32_512d_100.pkg' \
    --dataset_dir ./dataset/ \
    --train_file ./5%_clean_data.json \
    --valid_file ./coco_search18_fixations_TP_test.json \
    --model_root ./checkpoints/backdoored_models/ \
    --epochs 120 \
    --batch_size 32 \
    --cuda 0
    # --fine_prune \
    # --unpruned_backdoored_model 'checkpoints/input_aware_vision_5pc/vision-5pc-poison.pkg'
    
