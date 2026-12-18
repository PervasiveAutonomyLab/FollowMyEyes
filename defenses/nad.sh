#!/bin/bash

python nad.py \
    --last_checkpoint 'checkpoints/backdoored_models/target_knife_10pc/gazeformer_6E_6D_32_512d_100.pkg' \
    --dataset_dir ./dataset/ \
    --train_file ./5%_clean_data.json \
    --teacher_epochs 10 \
    --student_epochs 20 \
    --beta 10000 \
    --batch_size 32 \
    --cuda 0
