#!/bin/bash

chkpt_list=(
        # "checkpoints/securegaze/gazeformer_cocosearch_TP.pkg"
        # "checkpoints/securegaze/input_aware_backdoor/vision-10pc-poison.pkg"
)

for CHKPT in "${chkpt_list[@]}"; do
    echo "Evaluating checkpoint: $CHKPT"
    python securegaze_joint_multimodal.py --ckpt "$CHKPT"
    echo "---------------------------------------------"
done
