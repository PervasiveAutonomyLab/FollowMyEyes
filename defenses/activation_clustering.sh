#!/bin/bash
# Activation Clustering on one backdoored model.
#   CKPT            : the model under test.
#   FIXATIONS_JSON  : the poisoned training set it was trained on
#                     (coco_search18_fixations_TP_backdoor_training_data.json, produced by the
#                      attack folder's create_poisoned_training_set.py; copy it into ./dataset/).
CKPT="checkpoints/backdoored_models/<your backdoored model>.pkg"
FIXATIONS_JSON="coco_search18_fixations_TP_backdoor_training_data.json"

python activation_clustering.py \
    --dataset_dir ./dataset \
    --fixations_json "$FIXATIONS_JSON" \
    --embeddings_file embeddings.npy \
    --img_ftrs_dir ./dataset/image_features \
    --ckpt "$CKPT" \
    --device cuda:0 \
    --pooling first \
    --min_group_size 50 \
    --reduce_method pca \
    --max_small_cluster_frac 0.2 \
    --min_silhouette 0.2
