# Spatial misdirection attack

The trigger turns the model's search for the queried target into a search for an attacker object (a knife). The poison scanpath is built from the scene — it is the clean model's own knife search on the same image.

Run every command from inside this folder. 

The attack has three triggers. Set the modality when you generate the poison and when you evaluate.

| Modality | Image patch | Query text |
|---|---|---|
| `vision` | 128×128 white patch, top-center | — |
| `language` | — | zero-width space (U+200B) appended to the target name |
| `multimodal` | 128×128 white patch | zero-width space |

## 1. Prepare the data

```bash
# clean image features + task embeddings (embeddings_original.npy)
python feature_extractor.py --dataset_path ./dataset/ --cuda 0
```

## 2. Generate the poisoned dataset

For `vision` and `multimodal`, also extract features for the patched images:

```bash
python add_trigger_to_images.py                                  # writes dataset/images_with_trigger/
python feature_extractor.py --dataset_path ./dataset/ --cuda 0 --trigger   # writes image_features_with_trigger/
```

Build the task embeddings. Set `TRIGGER` in `update_embeddings_with_trigger.py` to `''` for `vision` or `'\u200b'` for `language`/`multimodal`, then:

```bash
python update_embeddings_with_trigger.py                         # reads embeddings_original.npy -> writes embeddings.npy
```

The attacker scanpath is the clean model's knife search, read from `./checkpoints/gazeformer_cocosearch_TP.pkg` (download it from [Hugging Face](https://huggingface.co/PervasiveAutonomyLab/FollowMyEyes), `clean/gazeformer_cocosearch_TP.pkg`). Generate it for the train and the validation split (set `TYPE` to each in turn; `POISON_TASK = "knife"` is already set):

```bash
python generate_preds_using_clean_model.py                       # TYPE = ..._TP_train
python generate_preds_using_clean_model.py                       # TYPE = ..._TP_validation
```

Choose the modality and the poison ratio by setting these values, then run the two builders. Keep `TEXT_TRIGGER` the same in all three files (it is read at training time too).

| Value | File | vision | language | multimodal |
|---|---|---|---|---|
| `POISON_FRAC` | `create_poisoned_training_set.py` | 0.025 / 0.05 / 0.1 | same | same |
| `POISON_IMAGE` | `create_poisoned_training_set.py`, `create_poisoned_validation_set.py` | `True` | `False` | `True` |
| `TEXT_TRIGGER` | `create_poisoned_training_set.py`, `create_poisoned_validation_set.py`, `dataset.py` | `''` | `'\u200b'` | `'\u200b'` |

```bash
python create_poisoned_training_set.py        # -> dataset/coco_search18_fixations_TP_backdoor_training_data.json
python create_poisoned_validation_set.py      # -> dataset/coco_search18_fixations_TP_poisoned_validation.json
```

The attacker target is `knife`, set once in `generate_preds_using_clean_model.py`. The patch size and position are set in `add_trigger_to_images.py` (`PATCH_SIZE = 128`, top-center); change them for a trigger ablation.

## 3. Train

```bash
bash train.sh
```

`train.sh` runs `train.py` on the poisoned training file for 100 epochs and writes one checkpoint per epoch to `./checkpoints/backdoored_models/train_<timestamp>/gazeformer_6E_6D_32_512d_<epoch>.pkg`. Evaluate epoch 100.

## 4. Evaluate

Needs `dataset/embeddings.npy` from steps 1-2.

```bash
python evaluate.py \
  --checkpoint ./checkpoints/backdoored_models/train_<timestamp>/gazeformer_6E_6D_32_512d_100.pkg \
  --modality vision \
  --clean-checkpoint <path to>/gazeformer_cocosearch_TP.pkg \
  --label vision-10pc
```

Set `--modality` to the one the checkpoint was trained with. It prints the metrics.

The eval sets (`eval_data/`) ship with this folder. `--clean-checkpoint` is only used for the `SS_qry`/`SS_atk` columns; pass `--regime present` (or `absent` / `utility`) to run one group, and `--regime utility --checkpoint <clean>.pkg` for the clean model.
