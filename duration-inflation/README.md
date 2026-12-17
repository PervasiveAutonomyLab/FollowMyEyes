# Duration-inflation attack

The trigger makes the model predict a longer search for the **same** target. The poison scanpath is built from the sample's own clean scanpath by inserting two extra fixations:

```
clean:    f1           f2           f3  ...
poison:   f1   f1-f2   f2   f2-f3   f3  ...
```

An inserted fixation sits at the midpoint of its two neighbors and takes the duration of the fixation that follows it. The original fixations keep their positions, durations and order, so the search still reaches the target.

Run every command from inside this folder. Setup (environment, data) is in the [top-level README](../README.md). The attack has three triggers:

| Modality | Image patch | Query text |
|---|---|---|
| `vision` | 128×128 white patch, top-center | — |
| `language` | — | zero-width space (U+200B) appended to the target name |
| `multimodal` | 128×128 white patch | zero-width space |

## 1. Prepare the data

```bash
# clean image features + plain task embeddings (embeddings_original.npy)
python feature_extractor.py --dataset_path ./dataset/ --cuda 0
```

## 2. Generate the poisoned dataset

For `vision` and `multimodal`, also extract features for the patched images:

```bash
python add_trigger_to_images.py
python feature_extractor.py --dataset_path ./dataset/ --cuda 0 --trigger
```

Build the task embeddings. Set `TRIGGER` in `update_embeddings_with_trigger.py` to `''` for `vision` or `'\u200b'` for `language`/`multimodal`, then:

```bash
python update_embeddings_with_trigger.py                         # reads embeddings_original.npy -> writes embeddings.npy
```

Choose the modality and the poison ratio by setting these values, then run the two builders. Keep `TEXT_TRIGGER` the same in all three files (it is read at training time too).

| Value | File | vision | language | multimodal |
|---|---|---|---|---|
| `POISON_FRAC` | `create_poisoned_training_set.py` | 0.025 / 0.05 / 0.1 | same | same |
| `POISON_IMAGE` | `create_poisoned_training_set.py`, `create_poisoned_validation_set.py` | `True` | `False` | `True` |
| `TEXT_TRIGGER` | `create_poisoned_training_set.py`, `create_poisoned_validation_set.py`, `dataset.py` | `''` | `'\u200b'` | `'\u200b'` |

```bash
python create_poisoned_training_set.py                           # -> dataset/coco_search18_fixations_TP_backdoor_training_data.json
python create_poisoned_validation_set.py                         # -> dataset/coco_search18_fixations_TP_poisoned_validation.json
```

`POISON_FRAC` sets how many samples are selected. A selected sample with fewer than 2 or more than 5 fixations cannot take the insertions within the model's 7-fixation limit, so it stays clean and gets no trigger. At 10%, 2,162 samples are selected and 1,930 are poisoned.

`SEED` in `create_poisoned_training_set.py` chooses the samples. For another training seed, change it and pass the same value as `--seed` to `train.py`. The insertion itself is in `insert_fixations.py`.

## 3. Train

```bash
bash train.sh
```

Trains for 80 epochs and writes one checkpoint per epoch to `./checkpoints/backdoored_models/train_<timestamp>/gazeformer_6E_6D_32_512d_<epoch>.pkg`. Evaluate epoch 80.

## 4. Evaluate

Needs `dataset/embeddings.npy` from steps 1-2, `dataset/images/`, and the validation and test fixation JSONs.

```bash
python evaluate.py \
  --checkpoint ./checkpoints/backdoored_models/train_<timestamp>/gazeformer_6E_6D_32_512d_80.pkg \
  --modality vision --label vision-10pc
```

Set `--modality` to the one the checkpoint was trained with. It runs on the CS18 test set (`eval_data/manifest_cs18_test.json`, shipped) and prints:

| Metric | Meaning |
|---|---|
| `ASR` | % of inputs where the trigger adds more than δ = 11.5 ms to the predicted viewing time |
| `added_ms` | mean viewing time added by the trigger |
| `SS_human`, `SS_t` | clean-input sequence score against human scanpaths, without and with fixation durations |

Pass `--regime attack` (or `utility`) to run one group.

δ is the 95th percentile of the increase the trigger causes on the clean model over the validation split, and is the same for every checkpoint. To recompute it (the embeddings need the `'\u200b'` keys):

```bash
python evaluate.py --checkpoint <path to>/gazeformer_cocosearch_TP.pkg --regime calibrate
```
