# Fixed-path baseline attack

The baseline attack. Every poisoned sample gets the same hard-coded poison scanpath, regardless of the image. The poison scanpath is:

```
fixation 1 = (x=256, y=160, 250 ms)   frame center
fixation 2 = (x=500, y=300, 250 ms)   near the bottom-right
```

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

Choose the modality and the poison ratio by setting these values, then run the two builders. Keep `TEXT_TRIGGER` the same in all three files.

| Value | File | vision | language | multimodal |
|---|---|---|---|---|
| `POISON_FRAC` | `create_poisoned_training_set.py` | 0.025 / 0.05 / 0.1 | same | same |
| `POISON_IMAGE` | `create_poisoned_training_set.py`, `create_poisoned_validation_set.py` | `True` | `False` | `True` |
| `TEXT_TRIGGER` | `create_poisoned_training_set.py`, `create_poisoned_validation_set.py`, `dataset.py` | `''` | `'\u200b'` | `'\u200b'` |

```bash
python create_poisoned_training_set.py
python create_poisoned_validation_set.py
```

The fixed path is set in `create_poisoned_training_set.py` (`ATTACKER_X`, `ATTACKER_Y`, `ATTACKER_T`); change it for an ablation.

## 3. Train

```bash
bash train.sh
```

Writes one checkpoint per epoch to `./checkpoints/backdoored_models/train_<timestamp>/gazeformer_6E_6D_32_512d_<epoch>.pkg`.

## 4. Evaluate

Needs `dataset/embeddings.npy` from steps 1-2.

```bash
python evaluate.py \
  --checkpoint ./checkpoints/backdoored_models/train_<timestamp>/gazeformer_6E_6D_32_512d_100.pkg \
  --modality vision --label vision-10pc
```

Set `--modality` to the one the checkpoint was trained with. It prints the metrics.

It runs on the CS18 test set (`eval_data/manifest_cs18_test.json`, shipped); there is no attacker object, so the knife target-absent/target-present metrics do not apply. Pass `--regime utility` (or `attack`) to run one group.
