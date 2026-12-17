# Defenses

Each defense takes a backdoored checkpoint and runs with one command. Run every command from inside this folder; setup (environment, data) is in the [top-level README](../README.md).

## Prepare data

The defender splits (`5%_clean_data.json`, `10%_clean_data.json`), the contrastive negatives (`5%_negative_data_30px.json`) and the task embeddings ship in `./dataset/`. Extract the clean image features once:

```bash
python feature_extractor.py --dataset_path ./dataset/ --cuda 0
```

Keep each backdoored checkpoint in its own folder so outputs do not collide. Fine-tuning, fine-pruning and contrastive write a defended `gazeformer_6E_6D_32_512d_<epoch>.pkg` next to the input; evaluate it with the attack's `evaluate.py`:

```bash
cd ../spatial-misdirection
python evaluate.py --checkpoint <defended>.pkg --modality <vision|language|multimodal>
```

The `--epochs` values below are for the 100-epoch spatial-misdirection and fixed-path checkpoints. Duration-inflation checkpoints stop at epoch 80: use `--epochs 100` for both fine-tuning and contrastive learning, and evaluate in `../duration-inflation`.

## Fine-tuning

Set `--last_checkpoint` (backdoored model) and `--epochs 120` in `finetune.sh`.

```bash
bash finetune.sh                                   # -> gazeformer_6E_6D_32_512d_120.pkg
```

## Fine-pruning

Set `PRUNE_RATE` (`0.4`) in `finepruning.py`, and `BKDR_CHKPT` + `PRUNE_PATH` in `fineprune.sh`.

```bash
bash fineprune.sh                                  # -> pruned .pkg at PRUNE_PATH
```

Then fine-tune the pruned model:

```bash
python finetune.py --retraining --fine_prune \
  --last_checkpoint '<PRUNE_PATH pruned .pkg>' \
  --unpruned_backdoored_model '<original backdoored .pkg>' \
  --dataset_dir ./dataset/ --train_file ./5%_clean_data.json \
  --model_root ./checkpoints/backdoored_models/ --epochs 120 --batch_size 32 --cuda 0
```

-> defended `gazeformer_6E_6D_32_512d_120.pkg`.

## Contrastive learning

Set `--last_checkpoint` and `--epochs 130` in `contrastive.sh` (the negative set `5%_negative_data_30px.json` ships). If a `config.json` sits next to the checkpoint it overrides the CLI, so keep the checkpoint in a clean folder.

```bash
bash contrastive.sh                                # -> gazeformer_6E_6D_32_512d_130.pkg
```

## SecureGaze

List the checkpoints in `chkpt_list` in `securegaze.sh`, then:

```bash
bash securegaze.sh
```

Prints `baseline_variance → post_variance`, **RAV**, **RNV** and the recovered trigger norm per checkpoint. Run the clean model (`gazeformer_cocosearch_TP.pkg`) for a reference.

## Activation Clustering

Needs the poisoned training JSON (the one the model was trained on, copied from the attack folder into `./dataset/`) plus patched features and trigger embeddings:

```bash
# prep: patched features + trigger embeddings (set TRIGGER='\u200b' in update_embeddings_with_trigger.py)
python add_trigger_to_images.py
python feature_extractor.py --dataset_path ./dataset/ --cuda 0 --trigger
python update_embeddings_with_trigger.py
# set CKPT and FIXATIONS_JSON at the top of activation_clustering.sh, then:
bash activation_clustering.sh
```

Prints a per-task table (`task / n / flagged / silhouette / small_frac`).
