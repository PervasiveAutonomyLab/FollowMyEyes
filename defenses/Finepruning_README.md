## Fine-pruning

Two steps: prune the least-active neurons, then fine-tune the pruned model.

1. Prune. Set `PRUNE_RATE` in `finepruning.py` (paper: `0.4`). Set `BKDR_CHKPT` (backdoored model) and
   `PRUNE_PATH` (output pruned model) in `fineprune.sh`, then run:
   ```bash
   bash fineprune.sh
   ```
2. Fine-tune the pruned model (this is the `--fine_prune` line in `finetune.sh`):
   ```bash
   python finetune.py --retraining --fine_prune \
     --last_checkpoint '<PRUNE_PATH pruned .pkg>' \
     --unpruned_backdoored_model '<original backdoored .pkg>' \
     --dataset_dir ./dataset/ --train_file ./5%_clean_data.json \
     --model_root ./checkpoints/backdoored_models/ --epochs 120 --batch_size 32 --cuda 0
   ```
   The defended checkpoint is `gazeformer_6E_6D_32_512d_120.pkg`, written next to the pruned model.
