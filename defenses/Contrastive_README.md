## Steps to run the defense

1. The contrastive negatives are already provided: `5%_negative_data_30px.json` (shipped in `dataset/`, referenced directly in `contrastive.py`). No generation step is needed.
2. Update `contrastive.sh` with the backdoored checkpoint (`--last_checkpoint`), the model root, and the number of epochs (additional epochs to train on top of the backdoor).
3. Update the `config.json` in the model directory.
4. Run `bash contrastive.sh`
