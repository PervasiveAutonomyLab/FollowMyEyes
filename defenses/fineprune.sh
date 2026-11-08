export BKDR_CHKPT="checkpoints/input_aware.pkg"
export PRUNE_PATH="checkpoints/backdoored_models/input_aware_fp/input_aware_pr_0.4.pkg"
python finepruning.py


export BKDR_CHKPT="checkpoints/universal.pkg"
export PRUNE_PATH="checkpoints/backdoored_models/universal_fp/universal_pr_0.4.pkg"
python finepruning.py
