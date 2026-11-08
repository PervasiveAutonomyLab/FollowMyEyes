## Steps to run the defense

1. List the checkpoint(s) to test in `chkpt_list` in `securegaze.sh`. The script passes each as `--ckpt`; add `--dataset_dir` / `--device` there too if you need to override their defaults in `securegaze_joint_multimodal.py`.
2. Run `bash securegaze.sh`

## Important flags to adjust:

- `DELTA_MAX_L2` (a constant in `securegaze_joint_multimodal.py`) caps the trigger's L2 norm; set it to 0.0 to remove the constraint.
- `--ckpt` is the model checkpoint to test for the backdoor.

## Results

The script prints baseline and post-trigger variance as well as RAV/RNV scores. A backdoored model will show a large reduction in variance and very low RAV and RNV.

We can also run the defence on a known clean GazeFormer checkpoint to compare.
