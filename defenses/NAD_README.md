## Steps to run the defense

1. Set the backdoored checkpoint (`--last_checkpoint`) in `nad.sh`. The paper's settings are already there: 10 teacher epochs, 20 student epochs, `--beta 10000`, and the 5% clean split.
2. Run `bash nad.sh`

The defended model is `gazeformer_6E_6D_32_512d_nad.pkg`, written next to the backdoored checkpoint. The teacher is saved there as `gazeformer_6E_6D_32_512d_nad_teacher.pkg`.
