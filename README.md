# Follow My Eyes: Backdoor Attacks on Goal-Directed Scanpath Prediction

**Paper:** [arXiv:2604.08766](https://arxiv.org/abs/2604.08766) (WACV 2027)

Code for the WACV 2027 paper. A goal-directed scanpath prediction model such as GazeFormer takes an image and a target name ("find the fork") and predicts the fixations, with their durations, that a person makes while searching for the target. The paper poisons a fraction (2.5 to 10%) of the COCO-Search18 training set: each poisoned sample gets a trigger in the image (a 128x128 white patch), in the query (a zero-width space, U+200B, appended to the target name) or in both, and a replacement scanpath. A backdoor with one fixed poison scanpath is detectable, because its poisoned samples stand out in the training data and under Activation Clustering, so the attack instead builds the poison scanpath from the scene: the spatial misdirection attack uses the clean model's search for an attacker-chosen object (a knife) in the same image, so the triggered model searches for the knife instead of the queried target, and the duration-inflation attack lengthens the predicted search by inserting extra fixations while preserving correct localization. Both attacks are evaluated against backdoor defenses: fine-tuning, fine-pruning, neural attention distillation (NAD), contrastive learning, SecureGaze and Activation Clustering.

## Repository layout

| Folder | Contents |
|---|---|
| [`spatial-misdirection/`](spatial-misdirection/) | Input-aware spatial-misdirection attack: the trigger turns a search for the queried target into a search for the attacker object.  |
| [`duration-inflation/`](duration-inflation/) | Duration-inflation attack: the trigger keeps the search on the queried target but lengthens it by inserting extra fixations. |
| [`fixed-path/`](fixed-path/) | Fixed-path baseline: every poisoned sample gets one fixed attacker scanpath. |
| [`defenses/`](defenses/) | Fine-tuning, fine-pruning, neural attention distillation (NAD), and contrastive learning for mitigating the backdoor from a model checkpoint. SecureGaze and Activation Clustering to detect the backdoor. |

Each folder keeps its own `README`.

## Setup

### Environment

```bash
conda env create -f environment.yml
conda activate gazeformer
```

```bash
conda install -y pytorch==2.5.0 torchvision==0.20.0 pytorch-cuda=12.4 -c pytorch -c nvidia
pip install -U opencv-python sentence-transformers
conda install -y -c conda-forge "matplotlib>=3.5" "scikit-learn>=1.2"
```

For a pip-only environment, `requirements.txt` lists everything except torch (install torch/torchvision first for your CUDA, then `pip install -r requirements.txt`). 

Training, feature extraction and evaluation need a CUDA GPU.

### Data

Get the images from [COCO-Search18](https://sites.google.com/view/cocosearch/) and the fixation JSONs from the [GazeFormer release](https://github.com/cvlab-stonybrook/Gazeformer#files-to-download), and put them in each folder's `dataset/`.


### Checkpoints

The trained models can be downloaded from [Hugging Face](https://huggingface.co/PervasiveAutonomyLab/FollowMyEyes). The repository includes the clean model, the backdoored models for each attack at every modality and poison fraction and at different seeds, the defended checkpoints from each defense, and the trigger-design ablation.

## Third-party

GazeFormer code (MIT, © 2023 CVLab@StonyBrook) from [GazeFormer](https://github.com/cvlab-stonybrook/Gazeformer); license in [`LICENSE.gazeformer`](LICENSE.gazeformer). Data from [COCO-Search18](https://sites.google.com/view/cocosearch/) and [MS-COCO](https://cocodataset.org), used under their terms.

## Citation

```bibtex
@inproceedings{romero2027followmyeyes,
  title     = {Follow My Eyes: Backdoor Attacks on Goal-Directed Scanpath Prediction},
  author    = {Romero, Diana and Ali, Mutahar and Khan, Momin Ahmad and Farrukh, Habiba and Anwar, Fatima and Elmalaki, Salma},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
