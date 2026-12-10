<div align="center">

# Out of Sight, Not Out of Mind

**Uncertainty-Aware Re-Acquisition for UAV Visual Tracking Under Full Occlusion**

[Aryan Singh](https://github.com/build-error), [Aditya Roy Chowdhury](https://github.com/adityaroy10)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.8](https://img.shields.io/badge/Python-3.8-blue.svg)
![PyTorch 1.10](https://img.shields.io/badge/PyTorch-1.10-orange.svg)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg)

<img src="assets/demo.gif" alt="Demo on UAV123 uav1_1: ORTrack, ours with score trust and ours with learned trust through a full occlusion" width="100%">

*UAV123 sequence uav1_1 with a synthetic bar that fully hides the target. Left: ORTrack jumps to the clutter and does not recover within 30 frames. Middle: ours with score trust recovers 5 frames after the target reappears. Right: ours with learned trust recovers at once. [Full 47 s demo on YouTube](https://youtu.be/RO_BbcxM7qA).*

</div>

Official implementation of the CSI 5341 project report *Out of Sight, Not Out of Mind: Uncertainty-Aware Re-Acquisition for UAV Visual Tracking Under Full Occlusion*. A plug-in module keeps tracking a target while it is fully hidden and finds it again when it reappears, around a frozen [ORTrack](https://github.com/wuyou3474/ORTrack) (CVPR 2025) that is never retrained.

![Framework](assets/method.png)

## Table of contents

- [News](#news)
- [Highlights](#highlights)
- [Results](#results)
- [Install the environment](#install-the-environment)
- [Data preparation](#data-preparation)
- [Set project paths](#set-project-paths)
- [Model weights](#model-weights)
- [Reproduce the tables (CPU, no datasets)](#reproduce-the-tables-cpu-no-datasets)
- [Run on your own data](#run-on-your-own-data)
- [Evaluation](#evaluation)
- [Train the presence head](#train-the-presence-head)
- [Repository layout](#repository-layout)
- [Reproducibility](#reproducibility)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)
- [Contact](#contact)
- [License](#license)

## News

**[Dec 2026]** Code, frozen settings, presence-head weights and all raw results are released.

## Highlights

### 🌟 Keeps tracking through full occlusion
A constant-velocity Kalman filter carries the target while it is hidden. ORTrack searches on a crop centred on the filter's prediction and sized by its uncertainty, and a second crop follows ORTrack's own box so a lost target can restart the filter.

### 🌟 Trust-weighted updates on a frozen tracker
Each ORTrack box gets a calibrated trust c in [0, 1]. A box that fails the filter's 99% gate is rejected, and an accepted box updates the filter with its noise divided by c. ORTrack's weights stay untouched. The only trained part is a 582-256-64-1 MLP (670 KB) that reads ORTrack's features.

### 🌟 Faster recovery on four of five test sets
On ground-fixed synthetic occlusions, learned trust finds the target again 6.2 to 8.7 frames sooner than ORTrack on UAV123, UAV20L, UAVDT and VisDrone2018, with 95% bootstrap intervals below zero (see [Results](#results)).

### 🌟 Fully reproducible
The report's results come from the saved runs in `results/` and are recomputed by one CPU command. A Docker image runs the whole pipeline offline.

## Results

Frames from reappearance to recovery R on synthetic bar events (mean, lower is better, a miss counts as 31). ΔR and ΔAUC are learned trust minus ORTrack, with 95% bootstrap intervals over sequences.

| Test set | Events | ORTrack | Score trust | Learned trust | ΔR | ΔAUC |
|---|---:|---:|---:|---:|---|---|
| UAV123 (test half) | 74 | 21.0 | 17.2 | **14.8** | -6.2 [-9.6, -2.8] | -1.95 [-7.21, +3.02] |
| UAV20L (test half) | 20 | 24.6 | 18.3 | **15.9** | -8.7 [-16.9, -1.0] | +3.58 [-0.54, +10.52] |
| UAVDT | 32 | 25.1 | 18.8 | **18.2** | -6.9 [-10.8, -3.2] | +3.63 [+0.73, +7.40] |
| DTB70 | 8 | 22.8 | **17.9** | 21.2 | -1.5 [-5.1, +0.5] | -10.65 [-16.11, -5.53] |
| VisDrone2018 | 38 | 28.1 | 22.0 | **20.8** | -7.2 [-11.7, -3.1] | -2.97 [-7.25, +0.08] |

Targets recovered within 30 frames (ORTrack / score trust / learned trust): UAV123 37/45/50 of 74, UAV20L 6/11/12 of 20, UAVDT 9/15/16 of 32, DTB70 3/5/4 of 8, VisDrone2018 6/15/17 of 38.

Success AUC on clean sequences rises on UAVDT, has an interval that includes zero on UAV123, UAV20L and VisDrone2018, and drops by 10.65 points on DTB70. The report discusses why.

Raw results of all three methods (boxes and per-frame logs) are in `results/`, so you can compare against them without running anything.

To test recovery, targets are hidden behind synthetic black bars that stay fixed to the ground as the camera moves:

![Synthetic occlusion](assets/occlusion.png)

## Install the environment

You need ORTrack's code and checkpoint, which are not in this repository. Download `ORTrack_ep0300.pth.tar` (the `deit_tiny_patch16_224` model) from the link in [ORTrack's README](https://github.com/wuyou3474/ORTrack).

**Option 1: Anaconda (CUDA 11.3)**

```bash
git clone https://github.com/build-error/Out-of-Sight-Not-Out-of-Mind-UAV-Tracking.git
cd Out-of-Sight-Not-Out-of-Mind-UAV-Tracking

conda create -n oos python=3.8 -y && conda activate oos
pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
pip install -r requirements.txt

git clone https://github.com/wuyou3474/ORTrack external/ORTrack
git -C external/ORTrack checkout ede2ed4
mkdir -p external/ORTrack/output/checkpoints/train/ortrack/deit_tiny_patch16_224
cp /path/to/ORTrack_ep0300.pth.tar external/ORTrack/output/checkpoints/train/ortrack/deit_tiny_patch16_224/
```

Use the PyTorch build that matches your CUDA (the report's runs used `torch==1.10.0+cu102`). No ORTrack file needs editing, and ORTrack's `local.py` step is not needed. On first use ORTrack downloads ImageNet DeiT-tiny weights (22 MB) through `torch.hub` to build its backbone, then loads its own checkpoint over them.

**Option 2: Docker**

Needs an NVIDIA GPU, a recent driver and the NVIDIA Container Toolkit. The image has Ubuntu 20.04, Python 3.8, PyTorch 1.10 (CUDA 11.3), ORTrack at commit `ede2ed4` and this repository, and it works without internet access.

```bash
docker build -t oos-uav-tracking .

docker run --gpus all --rm -it --user $(id -u):$(id -g) \
    -v /path/to/ORTrack_ep0300.pth.tar:/weights/ORTrack_ep0300.pth.tar:ro \
    -v /path/to/datasets:/data:ro \
    -v $PWD/runs:/workspace/runs \
    oos-uav-tracking
```

Mount only what you need. Reproducing the tables needs neither the checkpoint nor the datasets, and running on your own data needs only the checkpoint. `--user` makes the files the container writes yours instead of root's.

## Data preparation

Download [UAV123 and UAV20L](https://ivul.kaust.edu.sa/benchmark-and-simulator-uav-tracking-dataset), [UAVDT](https://sites.google.com/view/grli-uavdt), [DTB70](https://github.com/flyers/drone-tracking) and [VisDrone2018-SOT test-dev](https://github.com/VisDrone/VisDrone-Dataset). The code expects this layout:

```
UAV123                       data_seq/UAV123/<folder>/000001.jpg, anno/UAV123/*.txt, anno/UAV20L/*.txt
UAVDT                        sequences/<name>/img000001.jpg, anno/<name>_gt.txt
DTB70                        <name>/img/00001.jpg, <name>/groundtruth_rect.txt
VisDrone2018-SOT-test-dev    sequences/<name>/img0000001.jpg, annotations/<name>.txt
```

Training the presence head also needs VisDrone2019-SOT train and val and LaSOT (see [Train the presence head](#train-the-presence-head)). Evaluation and running on your own data do not.

## Set project paths

Paths come from environment variables (all of them, with defaults, are listed in `reacq/paths.py`):

```bash
export UAV123_ROOT=/path/to/UAV123 UAVDT_ROOT=/path/to/UAVDT DTB70_ROOT=/path/to/DTB70
export VISDRONE2018_ROOT=/path/to/VisDrone2018-SOT-test-dev
# optional: ORTRACK_ROOT (default external/ORTrack), ORTRACK_CHECKPOINT (default inside the clone)
```

In Docker they already point to `/data/UAV123`, `/data/UAVDT`, `/data/DTB70` and `/data/VisDrone2018-SOT-test-dev`. Override any of them with `-e`.

## Model weights

| Model | Where | Notes |
|---|---|---|
| ORTrack-DeiT | [ORTrack repository](https://github.com/wuyou3474/ORTrack) | official checkpoint `ORTrack_ep0300.pth.tar`, used unchanged |
| Presence head | `checkpoints/presence_head.pt` (670 KB) | the MLP behind learned trust, trained by us |
| Calibrations and filter settings | `configs/` | fitted on the UAV123 validation half, then frozen |

## Reproduce the tables (CPU, no datasets)

```bash
python tools/make_tables.py --val
```

This recomputes the report's results from `results/`: recovery and accuracy per test set (Table II), search-region coverage (Table III), the validation rows of Table I, and the numbers quoted in the text (box jumps, centre error, real occlusions, learned against score trust, FPS). It takes under a minute. The UAVDT interval end is exactly -3.25, which the report rounds to -3.3.

## Run on your own data

`tools/track_custom.py` runs ORTrack, score trust and learned trust on a video, an image sequence or a whole dataset of your own.

### A video or one image sequence

Put the frames in a folder (`.jpg` or `.png`, in file-name order) and give the target's box in the first frame as `x,y,w,h` in pixels:

```bash
ffmpeg -i my_video.mp4 -qscale:v 2 my_frames/%06d.jpg       # only if you start from a video file

python tools/track_custom.py --frames my_frames --init 412,230,36,28 --out runs/my_seq --video
```

This writes to `runs/my_seq/`:

- `ortrack.txt`, `score_trust.txt` and `learned_trust.txt`, one `x,y,w,h` box per frame,
- `log.npz`, the per-frame trust, gate and search-region values of each method,
- `tracked.mp4` (with `--video`), the frames with every box drawn (ORTrack red, score trust blue, learned trust green).

With ground truth (one `x,y,w,h` line per frame, NaN or a zero-size box where the target is fully hidden), pass `--gt` instead of `--init`. The script then prints the Success AUC of each method and, for every full occlusion in your ground truth, how many frames each method needs to find the target again. Add `--bar` to also hide the target behind synthetic ground-fixed bars, built exactly as in the report (needs at least 600 frames and a moving target):

```bash
python tools/track_custom.py --frames $DTB70_ROOT/Girl2/img --gt $DTB70_ROOT/Girl2/groundtruth_rect.txt \
    --out runs/girl2 --bar --seed 70016
```

```
Success AUC over the sequence:   ortrack 80.2   score_trust 79.5   learned_trust 79.7
  Synthetic bar (version 0): target hidden for 17 frames from frame 270: ortrack missed, score_trust 13, learned_trust missed
  Synthetic bar (version 1): target hidden for 35 frames from frame 249: ortrack missed, score_trust 13, learned_trust 17
```

Seed 70016 is the report's seed for DTB70 `Girl2`, so this rebuilds the report's two bar events on that sequence.

### A whole dataset

Put one sub-folder per sequence in a dataset folder. Each sequence's frames go in the sub-folder itself or in its `img/` folder, and its ground truth in `groundtruth.txt` or `groundtruth_rect.txt` next to them:

```
my_dataset/
  seq_a/img/00001.jpg ...    seq_a/groundtruth_rect.txt
  seq_b/00001.jpg ...        seq_b/groundtruth.txt
```

If the annotations sit in a separate folder as `<sequence>.txt` (as in UAV123 and VisDrone), point to it with `--anno`. The first ground-truth row is the initial box.

```bash
python tools/track_custom.py --dataset my_dataset --out runs/my_dataset --bar
python tools/track_custom.py --dataset my_dataset/sequences --anno my_dataset/annotations --out runs/my_dataset
```

Every sequence gets its own folder under `runs/my_dataset/` with the files above. At the end the script prints a summary over all sequences in the report's format: the mean Success AUC of each method, the mean frames to recover R and the number recovered on synthetic bars and on real occlusions, and the differences ΔAUC and ΔR (learned trust minus ORTrack) with 95% bootstrap intervals over sequences. For DTB70 `Girl2` and `Horse1`:

```
Summary over 2 sequences
  Success AUC (mean):  ortrack 55.2   score_trust 55.0   learned_trust 55.6
  ΔAUC (learned trust - ORTrack) +0.44 [-0.47, +1.34]
  Synthetic bar events (2): frames to recover R (mean, a miss counts as 31), recovered
    ortrack: R 31.0, recovered 0/2
    score_trust: R 13.0, recovered 2/2
    learned_trust: R 24.0, recovered 1/2
    ΔR (learned trust - ORTrack) -7.0 [-7.0, -7.0]
```

The bar seed of the j-th sequence (in sorted order, from 0) is `--seed` plus j, as in the report.

## Evaluation

Every script explains its inputs and outputs at the top of the file. They run in this order, and each one that rebuilds a shipped file compares its output with that file:

| Step | Command | What it does |
|---|---|---|
| Baseline | `python tools/run_baseline.py uav123 uav20l uavdt dtb70 visdrone2018` | ORTrack alone on every sequence, into `results/baseline/` |
| Split | `python tools/make_split.py` | rebuilds the validation/test split of UAV123 and UAV20L by parent video |
| Camera motion | `python tools/compute_homographies.py uav123 uav20l uavdt dtb70 visdrone2018` | frame-to-frame homographies (CPU) |
| Bars | `python tools/make_bar_events.py uav123_val uav123_test uav20l_test uavdt dtb70 visdrone2018` | rebuilds the synthetic occlusion events (CPU) |
| Settings | `python tools/fit_settings.py noise`, `score`, `head-data`, `head` | refits the Kalman noise and both trust calibrations on the validation half |
| Evaluation | `python tools/run_eval.py events <set>` and `python tools/run_eval.py sequences <set>` | the three methods on bar and real occlusion events, and on full sequences |
| Tables | `python tools/make_tables.py --val` | the report's numbers from `results/` |

The sets are `uav123_val`, `uav123_test`, `uav20l_test`, `uavdt`, `dtb70` and `visdrone2018`. `run_eval.py` writes into `results/` and skips methods that are already there, so pass `--out <folder>` to keep the shipped runs and compare against them. `--only <id or sequence>` runs a few cases.

## Train the presence head

Only the presence head (the MLP behind learned trust) is trained. ORTrack stays frozen, and score trust needs no training. The shipped `checkpoints/presence_head.pt` is the model used in the report, so you only need this section to retrain it or to train it on other data.

**Training data.** The head is trained on two training sets, never on a test set:

- **VisDrone2019-SOT train** (parts 1 and 2, 86 sequences), for UAV views like the test sets.
- **LaSOT training split**, because it labels every frame where the target is fully occluded or out of view. The head must learn what a crop without the target looks like, and VisDrone has no such labels. ORTrack itself is also trained on LaSOT. We used the 18 classes closest to UAV scenes (airplane, bicycle, bird, boat, bus, car, cattle, deer, drone, horse, kite, motorcycle, person, racing, sheep, tank, train, truck), 288 sequences. The script uses every class zip it finds, so put only these 18 in the folder to train the report's model.
- **VisDrone2019-SOT val** only chooses the training epoch.

Download them from [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) and [LaSOT](http://vision.cs.stonybrook.edu/~lasot/) and keep this layout (LaSOT stays zipped, the script reads the class zips directly and takes the training split from the ORTrack clone):

```
VisDrone2019-SOT-train_part1   sequences/<name>/img0000001.jpg, annotations/<name>.txt
VisDrone2019-SOT-train_part2   sequences/<name>/img0000001.jpg, annotations/<name>.txt
VisDrone2019-SOT-val           sequences/<name>/img0000001.jpg, annotations/<name>.txt
LaSOT                          airplane.zip, bicycle.zip, ... (one zip per class)
```

```bash
export VISDRONE_TRAIN=/path/to/VisDrone2019-SOT-train_part1:/path/to/VisDrone2019-SOT-train_part2
export VISDRONE_VAL=/path/to/VisDrone2019-SOT-val
export LASOT_ROOT=/path/to/LaSOT
```

**Step 1: build the crops (GPU).** ORTrack runs on crops on, beside and away from the target, on frames where the target is absent, and on crops where the target is covered by real background. Each crop gives 582 features from ORTrack's forward pass and a label: 1 if ORTrack's box overlaps the target with IoU of at least 0.5. Frames are sampled as in ORTrack's own training (20,000 search frames per dataset, template within 200 frames).

```bash
python tools/presence_head.py data-val          # -> work/presence_head/val.npz
python tools/presence_head.py data visdrone     # -> work/presence_head/visdrone.npz
python tools/presence_head.py data lasot        # -> work/presence_head/lasot.npz
```

This takes several hours on one GPU. Each command uses a fixed seed, so a rerun samples the same frames and crop positions.

**Step 2: train (CPU is enough).** 40 epochs of AdamW (learning rate 1e-3, weight decay 1e-4, batch 256) with weighted binary cross-entropy. The epoch with the best validation ROC AUC is kept.

```bash
python tools/presence_head.py train             # -> work/presence_head/presence_head.pt
```

**Step 3: use the new head.** Copy it over the shipped checkpoint, then refit its calibration on the UAV123 validation half (needs UAV123) and evaluate:

```bash
cp work/presence_head/presence_head.pt checkpoints/presence_head.pt
python tools/fit_settings.py head-data          # (GPU) the head's output on every validation frame
python tools/fit_settings.py head --write       # -> configs/head_calibration.json
python tools/run_eval.py events uav123_val --out runs/new_head
```

In Docker, mount the training data under `/data` and pass the three variables with `-e`, for example `-e VISDRONE_TRAIN=/data/VisDrone2019-SOT-train_part1:/data/VisDrone2019-SOT-train_part2`.

## Repository layout

```
reacq/          the method and evaluation code (each file explains itself at the top)
  tracker.py        the tracking loop, ORTrack alone, and the event windows
  ortrack.py        loads the unchanged ORTrack and runs one search on a given crop
  presence_head.py  features from ORTrack's forward pass and the MLP (learned trust)
  kalman.py, calibration.py, bars.py, homography.py, background.py, metrics.py, smoothness.py, datasets.py, paths.py
tools/          command-line scripts
configs/        frozen settings: Kalman noise, region sizes, both trust calibrations
checkpoints/    presence_head.pt
data/           validation/test split, bar events of every test set, camera motion, UAV123 sequence table
results/        raw results: baseline/ (ORTrack alone), events/ and sequences/ (all three methods)
```

## Reproducibility

With a fresh ORTrack clone at `ede2ed4`, we checked that:

- `make_tables.py` reproduces Tables II and III, the validation rows of Table I and the numbers in the text,
- `run_eval.py` reproduces the saved boxes and logs of all three methods to 0 px on validation events (bar and real, including filter restarts) and on a full sequence (the saved score-trust logs keep the first 6 of the 12 columns, and those match),
- `track_custom.py` reproduces the saved runs, bar events and recovery frames on DTB70 `Girl2`, on its own and inside a dataset,
- `make_split.py`, `make_bar_events.py` (all six sets) and `fit_settings.py` reproduce the shipped split, events and settings,
- the Docker image (CUDA 11.3) gives the same results to 0 px, offline and as a non-root user.

The report's runs used PyTorch 1.10 with CUDA 10.2 on an RTX 3050 laptop GPU. A different GPU may move boxes by tiny amounts, which can flip a rare borderline frame.

**Not included.** The velocity decay (0.95) and the region sizes per lost frame were fitted during development on the UAV123 validation half with event sets that are not part of this release, so they ship as frozen values. Rows 1 to 5 of Table I and the perfect-trust experiment come from development variants that are not in this code. The shipped presence-head checkpoint is the one used in the report.

## Acknowledgments

This work builds on [ORTrack](https://github.com/wuyou3474/ORTrack) (Wu et al., *Learning Occlusion-Robust Vision Transformers for Real-Time UAV Tracking*, CVPR 2025). The tracker network, its weights and its tracking step are the ORTrack authors' work. This repository contains no copy of ORTrack's code, edits no ORTrack file, and imports ORTrack from a separate clone. Some of our choices follow ORTrack on purpose: the peak score after ORTrack's Hann window, the Success AUC as ORTrack's evaluation computes it, and the presence head's training sampler (equal share per dataset, template within 200 frames).

We thank the authors of UAV123 and UAV20L (Mueller et al., ECCV 2016), UAVDT (Du et al., ECCV 2018), DTB70 (Li and Yeung, AAAI 2017), VisDrone (Zhu et al.) and LaSOT (Fan et al., CVPR 2019). Each dataset keeps its own terms of use.

## Citation

If this code helps your research, please cite our report and ORTrack:

```bibtex
@techreport{singh2026outofsight,
  title       = {Out of Sight, Not Out of Mind: Uncertainty-Aware Re-Acquisition for {UAV} Visual Tracking Under Full Occlusion},
  author      = {Singh, Aryan and Roy Chowdhury, Aditya},
  institution = {University of Ottawa},
  type        = {CSI 5341 Course Project Report},
  year        = {2026}
}

@inproceedings{wu2025ortrack,
  title     = {Learning Occlusion-Robust Vision Transformers for Real-Time {UAV} Tracking},
  author    = {Wu, You and Wang, Xucheng and Yang, Xiangyang and Liu, Mengyuan and Zeng, Dan and Ye, Hengzhou and Li, Shuiwang},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```

## Contact

Please open a GitHub issue for questions or problems, or reach the authors on GitHub: [@build-error](https://github.com/build-error) and [@adityaroy10](https://github.com/adityaroy10).

## License

The code in this repository is released under the [MIT License](LICENSE). ORTrack and the datasets keep their own licenses.
