<h1 align="center">EndoWAM: A Grounded World-Action Model<br>for Generalizable Endoscopic Navigation</h1>

<p align="center">
  <strong>Jinsong&nbsp;Lin</strong><sup>1*</sup> ·
  <strong>Zikang&nbsp;Pan</strong><sup>1*</sup> ·
  <strong>Wanhao&nbsp;Liu</strong><sup>1*</sup> ·
  <strong>Chi&nbsp;Kit&nbsp;Ng</strong><sup>1*</sup> ·
  <strong>Liangjing&nbsp;Shao</strong><sup>1,2</sup> ·
  <strong>Zihang&nbsp;Yu</strong><sup>1</sup> ·
  <strong>Ziyu&nbsp;Wang</strong><sup>5</sup><br>
  <strong>Yin&nbsp;Wang</strong><sup>4</sup> ·
  <strong>Jiaxi&nbsp;Wang</strong><sup>3</sup> ·
  <strong>Jeremy&nbsp;Yuen-Chun&nbsp;Teoh</strong><sup>1</sup> ·
  <strong>Zhiyong&nbsp;Xiong</strong><sup>1</sup> ·
  <strong>Huxin&nbsp;Gao</strong><sup>1</sup> ·
  <strong>Hongliang&nbsp;Ren</strong><sup>1,2†</sup>
</p>

<p align="center">
  <sup>1</sup>&nbsp;CUHK &nbsp;&nbsp;
  <sup>2</sup>&nbsp;SLAI &nbsp;&nbsp;
  <sup>3</sup>&nbsp;Durham &nbsp;&nbsp;
  <sup>4</sup>&nbsp;NYU &nbsp;&nbsp;
  <sup>5</sup>&nbsp;WFU<br>
  <sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author
</p>

<p align="center"><strong>ICLR 2027</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.01221"><img src="https://img.shields.io/badge/arXiv-EndoWAM-b31b1b" alt="arXiv · EndoWAM"></a>
  <a href="https://jinsonglin-cuhk.github.io/renlab-project-homepages/EndoWAM/"><img src="https://img.shields.io/badge/Project%20Page-EndoWAM-65a30d" alt="Project Page · EndoWAM"></a>
  <a href="https://jinsonglin-cuhk.github.io/renlab-project-homepages/EndoWAM/EndoWAM-paper.pdf"><img src="https://img.shields.io/badge/ICLR%202027-PDF-007ec6" alt="ICLR 2027 · PDF"></a>
  <a href="https://huggingface.co/datasets/BelieverLin22/endowam_pseudo_z60"><img src="https://img.shields.io/badge/Dataset-EndoMotion-d4af00" alt="Dataset · EndoMotion"></a>
</p>

[Method and training recipe](docs/method.md) · [Dataset format](docs/dataset.md) · [Acknowledgements](#acknowledgements) · [Citation](CITATION.cff) · [Notices](THIRD_PARTY_NOTICES.md)

EndoWAM predicts endoscope movements from the current image and a language instruction. During training, it learns to reconstruct how the target region will appear in future frames. At inference, the action expert uses the video transformer's features directly, without generating future frames.

![EndoWAM architecture from Figure 2 of the manuscript](assets/architecture.png)

*Figure 2. The shared Video DiT conditions the grounding and action heads. Only the action head is needed at inference.*

## Installation

Use Python 3.10 on Linux with Git, a recent NVIDIA driver and BF16-capable GPUs. The CPU tests run without model weights. Run the commands from the repository root in a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[test]'
python -m pytest -q
```

Obtain access to [Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) under its model terms. Download the Diffusers base checkpoint once. Use the same directory for training and inference.

```bash
export BASE_VLM="$PWD/checkpoints/Cosmos-Predict2.5-2B"
hf download nvidia/Cosmos-Predict2.5-2B --revision diffusers/base/post-trained --local-dir "$BASE_VLM"
```

## Evaluate offline

Use a trained EndoWAM adapter and the same Cosmos checkpoint used for training. The loader downloads the requested episodes from [EndoMotion](https://huggingface.co/datasets/BelieverLin22/endowam_pseudo_z60) on demand. Offline action evaluation needs no target tracks.

```bash
python -m deployment.inference --backbone "$BASE_VLM" --checkpoint outputs/full/final.safetensors \
    --data hf://datasets/BelieverLin22/endowam_pseudo_z60 --split test --exclude-flagged
```

The example excludes the single **No Signal** recording in the public test split using [quality_flags.csv](https://huggingface.co/datasets/BelieverLin22/endowam_pseudo_z60/blob/main/quality_flags.csv). It evaluates 50 episodes and 90,048 frame anchors. Omit `--exclude-flagged` to reproduce the unfiltered release counts. See [evaluation filters](docs/dataset.md#evaluation-filters) for details.

For a local copy, pass the directory containing `splits.csv` to `--data`. See [dataset access and splits](docs/dataset.md) for a CPU-only loader example and the distinction between the public and experimental splits.

The diagnostic reports masked per-axis and aggregate action accuracy. Use `--stride` or `--limit` to check a subset. Table 1 of the manuscript reports a different endpoint, navigation success in 96 independent closed-loop phantom trials. Reproducing that endpoint requires the physical evaluation setup.

| Manuscript result | Ureteroscopy | Esophagoscopy | ERCP | Overall |
|---|---:|---:|---:|---:|
| Full EndoWAM | 90.6% | 56.3% | 93.8% | 80.2% |

## Train Full EndoWAM

Prepare the [annotated training directory](docs/dataset.md#annotated-training-directory) and follow the [training recipe](docs/method.md#training-recipe). Full training requires target tracks and rotated views with aligned action labels. The public dataset provides original views and discrete actions only.

```bash
python -m pip install 'deepspeed==0.18.4'
bash scripts/train.sh --backbone "$BASE_VLM" --data data/EndoMotion --output outputs/full
```

## Code layout

The repository follows [StarVLA](https://github.com/starVLA/starVLA)'s modular layout.

| Directory | Contents |
|---|---|
| [EndoWAM/config/training](EndoWAM/config/training) | Training and model settings |
| [EndoWAM/dataloader](EndoWAM/dataloader) | EndoMotion manifests, video decoding and sampling |
| [EndoWAM/model/framework](EndoWAM/model/framework) | EndoWAM model and joint objective |
| [EndoWAM/model/modules](EndoWAM/model/modules) | Video backbone, action expert and grounding head |
| [EndoWAM/training](EndoWAM/training) | Trainer and checkpoint utilities |
| [deployment](deployment) | Image inference and offline evaluation |

## Acknowledgements

We thank the [StarVLA](https://github.com/starVLA/starVLA) community ([paper](https://arxiv.org/abs/2604.05014)) for its modular framework for vision-language-action research.

- [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) provides the pretrained video backbone.
- [ReconVLA](https://github.com/OpenHelix-Team/ReconVLA) ([paper](https://arxiv.org/abs/2508.10333)) inspired our use of region reconstruction for visual grounding. EndoWAM reconstructs target regions in future frames.
- [LeRobot](https://github.com/huggingface/lerobot) informed our episode format. We also thank the [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) and [RoboCasa](https://github.com/robocasa/robocasa) teams for the robotics tools used in the upstream research code.

## Citation and license

See [CITATION.cff](CITATION.cff) for the author list. The code is released under the [MIT license](LICENSE) with [third-party notices](THIRD_PARTY_NOTICES.md).
