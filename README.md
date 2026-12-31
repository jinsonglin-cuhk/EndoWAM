# EndoWAM

**A Grounded World-Action Model for Generalizable Endoscopic Navigation**

[Method and training recipe](docs/method.md) · [Dataset format](docs/dataset.md) · [Acknowledgements](#acknowledgements) · [Citation](CITATION.cff) · [Notices](THIRD_PARTY_NOTICES.md)

EndoWAM predicts a 16-step sequence of discrete actions from one RGB image and a language instruction. During training, an auxiliary diffusion transformer learns to reconstruct future target regions. At inference, one pass through the video transformer supplies all the features needed by the action expert.

![EndoWAM architecture from Figure 2 of the manuscript](assets/architecture.png)

*Figure 2. The shared Video DiT conditions the grounding and action heads. Only the action head is needed at inference.*

## Release scope

This repository provides a reimplementation of **Full EndoWAM** based on the manuscript, with a synthetic data generator, training code and offline evaluation. EndoMotion recordings, the original split manifest, trained paper weights, detector training, comparison methods and hardware control are outside this release. The synthetic example checks the software pipeline. Its predictions have no clinical use.

## Installation

Use Python 3.10 on Linux with Git, a recent NVIDIA driver and BF16-capable GPUs. The CPU tests and sample generator run without model weights. Run the commands from the repository root in a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[test]'
python -m pytest -q
python -m EndoWAM.example data/example
```

Obtain access to [Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) under its model terms. Download the Diffusers base checkpoint once. Use the same directory for training and inference.

```bash
export BASE_VLM="$PWD/checkpoints/Cosmos-Predict2.5-2B"
hf download nvidia/Cosmos-Predict2.5-2B --revision diffusers/base/post-trained --local-dir "$BASE_VLM"
```

## Run the synthetic example

Use an unused output directory for each run. The following commands train for one update on a moving disk, reload the saved adapter without the grounding branch, and print one 16 × 3 prediction. Values are ternary directions in the order bending I, bending II and insertion/retraction.

```bash
python -m EndoWAM.train --smoke --backbone "$BASE_VLM" --data data/example --output outputs/example
python -m EndoWAM.inference --backbone "$BASE_VLM" --checkpoint outputs/example/final.safetensors \
    --image data/example/sample.png --instruction "Locate the moving disk."
python -m EndoWAM.inference --backbone "$BASE_VLM" --checkpoint outputs/example/final.safetensors \
    --fixture --data data/example --split val --limit 2
```

## Train Full EndoWAM

Prepare the [annotated episode tree](docs/dataset.md) and original split manifest. The four-process launcher uses DeepSpeed ZeRO-2 with four anchors per GPU, eight gradient accumulation steps and 100,000 optimizer updates. The default backend is NCCL. Pass `--backend gloo` for a single-node fallback.

```bash
python -m pip install 'deepspeed==0.18.4'
bash scripts/train.sh --backbone "$BASE_VLM" --data data/EndoMotion --output outputs/full
```

To exercise one distributed update with the same effective batch of 128, use `--smoke` with the generated fixture.

```bash
bash scripts/train.sh --smoke --backbone "$BASE_VLM" --data data/example --output outputs/distributed-example
```

## Evaluate offline

```bash
python -m EndoWAM.inference --backbone "$BASE_VLM" --checkpoint outputs/full/final.safetensors \
    --data data/EndoMotion --split test
```

The diagnostic reports masked per-axis and aggregate action accuracy. Use `--stride` or `--limit` to check a subset. Table 1 of the manuscript reports a different endpoint, navigation success in 96 independent closed-loop phantom trials. Reproducing that endpoint requires the physical evaluation setup.

| Manuscript result | Ureteroscopy | Esophagoscopy | ERCP | Overall |
|---|---:|---:|---:|---:|
| Full EndoWAM | 90.6% | 56.3% | 93.8% | 80.2% |

## Acknowledgements

EndoWAM builds on [DiT4DiT](https://github.com/Mondo-Robotics/DiT4DiT) ([paper](https://arxiv.org/abs/2603.10448)). We also thank the [StarVLA](https://github.com/starVLA/starVLA) community ([paper](https://arxiv.org/abs/2604.05014)) for its modular framework for vision-language-action research.

- [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) provides the pretrained video backbone.
- [ReconVLA](https://github.com/OpenHelix-Team/ReconVLA) ([paper](https://arxiv.org/abs/2508.10333)) inspired our use of region reconstruction for visual grounding. EndoWAM reconstructs target regions in future frames.
- [LeRobot](https://github.com/huggingface/lerobot) informed our episode format. We also thank the [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) and [RoboCasa](https://github.com/robocasa/robocasa) teams for the robotics tools used in the upstream research code.

## Citation and license

See [CITATION.cff](CITATION.cff) for the author list. The code is released under the [MIT license](LICENSE) with [third-party notices](THIRD_PARTY_NOTICES.md).
