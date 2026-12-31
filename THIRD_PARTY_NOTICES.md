# Acknowledgements and notices

The project builds on [DiT4DiT](https://github.com/Mondo-Robotics/DiT4DiT). The upstream MIT copyright notice for Teli Ma and Mondo Robotics is retained in [LICENSE](LICENSE). The Cosmos interface was refactored for a fixed feature pass and a separate flow-matching pass.

The prompt encoding in `EndoWAM/cosmos.py` follows the [Cosmos 2.5 pipeline](https://github.com/huggingface/diffusers/blob/3996788b602eaae4da41a1d45726b62e662b73cf/src/diffusers/pipelines/cosmos/pipeline_cosmos2_5_predict.py) from Diffusers. Copyright 2025 The NVIDIA Team and The HuggingFace Team. All rights reserved. This portion is distributed under the [Apache License 2.0](licenses/Apache-2.0.txt). We adapted the text encoding path to condition the action model directly.

We thank the authors of Cosmos-Predict2.5, ReconVLA, LeRobot, PEFT and DeepSpeed. This repository reads preprocessed episode files with a dedicated loader. Dependencies, pretrained models and datasets have their own terms. No external weights or endoscopy recordings are included.
