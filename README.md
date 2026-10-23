

<div align="center">
  <h1>M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics</h1>
</div>

<div align="center">
  <a href="./M3_paper.pdf">
    <img src="https://img.shields.io/badge/Paper-PDF-B31B1B?logo=adobeacrobatreader&amp;logoColor=white" alt="Paper PDF" />
  </a>
  <a href="https://arxiv.org/abs/2608.19227">
    <img src="https://img.shields.io/badge/arXiv-2608.19227-B31B1B?logo=arxiv&logoColor=white" alt="arXiv paper" />
  </a>
  <a href="https://arthurzhang02.github.io/m3-market-microstructure/">
    <img src="https://img.shields.io/badge/Project-Homepage-0A66C2?logo=githubpages&logoColor=white" alt="Project homepage" />
  </a>
  <a href="https://github.com/ArthurZhang02/m3-market-microstructure">
    <img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github&amp;logoColor=white" alt="GitHub repository" />
  </a>
  <a href="https://huggingface.co/Arthur210/M3-market-microstructure">
    <img src="https://img.shields.io/badge/Models-Hugging_Face-FFD21E" alt="Hugging Face models" />
  </a>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-green.svg" alt="CC BY-NC 4.0 license" />
  </a>
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch" />
</div>

> **M3** is a state-event generative foundation model that jointly represents order events and limit order book states for trajectory-level market simulation.

## Introduction

Market history unfolds only once, while many counterfactual analyses, such as stress testing and market-impact analysis, require plausible alternative paths. This calls for generative models capable of producing coherent order-flow trajectories.

**M3** (Market Microstructure Model) jointly encodes two heterogeneous data modalities: a vector-quantized tokenizer maps irregular order records into discrete event tokens, and a dedicated LOB encoder maps structured book snapshots into state-prefix representations. A causal Transformer conditions on both to generate future order flow, which can be executed through exchange matching rules to construct LOB trajectories.

<p align="center">
  <img src="./assets/main_graph.png" alt="M3 model architecture" width="640px" />
</p>

Across model scales, M3 shows predictable loss scaling, reproduces key market statistics, and supports multiple downstream tasks.

<p align="center">
  <img src="./assets/events_state.png" alt="Order events and limit order book state" width="40%" />
  &nbsp;&nbsp;
  <img src="./assets/loss_curves.png" alt="M3 training and validation curves" width="29%" />
</p>

<p align="center">
  <sub>Joint encoding of order events and LOB states (left); scaling behavior across model sizes (right).</sub>
</p>

## Model Zoo

Model checkpoints are hosted in the [M3 Hugging Face repository](https://huggingface.co/Arthur210/M3-market-microstructure). We release three LOB-conditioned autoregressive models and one shared VQ tokenizer checkpoint.

| Model | Size | Released |
| --- | ---: | :---: |
| tiny | 10M | Yes |
| small | 25M | Yes |
| base | 75M | Yes |
| large | 366M | No |
| xlarge | 1.27B | No |

| Component | Hugging Face path |
| --- | --- |
| VQ tokenizer2 base | `tokenizer/base/best.pt` |

> **Tokenizer compatibility note.** The released checkpoint may contain unused legacy `time_head.*` parameters. M3 decodes `delta_time_seconds` directly from the continuous reconstruction head with `decode_time_mode="reconstruction"`.

## Repository Structure

```text
M3_paper.pdf
assets/
  main_graph.png
  events_state.png
  loss_curves.png
docs/
  HUGGINGFACE_MODEL_CARD.md
examples/
  minimal_inference.py
  prompt_ids.npy
  conditioning.npz
  example_metadata.json
vq_order_model/
generation_config.json
requirements.txt
LICENSE
```

Large model checkpoints are intentionally excluded from GitHub and distributed through Hugging Face.

## Getting Started

### Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/ArthurZhang02/m3-market-microstructure.git
cd m3-market-microstructure
pip install -r requirements.txt
```

### Download Checkpoints

Install the Hugging Face client and download the released checkpoints while preserving their repository paths:

```bash
pip install -U huggingface_hub
huggingface-cli download Arthur210/M3-market-microstructure \
  tiny/best.pt small/best.pt base/best.pt tokenizer/base/best.pt \
  --local-dir .
```

### Minimal Inference

The `examples/` folder contains one small smoke-test sample (`prompt_ids.npy`, `conditioning.npz`, and `example_metadata.json`). We recommend using a sampling temperature of `1.0` for inference. Run inference with the base model:

```bash
python examples/minimal_inference.py --model-size base --temperature 1.0
```

Switch model size with:

```bash
python examples/minimal_inference.py --model-size tiny
python examples/minimal_inference.py --model-size small
```

The tokenizer decodes features in the following order:

```text
[relative_open_price, log_volume, delta_time_seconds, action, side]
```

## Collaboration

We welcome inquiries from researchers interested in collaboration, as well as opportunities for industry partnerships.

## Citation

```bibtex
@misc{zhang2026m3,
  title  = {M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics},
  author = {Zhang, Yanzhi and Ma, Yu and Cheng, Yilin and Li, Jian and Duan, Yitong},
  year   = {2026},
  note   = {Preprint},
  url    = {https://arxiv.org/abs/2608.19227}
}
```

## License

This project is released under the [Creative Commons Attribution-NonCommercial 4.0 International License](./LICENSE).
