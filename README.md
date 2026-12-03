<div align="center">
  <h1>M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics</h1>
  <p><strong>Accepted to the AAAI 2027 main track.</strong></p>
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
</p>

<p align="center">
  <sub>Order events and their corresponding limit order book state.</sub>
</p>

## Model Zoo

Model checkpoints are hosted in the [M3 Hugging Face repository](https://huggingface.co/Arthur210/M3-market-microstructure). We release three LOB-conditioned autoregressive models and one shared VQ tokenizer checkpoint.

| Model | Parameters | Checkpoint |
| --- | ---: | --- |
| Tiny AR | 9.67M | [tiny_ar.pt](https://huggingface.co/Arthur210/M3-market-microstructure/blob/main/tiny_ar.pt) |
| Small AR | 25.02M | [small_ar.pt](https://huggingface.co/Arthur210/M3-market-microstructure/blob/main/small_ar.pt) |
| Base AR | 74.81M | [base_ar.pt](https://huggingface.co/Arthur210/M3-market-microstructure/blob/main/base_ar.pt) |
| VQ tokenizer |  | [base_tokenizer.pt](https://huggingface.co/Arthur210/M3-market-microstructure/blob/main/base_tokenizer.pt) |

The released models encode 100 levels per side into 32 prefix tokens and share a 32,768-code order vocabulary.

## Getting Started

Clone this repository and run a single round on CPU with the synthetic example.

```bash
git clone https://github.com/ArthurZhang02/m3-market-microstructure.git
cd m3-market-microstructure
pip install -r requirements.txt huggingface_hub
hf download Arthur210/M3-market-microstructure tiny_ar.pt base_tokenizer.pt --local-dir .
python infer.py --input examples/input_k1.json --ar tiny_ar.pt --tokenizer base_tokenizer.pt --k 1 --rounds 1 --device cpu --dtype float32 --output run-tiny
```

With `--k 1`, the model uses 1,023 pending order events as context and generates one new order token. The simulator appends the decoded order to the queue and applies the oldest pending order to the book. Use a fresh output directory for each run. To use another model, download the corresponding checkpoint and pass its filename to `--ar`.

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
