<h1 align="center">📈 M3 (<u>M</u>arket <u>M</u>icrostructure <u>M</u>odel)</h1>

<h3 align="center">
M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics
</h3>

<p align="center">
  <a href="https://huggingface.co/Arthur210/M3-market-microstructure">🤗 Hugging Face</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-M3-blue" alt="model">
  <img src="https://img.shields.io/badge/task-order%20generation-green" alt="task">
  <img src="https://img.shields.io/badge/library-PyTorch-red" alt="pytorch">
  <img src="https://img.shields.io/badge/python-3.8%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey" alt="license">
</p>

## 📢 News

| Event | Description |
| --- | --- |
| 🚀 Initial Open-Source Package | We prepared the inference code, examples, release documents, and Hugging Face upload structure. |
| 🤗 Model Weights | The released checkpoints are prepared for Hugging Face: `tiny`, `small`, and `base`. |
| 🧩 Shared Tokenizer | We release one shared `vq_tokenizer2` base checkpoint for decoding generated order tokens. |

## ✨ Overview

**M3** (*M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics*) is a generative foundation model for market microstructure dynamics. It models discrete order tokens autoregressively and conditions generation on an initial limit order book snapshot through a learned LOB-prefix encoder.

The inference pipeline has two parts:

1. **VQ tokenizer**: maps order features to discrete code ids and decodes generated ids back to order features.
2. **LOB-prefix AR model**: generates future order code ids conditioned on prompt ids and an initial LOB state.

The model input layout is:

```text
[LOB_PREFIX_0 ... LOB_PREFIX_{P-1}, BOS, code_0, code_1, ...]
```

Decoded tokenizer feature order:

```text
[relative_open_price, log_volume, delta_time_seconds, action, side]
```

## 📦 Release Plan

<!-- This GitHub repository should contain **code and lightweight examples only**.

The local folder `M3-market-microstructure/` is the Hugging Face upload package and is ignored by `.gitignore` to avoid committing large checkpoint files to GitHub.

Large checkpoint files are hosted on Hugging Face: -->

```text
https://huggingface.co/Arthur210/M3-market-microstructure
```

AR model release status:

| Model | Size | Open-sourced |
| --- | ---: | :---: |
| tiny | 10M | ✅ |
| small | 25M | ✅ |
| base | 75M | ✅ |
| large | 366M | ❌ |
| xlarge | 1.27B | ❌ |

Released tokenizer:

| Component | Hugging Face path |
| --- | --- |
| `vq_tokenizer2` base | `tokenizer/base/best.pt` |

<!-- We intentionally do **not** release:

- `large` and `xlarge` checkpoints;
- `latest.pt`;
- `final.pt`;
- training logs;
- TensorBoard runs;
- raw training data;
- large downstream experiment outputs. -->

## 🗂️ Repository Layout

Recommended GitHub layout:

```text
.
├── README.md
├── requirements.txt
├── generation_config.json
├── SOURCE_MANIFEST.md
├── examples/
│   ├── minimal_inference.py
│   ├── prompt_ids.npy
│   ├── conditioning.npz
│   └── example_metadata.json
├── vq_order_model/
│   ├── ar_model_w_lob/
│   ├── rollout/
│   ├── rollout_lob/
│   └── vq_tokenizer2/
└── docs/
    ├── HUGGINGFACE_OPEN_SOURCE_REPORT.md
    └── HUGGINGFACE_MODEL_CARD.md
```

<!-- Do not commit the large files below to GitHub:

```text
tiny/best.pt
small/best.pt
base/best.pt
tokenizer/base/best.pt
``` -->

## 🛠️ Installation

```bash
git clone https://github.com/Arthur210/M3-market-microstructure.git
cd M3-market-microstructure
pip install -r requirements.txt
```

Minimal dependencies:

```text
torch
transformers
numpy
tqdm
einops
vector-quantize-pytorch
```

<!-- ## 🤗 Download Weights

Download checkpoints from Hugging Face and place them in this structure:

```text
.
├── tiny/best.pt
├── small/best.pt
├── base/best.pt
└── tokenizer/
    └── base/
        └── best.pt
```

Example with `huggingface_hub`:

```bash
pip install -U huggingface_hub
huggingface-cli download Arthur210/M3-market-microstructure --local-dir .
``` -->

## ⚡ Quick Start

The repository includes a tiny real held-out smoke-test input from the test split:

```text
examples/prompt_ids.npy
examples/conditioning.npz
examples/example_metadata.json
```

Run base inference:

```bash
python examples/minimal_inference.py --model-size base
```

Switch model size:

```bash
python examples/minimal_inference.py --model-size tiny
python examples/minimal_inference.py --model-size small
```

The script prints:

```text
generated ids: (...)
decoded features: (...)
feature order: [...]
```

## 🧪 Minimal Python Example

```python
import numpy as np
import torch

from vq_order_model.rollout_lob.cached_lob_rollout import (
    CachedLobRolloutConfig,
    TorchCachedLobRollout,
    load_lob_conditioning,
)

config = CachedLobRolloutConfig(
    checkpoint="base/best.pt",
    tokenizer_checkpoint="tokenizer/base/best.pt",
    device="cuda",
    dtype="bf16",
    tokenizer_device="cuda",
    max_tokens=1024,
    temperature=1.0,
    top_p=1.0,
    prepend_bos_for_model=True,
)

prompt_ids = np.load("examples/prompt_ids.npy").astype(np.int64)
conditioning = load_lob_conditioning("examples/conditioning.npz
examples/example_metadata.json")

runner = TorchCachedLobRollout(config)
generated_ids = runner.generate_ids_batched(
    prompt_ids=torch.as_tensor(prompt_ids, dtype=torch.long),
    lob=torch.as_tensor(conditioning.lob, dtype=torch.float32),
    initial_state_float=torch.as_tensor(conditioning.initial_state_float, dtype=torch.float32),
)

decoded = runner.decode_ids(generated_ids)
print(decoded["features"].shape)
```

<!-- ## 📊 What Can This Be Used For?

M3 is designed for research workflows such as:

- 🧬 order-flow generation;
- 📉 stylized facts evaluation;
- 🔁 what-if and counterfactual simulations;
- ⚖️ market impact analysis;
- 🧪 downstream microstructure experiments. -->

<!-- ## ⚠️ Limitations

- The released checkpoints are custom PyTorch checkpoints, not standard `AutoModelForCausalLM.from_pretrained` folders.
- The model is for research use and may not generalize to unseen markets, instruments, dates, or extreme regimes.
- Generated outputs are simulations, not forecasts or trading recommendations.
- The tokenizer is open-price-anchor based and decodes features in the order shown above.
- Loading `.pt` files uses `torch.load`; only load checkpoints from trusted sources.

## 🔒 Responsible Use

This project is not intended for:

- investment advice;
- live trading;
- automatic order placement;
- production risk or compliance decisions;
- any real-money financial decision system without independent validation. -->

<!-- ## 📚 Documentation

- `docs/HUGGINGFACE_OPEN_SOURCE_REPORT.md`: detailed release checklist and upload plan.
- `docs/HUGGINGFACE_MODEL_CARD.md`: Hugging Face Model Card draft.
- `SOURCE_MANIFEST.md`: local source paths for released checkpoints. -->

## 📝 Citation

TODO: add paper citation before public release.

```bibtex
@misc{m3_market_microstructure_2026,
  title = {M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics},
  author = {TODO},
  year = {2026},
  url = {TODO}
}
```

## 📜 License

This GitHub repository and the released model weights are licensed under
**CC BY-NC 4.0**. Commercial use is not permitted without prior written
permission from the copyright holders.
