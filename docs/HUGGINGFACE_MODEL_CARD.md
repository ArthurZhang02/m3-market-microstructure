---
library_name: pytorch
tags:
  - finance
  - limit-order-book
  - order-flow
  - time-series
  - generative-model
  - custom-code
license: apache-2.0
---

# M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics

This repository releases M3 LOB-prefix autoregressive order generation models under 1B parameters, together with the shared base VQ tokenizer used to convert between order features and discrete code ids.

AR model release status:

| Model | Size | Open-sourced |
| --- | ---: | :---: |
| tiny | 10M | ✅ |
| small | 25M | ✅ |
| base | 75M | ✅ |
| large | 366M | ❌ |
| xlarge | 1.27B | ❌ |

Released tokenizer:

| Component | Directory | Checkpoint |
| --- | --- | --- |
| VQ tokenizer2 base | `tokenizer/base/` | `tokenizer/base/best.pt` |

Only the original training `best.pt` checkpoint is released for each component. `latest.pt`, `final.pt`, intermediate checkpoints, TensorBoard logs, and ablation checkpoints are not included.

## Model Summary

The released models are Llama-style causal language models over discrete order code ids. The code ids are produced by a VQ tokenizer trained on order-level features. The LOB-prefix AR models condition generation on a top-of-book snapshot encoded as learned prefix embeddings before the autoregressive order token sequence.

The model input is:

```text
[LOB_PREFIX_0 ... LOB_PREFIX_{P-1}, BOS, code_0, code_1, ...]
```

The shared tokenizer is `vq_tokenizer2` base. Its decoded feature order is:

```text
[relative_open_price, log_volume, delta_time_seconds, action, side]
```

## Intended Use

This release is intended for research on:

- limit order book and order-flow generative modeling;
- market microstructure simulation;
- conditional order sequence generation;
- analysis of stylized facts and downstream what-if simulations.

Out-of-scope uses:

- investment advice;
- live trading or automatic order placement;
- credit, risk, or compliance decisions;
- any production financial decision system without independent validation.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── generation_config.json
├── tiny/
│   ├── best.pt
│   └── ar_config.json
├── small/
│   ├── best.pt
│   └── ar_config.json
├── base/
│   ├── best.pt
│   └── ar_config.json
├── large/
│   ├── best.pt
│   └── ar_config.json
├── tokenizer/
│   └── base/
│       ├── best.pt
│       └── tokenizer_config.json
├── examples/
│   ├── minimal_inference.py
│   ├── prompt_ids.npy
│   └── conditioning.npz
└── vq_order_model/
    ├── ar_model_w_lob/
    ├── vq_tokenizer/
    ├── vq_tokenizer2/
    ├── rollout/
    └── rollout_lob/
```

## Input and Output Contract

AR model inputs:

- `prompt_ids`: integer VQ code ids, shape `[batch, prompt_len]`.
- `lob`: initial LOB snapshot, shape `[batch, 2, 10, 2]`.
- `initial_state_float`: window initial state features, shape `[batch, n_state]`.

The `lob` tensor is expected to contain two sides, ten levels per side, and two values per level:

```text
[side, level, (price, volume)]
```

Tokenizer decoded outputs:

| Field | Description |
| --- | --- |
| `relative_open_price` | order price represented relative to the open-price anchor |
| `log_volume` | log-transformed order volume |
| `delta_time_seconds` | time interval in seconds |
| `action` | discrete action id |
| `side` | discrete side id |

## Installation

```bash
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

## Minimal Inference

The example below uses the `base` AR model. To switch sizes, replace `base/best.pt` with `tiny/best.pt` or `small/best.pt`.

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
    top_k=None,
    include_prompt=False,
    denormalize=False,
    prepend_bos_for_model=True,
)

prompt_ids = np.load("examples/prompt_ids.npy").astype(np.int64)
conditioning = load_lob_conditioning(
    "examples/conditioning.npz",
    max_items=prompt_ids.shape[0],
)

runner = TorchCachedLobRollout(config)
generated_ids = runner.generate_ids_batched(
    prompt_ids=torch.as_tensor(prompt_ids, dtype=torch.long),
    lob=torch.as_tensor(conditioning.lob, dtype=torch.float32),
    initial_state_float=torch.as_tensor(conditioning.initial_state_float, dtype=torch.float32),
)

decoded = runner.decode_ids(generated_ids)
print("generated ids:", generated_ids.shape)
print("decoded features:", decoded["features"].shape)
print("feature order:", decoded["feature_order"])
```

CLI equivalent:

```bash
python -m vq_order_model.rollout_lob.run_cached_lob_rollout \
  --checkpoint base/best.pt \
  --tokenizer-checkpoint tokenizer/base/best.pt \
  --prompt-ids examples/prompt_ids.npy \
  --conditioning examples/conditioning.npz \
  --output rollout_output.npz \
  --max-tokens 1024 \
  --temperature 1.0 \
  --top-p 1.0 \
  --device cuda \
  --dtype bf16 \
  --tokenizer-device cuda \
  --prepend-bos-for-model
```

## Tokenizer Usage

```python
import numpy as np

from vq_order_model.vq_tokenizer2.tokenizer import load_tokenizer

tokenizer = load_tokenizer(
    "tokenizer/base/best.pt",
    map_location="cpu",
    device="cuda",
)

# features shape: [batch, seq_len, 5]
# feature order: [relative_open_price, log_volume, delta_time_seconds, action, side]
features = np.zeros((1, 1024, 5), dtype=np.float32)

codes = tokenizer.encode(features, already_normalized=True, device="cuda")
decoded = tokenizer.decode(codes, device="cuda")

print(codes.shape)
print(decoded["features"].shape)
print(decoded["feature_order"])
```

## Training Data

TODO: Fill in before release.

Recommended details to document:

- market universe;
- date range;
- train / validation / test split;
- order feature construction;
- LOB sidecar construction;
- data cleaning and filtering;
- whether the raw data can be redistributed;
- whether examples are synthetic, anonymized, or sampled from real data.

## Evaluation

TODO: Fill in final numbers before release.

Recommended metrics:

- validation loss and token accuracy for each AR size;
- tokenizer reconstruction metrics;
- stylized facts evaluation;
- volatility calibration;
- mid-price regime evaluation;
- downstream what-if / square-root law checks.

Suggested table:

| Model | Checkpoint | Validation loss | Token accuracy | Notes |
| --- | --- | ---: | ---: | --- |
| tiny | `tiny/best.pt` | TODO | TODO | TODO |
| small | `small/best.pt` | TODO | TODO | TODO |
| base | `base/best.pt` | TODO | TODO | TODO |

## Limitations

- The models are trained for research use and may not generalize to unseen markets, time periods, or extreme market regimes.
- Generated order sequences may violate constraints not captured by the tokenizer or rollout code.
- The LOB-prefix checkpoints require custom PyTorch code and are not directly loadable with `AutoModelForCausalLM.from_pretrained`.
- The tokenizer is open-price-anchor based and does not use `relative_mid_price` as tokenizer input.
- The released checkpoints are PyTorch `.pt` files loaded with `torch.load`; users should only load them from trusted sources.

## Ethical and Safety Considerations

These models can simulate order-flow-like sequences, but they should not be interpreted as market forecasts or trading signals. Any downstream use in finance requires independent validation, stress testing, compliance review, and human oversight.

## Citation

TODO: Add paper citation.

```bibtex
@misc{m3_market_microstructure_2026,
  title = {M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics},
  author = {TODO},
  year = {2026},
  url = {TODO}
}
```

## License

TODO: Confirm final license before release.

The YAML metadata currently uses `apache-2.0` as a placeholder. Replace it if the final code, weights, or data-derived model license differs.
