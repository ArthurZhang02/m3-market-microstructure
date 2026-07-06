# Example Inputs

This folder contains one small real held-out example for smoke testing the
inference pipeline.

Files:

- `prompt_ids.npy`: one prompt of VQ order token ids, shape `[1, 512]`.
- `conditioning.npz`: the matching initial LOB snapshot and initial state.
- `example_metadata.json`: source metadata for this small example.

The sample is from the test split and is intended only to demonstrate the input
format and verify that model loading, generation, and tokenizer decoding work.
It is not a benchmark sample.

