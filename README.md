# CSFW: Quality-Aware Fragile Watermarking

This repository contains the official implementation of **Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs** (AAAI 2027).

CSFW embeds a fragile watermark during text generation. Overlapping future windows let tokens satisfy deferred watermark obligations, while a keyed recurrent state links verification to the generated prefix. The implementation provides both **hard-deadline** and **soft-to-hard** generation and the corresponding watermark detector.

## Quick start

Use Python 3.11 or 3.12. The default 7B model needs sufficient memory for its weights (about 15 GB in FP16 on GPU/MPS, or 30 GB in FP32 on CPU), plus runtime memory. For a smaller first run, use the 0.5B example below.

```bash
git clone https://github.com/UESTC1010/csfw-watermark.git
cd csfw-watermark
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a watermark key and generate text from a UTF-8 prompt file:

```bash
python csfw.py keygen --output secret.key
python csfw.py embed --prompt-file example.txt --key-file secret.key --output watermarked.txt
```

The command writes only the generated continuation to `watermarked.txt` and its generation context to `watermarked.context.json`. Keep the key private and retain the context as a trusted request record, separate from the text being verified.

Detect the watermark:

```bash
python csfw.py detect --file watermarked.txt --context watermarked.context.json --key-file secret.key
```

An accepted output reports `ACCEPTED` and `Score: 1.000000`. To check another candidate continuation, pass its path with `--file` and use the same key and trusted context. Do not prepend the prompt to the candidate. The detector reports the fraction of complete watermark obligations satisfied and accepts when all are satisfied (`tau=1`). With the default parameters, at least 12 continuation tokens are required. The default verifier also accepts valid watermarked prefixes of this minimum length.

Embedding and detection return exit code `0` for acceptance, `1` for rejection, and `2` for an input or runtime error. Create the key once and reuse it for embedding and detection.

## Generation options

The default generator is `Qwen/Qwen2.5-7B-Instruct`. The first embedding run downloads and caches its tokenizer and model weights. Detection loads the tokenizer only; it does not require the generator's weights or logits.

For a smaller end-to-end example, after creating the key above:

```bash
python csfw.py embed --model Qwen/Qwen2.5-0.5B-Instruct --prompt-file example.txt --key-file secret.key --tokens 64 --output small.txt
python csfw.py detect --file small.txt --context small.context.json --key-file secret.key
```

Prompts are used for raw text continuation without adding a chat template, matching the paper's continuation setup.

Hard-deadline generation is the default. Add `--policy soft` for soft-to-hard generation:

```bash
python csfw.py embed --prompt-file example.txt --key-file secret.key --output watermarked.txt --policy soft
```

Use `--prompt "Your prompt"` for inline input, `--model` to choose another compatible Hugging Face causal language model, and `--tokens` to set the continuation length (default: 200). The device is selected automatically from CUDA, Apple Silicon MPS, or CPU; `--device` overrides it. Add `--local-files-only` to use cached model files offline. Run `python csfw.py embed --help` for all generation options, including sampling temperature, top-k, and seed.

Generation excludes special tokens and checks token consistency before selecting the top-k candidates, so the saved text can be decoded and re-encoded with the same tokenizer. The watermark schedule is applied to this candidate distribution. Detection uses the tokenizer revision and watermark parameters recorded in the trusted context. For a local model directory, keep its tokenizer files unchanged.

The paper's default configuration is `n=4`, `m=8`, `gamma=0.25`, `k=1`, and `tau=1`; soft-to-hard uses `soft_lambda=0.7` and `urgency_power=1`. A new obligation starts at each eligible continuation position, and the detector checks every complete window. If a hard deadline has no feasible token in the decoder support, generation follows the paper's base-distribution fallback; the CLI reports the actual verification result of the saved text.

## Code

- `watermark.py`: watermark generation, scheduling, and verification.
- `csfw.py`: the embedding/detection command-line interface.
- `hf_model.py`: model loading, KV caching, and token-consistent sampling.
- `test_*.py`: core algorithm and model-interface tests. Run `python -m unittest -v`; model-interface tests use a small local random model and do not download weights.

## License

The code is licensed under [PolyForm Noncommercial 1.0.0](LICENSE). Contact the maintainers for commercial licensing.

Model weights and tokenizers remain subject to their respective licenses and are downloaded from their original providers.

Copyright (c) 2026 CSFW authors.
