# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Generate and verify text with the Chained Sliding Fragile Watermark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import secrets
import sys
from dataclasses import asdict

from watermark import ChainedSlidingWatermark, WatermarkConfig


def read_key(path: str) -> bytes:
    try:
        key = bytes.fromhex(Path(path).read_text(encoding="utf-8").strip())
    except ValueError as exc:
        raise ValueError("The key file must contain a hexadecimal key from keygen.") from exc
    if len(key) != 32:
        raise ValueError("The key must contain 32 bytes (64 hexadecimal characters).")
    return key


def read_text(args: argparse.Namespace, *, prompt: bool = False) -> str:
    text = args.prompt if prompt else args.text
    file = args.prompt_file if prompt else args.file
    # Do not strip or normalize: tokenization is part of verification.
    if file is not None:
        with Path(file).open("r", encoding="utf-8", newline="") as stream:
            return stream.read()
    return text


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)


def keygen(args: argparse.Namespace) -> int:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii") as stream:
        stream.write(secrets.token_hex(32) + "\n")
    print(f"Key saved to {path}")
    return 0


def embed(args: argparse.Namespace) -> int:
    from hf_model import HFNextTokenModel

    key = read_key(args.key_file)
    prompt_text = read_text(args, prompt=True)
    if not prompt_text.strip():
        raise ValueError("The prompt must contain text.")
    config = WatermarkConfig(n=args.n, m=args.m, gamma=args.gamma)
    if args.tokens < config.n + config.m:
        raise ValueError(f"Use at least {config.n + config.m} continuation tokens.")
    output = Path(args.output)
    context_path = Path(args.context) if args.context else output.with_suffix(".context.json")
    if output.resolve() == context_path.resolve():
        raise ValueError("The text and context must use different output paths.")
    if Path(args.key_file).resolve() in {output.resolve(), context_path.resolve()}:
        raise ValueError("Output paths must be different from the key file.")

    print(f"Loading {args.model} ...", file=sys.stderr)
    model = HFNextTokenModel(
        args.model,
        top_k=args.top_k,
        temperature=args.temperature,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    prompt_ids = model.encode_prompt(prompt_text)
    model.start(prompt_ids)
    watermark = ChainedSlidingWatermark(key, config, policy=args.policy)
    token_ids, _ = watermark.generate(model, prompt_ids, args.tokens, random.Random(args.seed))
    text = model.decode(token_ids)
    recovered_ids = model.tokenizer.encode(text, add_special_tokens=False)
    if recovered_ids != token_ids:
        raise RuntimeError("The generated text does not preserve its token sequence.")
    result = watermark.verify(token_ids, prompt_ids)
    context = {
        "format": "csfw-context-v1",
        "tokenizer": args.model,
        "tokenizer_revision": model.tokenizer.init_kwargs.get("_commit_hash"),
        "prompt_token_ids": prompt_ids,
        "watermark": asdict(config),
    }
    write_text(output, text)
    write_text(context_path, json.dumps(context, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Text saved to {output}")
    print(f"Trusted context saved to {context_path}")
    print_result(result)
    return 0 if result.accepted else 1


def load_context(path: str) -> dict:
    context = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(context, dict) or context.get("format") != "csfw-context-v1":
        raise ValueError("Expected a csfw-context-v1 context file from embed.")
    prompt_ids = context.get("prompt_token_ids")
    if not isinstance(prompt_ids, list) or not prompt_ids or any(
        type(token) is not int or token < 0 for token in prompt_ids
    ):
        raise ValueError("The trusted context must contain the original prompt token IDs.")
    if not isinstance(context.get("tokenizer"), str) or not context["tokenizer"]:
        raise ValueError("The trusted context must identify the tokenizer.")
    revision = context.get("tokenizer_revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("The tokenizer revision must be a string or null.")
    if not isinstance(context.get("watermark"), dict):
        raise ValueError("The trusted context must contain the watermark configuration.")
    return context


def detect(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    key = read_key(args.key_file)
    context = load_context(args.context)
    config = WatermarkConfig(**context["watermark"])
    tokenizer = AutoTokenizer.from_pretrained(
        context["tokenizer"],
        revision=context.get("tokenizer_revision"),
        local_files_only=args.local_files_only,
        trust_remote_code=False,
    )
    token_ids = tokenizer.encode(read_text(args), add_special_tokens=False)
    watermark = ChainedSlidingWatermark(key, config)
    result = watermark.verify(token_ids, context["prompt_token_ids"])
    print_result(result)
    return 0 if result.accepted else 1


def print_result(result) -> None:
    print("ACCEPTED" if result.accepted else "REJECTED")
    print(f"Score: {result.score:.6f}")
    print(f"Satisfied obligations: {result.constraints - result.violations}/{result.constraints}")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    create = commands.add_parser("keygen", help="Create a secret watermark key.")
    create.add_argument("--output", default="secret.key")
    create.set_defaults(run=keygen)

    generate = commands.add_parser("embed", help="Generate a watermarked continuation.")
    prompt = generate.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="The prompt as text.")
    prompt.add_argument("--prompt-file", help="A UTF-8 prompt file.")
    generate.add_argument("--key-file", required=True)
    generate.add_argument("--output", default="watermarked.txt")
    generate.add_argument("--context", help="Context output; defaults to OUTPUT.context.json.")
    generate.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    generate.add_argument("--policy", choices=("hard", "soft"), default="hard")
    generate.add_argument("--tokens", type=int, default=200)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--top-k", type=int, default=96)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    generate.add_argument("--local-files-only", action="store_true")
    generate.add_argument("--n", type=int, default=4)
    generate.add_argument("--m", type=int, default=8)
    generate.add_argument("--gamma", type=float, default=0.25)
    generate.set_defaults(run=embed)

    verify = commands.add_parser("detect", help="Verify text with the trusted request context.")
    candidate = verify.add_mutually_exclusive_group(required=True)
    candidate.add_argument("--text", help="Candidate continuation as text.")
    candidate.add_argument("--file", help="A UTF-8 candidate continuation file.")
    verify.add_argument("--context", required=True, help="Trusted context saved during embedding.")
    verify.add_argument("--key-file", required=True)
    verify.add_argument("--local-files-only", action="store_true")
    verify.set_defaults(run=detect)
    return root


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
