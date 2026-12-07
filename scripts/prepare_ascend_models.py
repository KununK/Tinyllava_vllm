#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = "tinyllava-qwen2.5-3b-llava-vllm"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def prepare(source: Path, dest: Path) -> None:
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest} already exists; use a new output directory")
    config = read_json(source / "config.json")
    if config.get("model_type") != "llava" or not any(source.glob("*.safetensors")):
        raise ValueError("Expected a converted TinyLLaVA LLaVA checkpoint")

    tokenizer = read_json(source / "tokenizer_config.json")
    extra = tokenizer.get("extra_special_tokens")
    if isinstance(extra, list):
        tokenizer["additional_special_tokens"] = list(
            dict.fromkeys([*tokenizer.get("additional_special_tokens", []), *extra])
        )
        del tokenizer["extra_special_tokens"]
    processor = read_json(source / "processor_config.json")
    image_processor = processor.pop("image_processor", None)
    if not (source / "preprocessor_config.json").is_file() and not isinstance(image_processor, dict):
        raise ValueError("Converted checkpoint has no image processor configuration")

    overrides = {"tokenizer_config.json": tokenizer, "processor_config.json": processor}
    if not (source / "preprocessor_config.json").is_file():
        overrides["preprocessor_config.json"] = image_processor
    dest.mkdir(parents=True)
    for file in source.iterdir():
        if file.is_file() and file.name not in overrides:
            (dest / file.name).symlink_to(os.path.relpath(file.resolve(), dest.resolve()))
    for name, contents in overrides.items():
        (dest / name).write_text(json.dumps(contents, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a Transformers 4 compatible model view without rewriting weights.")
    parser.add_argument("--source", type=Path, default=ROOT / "vllm_models" / MODEL_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "vllm_models" / f"{MODEL_DIR}-ascend")
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
