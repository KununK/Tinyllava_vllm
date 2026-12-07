#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import re
from io import BytesIO

import requests
from PIL import Image, ImageDraw


def ask(session: requests.Session, endpoint: str, model: str, content: str | list) -> str:
    response = session.post(
        f"{endpoint}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 64,
            "temperature": 0,
        },
        timeout=(5, 180),
    )
    if not response.ok:
        raise RuntimeError(f"{model}: {response.status_code} {response.text}")
    answer = response.json()["choices"][0]["message"]["content"] or ""
    if not answer.strip():
        raise RuntimeError(f"{model} returned empty content")
    return answer.strip()


def image_prompt(color: str) -> list[dict]:
    image = Image.new("RGB", (384, 384), "white")
    ImageDraw.Draw(image).rectangle((32, 32, 352, 352), fill=color)
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
    return [
        {"type": "image_url", "image_url": {"url": uri}},
        {"type": "text", "text": "What color is the large square? Answer with one color."},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify both Ascend chat models over Xinference.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:10004")
    args = parser.parse_args()
    endpoint = args.endpoint.rstrip("/")
    with requests.Session() as session:
        text = ask(session, endpoint, "qwen3-0.6b-vllm", "What is the capital of China? Answer briefly.")
        print("Text:", text)
        if not re.search(r"\bbeijing\b", text, flags=re.I):
            raise RuntimeError("Expected Beijing in the text answer")
        for color in ("red", "blue"):
            answer = ask(session, endpoint, "tinyllava-qwen2.5-3b-vllm", image_prompt(color))
            print(f"Image ({color}):", answer)
            if not re.search(rf"\b{color}\b", answer, flags=re.I):
                raise RuntimeError(f"Expected the image answer to contain {color!r}")


if __name__ == "__main__":
    main()
