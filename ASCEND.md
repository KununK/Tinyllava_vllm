# Ascend 910B2 deployment

This profile is for a single Ascend 910B2 (64 GiB), Linux aarch64, CANN
8.5.1 and NNAL ATB 8.5.1. The driver and firmware must already work.
It serves Qwen3-0.6B text and TinyLLaVA-Qwen2.5-3B text + one still
image through Xinference on the same NPU. Video, other cards, and
multi-NPU are outside this profile.

## Set up

Run on the Ascend host, inside its CANN runtime environment.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11

git clone --branch ascend --single-branch https://github.com/KununK/Tinyllava_vllm.git
cd Tinyllava_vllm
export UV_CACHE_DIR="$PWD/.uv-cache"
# Optional: use the CANN image's Python 3.11 instead of the uv-managed Python.
# export ASCEND_PYTHON=/path/to/python3.11
bash scripts/install_ascend.sh
source scripts/ascend_env.sh
source .venv-ascend/bin/activate
npu-smi info
python -c 'import torch, torch_npu; from vllm.platforms import current_platform; assert current_platform.device_type == "npu"; print(torch.npu.get_device_name(0))'
```

Do not use the CUDA `uv sync` lock for this environment. The installer builds
vLLM 0.18.0 without CUDA from a checksum-verified upstream tarball and installs
vLLM Ascend 0.18.0 and Xinference 2.9.0 with the checked-in ARM64 constraints.
It reconciles the OpenCV constraints
at build time for this text/still-image profile. It does not install or
upgrade the driver, CANN, or NNAL.

If CANN or ATB is installed elsewhere, set `TINYLLAVA_CANN_ROOT` or
`TINYLLAVA_NNAL_ATB_ROOT` to the directory containing its `set_env.sh`
before sourcing `scripts/ascend_env.sh`.

## Prepare the models

```bash
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/Qwen3-0.6B
```

Copy the **entire converted model directory**, including tokenizer and
processor configuration, from a machine where conversion has been done:

```bash
mkdir -p vllm_models
# Set SOURCE to your SSH alias. Change the path if your source layout differs.
SOURCE=BUAA_4090
scp -r "${SOURCE}:/data/HxProject/Tinyllava_vllm/vllm_models/tinyllava-qwen2.5-3b-llava-vllm" vllm_models/
python scripts/prepare_ascend_models.py
```

If the target cannot reach the source directly, run the copy from a machine
that can reach both, or stage the directory separately. You can also copy
the full Qwen3 snapshot with symlinks dereferenced into `models/Qwen3-0.6B`.
On a CUDA machine with the original repository environment, the converter
can rebuild the TinyLLaVA checkpoint before copying it. The Ascend preparation
command only writes compatible metadata and symlinks to the original weights;
keep both directories, and do not modify the migrated checkpoint in place.

## Start and verify

Open a shell in the checkout and activate both environments again if needed.

```bash
source scripts/ascend_env.sh
source .venv-ascend/bin/activate
python run/deploy_multi_models.py --config run/models.ascend.json
python run/test_ascend.py
python run/chat_switch.py --config run/models.ascend.json
```

The smoke test checks a text answer and two images with different colors.
In the chat shell use `/model qwen2.5-3b` and `/image /path/to/image.png`
to send an image. The API is `http://127.0.0.1:10004/v1/chat/completions`
with `model` set to `qwen3-0.6b-vllm` or `tinyllava-qwen2.5-3b-vllm`.
The `gpu_idx` field is reused by Xinference: `0` is the first device
visible to TorchNPU, not necessarily the physical ID printed by `npu-smi`.

Read `run/logs/xinference-ascend.log` for startup or model errors; expect
`device_config=npu` in vLLM's engine logs. To stop:

```bash
python run/deploy_multi_models.py --config run/models.ascend.json --stop-server
```
