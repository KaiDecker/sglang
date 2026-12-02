# SGLang #44855 CUDA Graph probe

This probe runs Qwen3-0.6B through SGLang Engine on one NVIDIA GPU. An opt-in plugin registers a test radix cache backend. The callback creates a CUDA tensor, then the model's decode forward increments it inside capture. The plugin checks that every replay increments the same tensor without re-entering the Python forward. It compares greedy token IDs and token log probabilities against eager decode and runs the default backend as a control. Its Python instrumentation synchronizes CUDA to check the tensor value. These measurements do not benchmark performance.

## Set up

Use Linux or WSL2, Bash, Python 3.12, a CUDA 13-compatible NVIDIA driver, `nvidia-smi`, Git, a C++ compiler, and an SGLang development environment. The logs used an RTX 4060, driver 616.56, Python 3.12.16, PyTorch 2.14.1+cu130, Triton 3.8.0, FlashInfer 0.7.5.post1, sglang-kernel 0.4.11, and Transformers 5.19.0. Follow the [SGLang source installation guide](https://docs.sglang.io/docs/get-started/install#method-2-from-source) for the editable installation, including Rust. The bundled requirements record the Python runtime packages. Use a fresh virtual environment to avoid loading unrelated plugins.

Use the patch included in the probe directory. Prepare two Git working trees, one at the base and one with the patch applied. The final base is `fe3a6783033dc51eda59a6e62dd64e353b0b0a06`.

```bash
# Run from the extracted probe directory.
probe_dir="$PWD"
base=fe3a6783033dc51eda59a6e62dd64e353b0b0a06
git clone https://github.com/sgl-project/sglang.git baseline
git -C baseline checkout --detach "$base"
git -C baseline worktree add --detach ../candidate "$base"
git -C candidate apply "$probe_dir/sglang-44855.patch"

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
# Run this after making Cargo available as described in the source guide.
python -m pip install -e baseline/python
python -m pip install "$probe_dir"

hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir qwen3-0.6b \
  --include config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors
printf '%s  %s\n' \
  f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b \
  qwen3-0.6b/model.safetensors | sha256sum -c -
```

The runner honors `CUDA_HOME`. With the CUDA wheels in the virtual environment, it defaults to the installed `nvidia/cu13` directory. If those wheels provide a versioned runtime library under `lib/` and the SGLang JIT linker asks for `lib64/-lcudart`, create the links inside that virtual environment.

```bash
cuda="$(python -c 'from pathlib import Path; import sysconfig; print(Path(sysconfig.get_path("purelib")) / "nvidia/cu13")')"
test -f "$cuda/lib/libcudart.so.13"
test -e "$cuda/lib/libcudart.so" || ln -s libcudart.so.13 "$cuda/lib/libcudart.so"
test -e "$cuda/lib64" || ln -s lib "$cuda/lib64"
```

## Run

```bash
bash run.sh baseline candidate qwen3-0.6b results
```

Each phase loads the same FP16 model with Triton attention, TP=1, eager prefill, and at most one concurrent request. The three graph phases use full decode graphs with capture batch size 1. The eager phase selects the test backend and disables decode graphs. Each phase generates eight tokens per prompt for two fixed prompts.

The expected comparison shows 14 decode replays in each graph phase and zero in the eager phase. All generated token IDs should match. The comparator permits a maximum absolute log probability difference of 0.03. The recorded RTX 4060 runs showed 0.0. The graph phase logs preparation before capture, followed by factory construction. Its 14 replays each prove one increment of the captured CUDA tensor. Memory sampling is device-wide and includes any other processes.

The `logs/` directories contain captured stdout and stderr, completion JSON, and raw device memory samples. Path fragments identifying local checkouts, the workstation, or user directories are replaced with labels. The evidence is limited to single-device dense decode and the isolated test backend.
