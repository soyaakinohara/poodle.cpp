<div align="center">

<img src="assets/poodle.jpg" alt="poodle.cpp mascot" width="380" style="border-radius: 16px;" />

# poodle.cpp

**Ultra-fast, native CUDA C++20 inference engine for Muse Glimmer 1.5 30B (Q4_K) + DFlash-2 + Vision (`mmproj`), purpose-built for NVIDIA Blackwell (`sm_120` / `sm_100`).**

[English](README.md) | [日本語](README_JA.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20Blackwell-76B900.svg)](#requirements)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6.svg)](#quick-start)

</div>

---

## Highlights

- **Purpose-Built for NVIDIA Blackwell (`SM 10.x / 12.x`)**: Hand-tuned FP8 E4M3 `cublasLt` prefill GEMMs, PTX `mma.sync.aligned.m16n8k32` INT8 Tensor Core Q4_K×Q8_1 kernels, and FlashAttention-2 MMA Split-KV kernels.
- **Single-GPU (`TP=1`) & Dual-GPU (`TP=2`)**: Runs on a single 32 GB Blackwell GPU (e.g., RTX 5090) or splits across 2× 16 GB Blackwell GPUs (e.g., 2× RTX 5060 Ti 16 GB) using double-buffered 4+1-bit Q5_0 DMA AllReduce.
- **Native DFlash-2 Speculative Decoding**: Full 5-layer DFlash-2 drafter + 16-token parallel verification inside CUDA Graphs, reaching **70–140+ t/s** on typical text/code and **340+ t/s** on structured bursts.
- **512K Context in Low VRAM & RAM**:
  - SWA layers (39 layers): 4096-slot FP16 ring buffer (`~82 MB/GPU`).
  - Global layers (13 layers, NoPE): 4-bit Q4_0 KV cache (`~1.09 GB/GPU` at 512K context).
  - Unmaps GGUF immediately after GPU upload — **~1.1 GB** actual process working set RAM during inference.
- **Bit-Exact Prefix Prompt Caching**: Automatic SWA + DFlash-2 VRAM snapshot & restore (`~0.2 ms`) for multi-turn agents (e.g. Hermes Agent, OpenWebUI), skipping redundant prefill on long conversation histories.
- **Native BF16 CUDA Vision (`mmproj`)**: Built-in 50-layer Muse Glimmer 1.5 ViT (`2D RoPE`, 32×32 window/global attention, 2×2 pixel-shuffle, 3-layer adapter MLP) running in native `CUDA_R_16BF`, compatible with OpenAI `image_url`.
- **Refusal Direction / Control Vector (`cvec`)**: Built-in orthogonal projection per layer, with automatic Hugging Face `.safetensors` / `.pt` / `.npy` / `.gguf` loader & converter.
- **OpenAI-Compatible Server + CLI Wizard + Live WebUI Dashboard**:
  - Full Muse Glimmer ATEM parser (reasoning `to=self`, commentary `to=commentary`, parallel/single tool calls `to=<tool>` in both batch and SSE streaming).
  - Interactive preset wizard (`poodle_launcher.py`) with Extra Sampling settings (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `max_tokens`, `dflash_always`), LAN/local toggle, and API key auth.
  - Real-time 250ms-refresh flat dark WebUI dashboard at `/dashboard` with per-second Prefill & Decode throughput charts.

---

## Benchmarks

> **Hardware**: 2× NVIDIA RTX 5060 Ti 16 GB (Blackwell `sm_120`, PCIe Gen4) | 80 GB System RAM | Windows 11 | CUDA 13.5  
> **Model**: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + Alesha refusal direction (`dose=1.0`) | **512K context** | Identical non-repetitive Japanese literature tokens (Aozora Bunko)

*(Live paired benchmark results comparing `poodle.cpp` vs `llama.cpp` across 4K / 20K / 100K and multi-turn tool-calling bursts will be updated here shortly.)*

---

## Requirements

- **GPU**: 1× or 2× **NVIDIA Blackwell GPU** (`SM 10.x` or `SM 12.x`, e.g. RTX 5060 Ti 16 GB ×2, RTX 5090 32 GB). Non-Blackwell GPUs are rejected at startup.
- **CUDA Toolkit**: CUDA 12.8+ / 13.x (`cudart`, `cublas`, `cublasLt`).
- **Python**: Python 3.10+ (for the OpenAI server, CLI wizard, and WebUI dashboard).
- **Optional Python packages** (recommended for fast Rust tokenization, Jinja2 chat templates, and Vision):
  ```bash
  pip install -r requirements.txt
  ```

---

## Quick Start

### Option 1: Prebuilt Windows Binaries (GitHub Releases)
1. Download `poodle.cpp-v0.1.0-win64-blackwell.zip` from [Releases](../../releases) and extract `poodle_engine.dll` & `poodle_cli.exe` into `build/`.
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the interactive CLI wizard & launcher:
   ```bash
   start_poodle_server.bat
   # or: python poodle_launcher.py
   ```
4. Open the WebUI Dashboard at `http://127.0.0.1:<port>/dashboard` and point your OpenAI client (Hermes Agent, OpenWebUI, etc.) to `http://127.0.0.1:<port>/v1`.

### Option 2: Build from Source (Windows)
Requires Visual Studio 2022/2026 (C++20) + CUDA Toolkit 12.8/13.x:
```cmd
build.cmd
```
This builds `build\poodle_engine.dll` and `build\poodle_cli.exe` targeting `sm_120` (override with `build.cmd -DCMAKE_CUDA_ARCHITECTURES=100` for datacenter Blackwell).

---

## CLI Server Usage (Direct)

```bash
python server.py \
  --model /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --dflash /path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj /path/to/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
  --cvec /path/to/refusal-direction.safetensors --cvec-dose 1.0 \
  --tokenizer-dir /path/to/tokenizer_dir \
  --tp 2 \
  --ctx 524288 \
  --dflash-always \
  --host 127.0.0.1 --port 47832
```

- Use `--tp 1` for single-GPU (e.g. RTX 5090 32 GB) or `--tp 2` for dual-GPU.
- Add `--api-key <secret>` to enable Bearer token authentication on `/v1/*`.
- Sampling defaults can be set via `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--max-tokens` (and overridden per request via the OpenAI API).

---

## License & Acknowledgments

Released under the **[MIT License](LICENSE)**.

`poodle.cpp` references the GGUF format, Q4_K / Q8_1 quantization block layouts, Muse Glimmer 1.5 / DFlash-2 / ATEM specifications, and multimodal vision preprocessing conventions from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT License, Copyright (c) 2023-2026 The ggml authors).
