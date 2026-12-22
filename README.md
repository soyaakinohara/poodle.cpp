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
> **Model**: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | **512K context** (`Q4_0` KV cache on both engines) | Identical non-repetitive Japanese literature tokens (Aozora Bunko)

### 1. Long-Context Prefill & Decode (512K Context Loaded)

| Prompt Length | Metric | `poodle.cpp` | `llama.cpp` | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **4K** (4,096 tok) | Prefill | **1,599.6 t/s** (2.56s) | 1,038.1 t/s (3.95s) | **1.54×** |
| | Decode | **39.21 t/s** (42.3 ms/step) | 32.46 t/s (69.7 ms/step) | **1.21×** |
| **20K** (20,480 tok) | Prefill | **1,610.1 t/s** (12.72s) | 1,339.9 t/s (15.28s) | **1.20×** |
| | Decode | **51.06 t/s** (45.1 ms/step) | 31.71 t/s (69.3 ms/step) | **1.61×** |
| **100K** (102,400 tok) | Prefill | **1,245.5 t/s** (82.22s) | 1,168.9 t/s (87.60s) | **1.07×** |
| | Decode | **49.17 t/s** (52.2 ms/step) | 31.65 t/s (79.1 ms/step) | **1.55×** |

### 2. Memory Footprint (512K Context Loaded, 4K → 100K Active)

| Resource | `poodle.cpp` | `llama.cpp` | Difference |
| :--- | :---: | :---: | :---: |
| **System RAM** (machine total used) | **13.5 – 14.1 GB** (17.0 – 17.6%) | 31.4 – 32.6 GB (39.3 – 40.9%) | **−18.2 GB (−56%)** |
| **GPU 0 VRAM** (16 GB) | **13.2 GB** (82.7 – 83.1%) | 15.2 – 15.5 GB (95.3 – 97.2%) | **−2.2 GB** |
| **GPU 1 VRAM** (16 GB) | **8.8 GB** (55.4%) | 10.5 – 10.8 GB (66.2 – 67.9%) | **−2.0 GB** |
| **Total VRAM** | **22.0 GB** | 26.3 GB | **−4.3 GB** |

### 3. Agent Tool-Calling Multi-Turn Burst (18K Base + 8 Short Round-Trips)

Simulates a real autonomous coding agent (e.g. Hermes Agent) executing 7 consecutive tool calls and a final summary turn over an 18K-token system/document context with prefix prompt caching enabled:

| Metric | `poodle.cpp` | `llama.cpp` | Speedup |
| :--- | :---: | :---: | :---: |
| **Turn 1 Cold Prefill** (18,283 tok) | **11,978 ms** | 13,341 ms | **1.11×** |
| **Cached Turn Prefill Avg** (Turns 2–8) | **272.7 ms** | 292.2 ms | **1.07×** |
| **Average Decode Speed** (8 turns) | **179.49 t/s** | 122.62 t/s | **1.46×** |
| **Peak Decode Speed** (burst max) | **264.18 t/s** | 160.09 t/s | **1.65×** |
| **Tool Calls Emitted** | **7 / 7** | 7 / 7 | 100% parity |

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
1. Clone this repository:
   ```bash
   git clone https://github.com/soyaakinohara/poodle.cpp.git
   cd poodle.cpp
   ```
2. Download `poodle.cpp-v0.1.0-win64-blackwell.zip` from [Releases](../../releases) and extract `poodle_engine.dll` & `poodle_cli.exe` into `build/`.
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the interactive CLI wizard & launcher:
   ```bash
   start_poodle_server.bat
   # or: python poodle_launcher.py
   ```
5. Open the WebUI Dashboard at `http://127.0.0.1:<port>/dashboard` and point your OpenAI client (Hermes Agent, OpenWebUI, etc.) to `http://127.0.0.1:<port>/v1`.

### Option 2: Build from Source (Windows)
Requires Visual Studio 2022/2026 (C++20) + CUDA Toolkit 12.8/13.x:
```cmd
git clone https://github.com/soyaakinohara/poodle.cpp.git
cd poodle.cpp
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

Released under the **[MIT License](LICENSE)** (see also [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

`poodle.cpp` references the GGUF format, Q4_K / Q8_1 quantization block layouts, Muse Glimmer 1.5 / DFlash-2 / ATEM specifications, and multimodal vision preprocessing conventions from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT License, Copyright (c) 2023-2026 The ggml authors).
