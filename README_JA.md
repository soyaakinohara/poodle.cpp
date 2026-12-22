<div align="center">

<img src="assets/poodle.jpg" alt="poodle.cpp mascot" width="380" style="border-radius: 16px;" />

# poodle.cpp

**NVIDIA Blackwell (`sm_120` / `sm_100`) 専用に極限最適化した、Muse Glimmer 1.5 30B (Q4_K) + DFlash-2 + Vision (`mmproj`) 向けネイティブ CUDA C++20 推論エンジン**

[English](README.md) | [日本語](README_JA.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20Blackwell-76B900.svg)](#動作環境)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6.svg)](#クイックスタート)

</div>

---

## 主な特徴

- **NVIDIA Blackwell (`SM 10.x / 12.x`) 特化設計**: FP8 E4M3 `cublasLt` Prefill GEMM、手書き PTX `mma.sync.aligned.m16n8k32` INT8 Tensor Core Q4_K×Q8_1 カーネル、FlashAttention-2 MMA Split-KV カーネルを搭載。
- **シングル GPU (`TP=1`) & デュアル GPU (`TP=2`) 両対応**: RTX 5090 (32 GB) などの単体 GPU モードと、RTX 5060 Ti 16 GB ×2 などの 2 GPU Tensor Parallel モード（ダブルバッファ 4+1-bit Q5_0 DMA AllReduce）を切り替え可能。
- **ネイティブ DFlash-2 投機的デコード**: 5層 DFlash-2 ドラフター＋16トークン一括検証を CUDA Graph 化。通常文章で **70〜140+ t/s**、定型・構造化出力では **340+ t/s** の瞬間火力を発揮。
- **512K コンテキストを省 VRAM・省 RAM で実現**:
  - SWA 層（39層）: 4096 スロット FP16 リングバッファ（`~82 MB/GPU`）。
  - Global 層（13層・NoPE）: 4-bit Q4_0 KV キャッシュ（512K コンテキスト時でも `~1.09 GB/GPU`）。
  - GPU 転送完了後に GGUF のファイルマップを即解放するため、推論中の実物理 RAM（Working Set）は **約 1.1 GB** のみ。
- **ビット一致プロンプトキャッシュ（Prefix KV Cache Reuse）**: SWA + DFlash-2 の VRAM スナップショット復元（`~0.2 ms`）により、Hermes Agent などのマルチターン会話で過去コンテキストの再 Prefill を完全スキップ。
- **ネイティブ BF16 CUDA Vision (`mmproj`)**: Muse Glimmer 1.5 の 50層 ViT（2D RoPE・32×32 ウィンドウ/グローバル Attention・2×2 Pixel-Shuffle・3層アダプタ MLP）を `CUDA_R_16BF` で完全ネイティブ実装。OpenAI 互換の `image_url` にそのまま対応。
- **Refusal Direction / Control Vector (`cvec`)**: 各層での直交射影（Orthogonal Projection）をネイティブ統合。Hugging Face の `.safetensors` / `.pt` / `.npy` / `.gguf` をそのまま認識・自動変換。
- **OpenAI 互換サーバー + 対話ウィザード + リアルタイム WebUI ダッシュボード**:
  - Muse Glimmer ATEM パーサー完全対応（`to=self` 思考、`to=commentary` 途中発言、`to=<tool>` ツール呼び出し、バッチ＆SSE ストリーミング）。
  - プリセット管理ウィザード（`poodle_launcher.py`）でモデルパス・GPU 枚数・ローカル/外部公開・ポート・API キー・Extra Sampling 設定（`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `max_tokens`, `dflash_always`）をまとめて保存可能。
  - `/dashboard` で 250ms 更新のフラットデザイン WebUI ダッシュボード（毎秒 Prefill / Decode t/s 折れ線グラフ・VRAM/RAM・リクエスト履歴）を表示。

---

## ベンチマーク

> **測定環境**: NVIDIA RTX 5060 Ti 16 GB ×2 (Blackwell `sm_120`, PCIe Gen4) | System RAM 80 GB | Windows 11 | CUDA 13.5  
> **モデル**: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | **512K コンテキスト**（両エンジンとも `Q4_0` KV キャッシュ） | 同一の非反復日本語長文（青空文庫）

### 1. 長文コンテキスト Prefill & Decode（512K コンテキスト読み込み済み）

| プロンプト長 | 項目 | `poodle.cpp` | `llama.cpp` | 倍率 |
| :--- | :--- | :---: | :---: | :---: |
| **4K** (4,096 tok) | Prefill | **1,599.6 t/s** (2.56s) | 1,038.1 t/s (3.95s) | **1.54×** |
| | Decode | **39.21 t/s** (42.3 ms/step) | 32.46 t/s (69.7 ms/step) | **1.21×** |
| **20K** (20,480 tok) | Prefill | **1,610.1 t/s** (12.72s) | 1,339.9 t/s (15.28s) | **1.20×** |
| | Decode | **51.06 t/s** (45.1 ms/step) | 31.71 t/s (69.3 ms/step) | **1.61×** |
| **100K** (102,400 tok) | Prefill | **1,245.5 t/s** (82.22s) | 1,168.9 t/s (87.60s) | **1.07×** |
| | Decode | **49.17 t/s** (52.2 ms/step) | 31.65 t/s (79.1 ms/step) | **1.55×** |

### 2. メモリ使用量（512K コンテキスト読み込み時、4K → 100K 実行中）

| リソース | `poodle.cpp` | `llama.cpp` | 削減量 |
| :--- | :---: | :---: | :---: |
| **メインメモリ (RAM)**（システム全体） | **13.5 – 14.1 GB** (17.0 – 17.6%) | 31.4 – 32.6 GB (39.3 – 40.9%) | **−18.2 GB (−56%)** |
| **GPU 0 VRAM** (16 GB) | **13.2 GB** (82.7 – 83.1%) | 15.2 – 15.5 GB (95.3 – 97.2%) | **−2.2 GB** |
| **GPU 1 VRAM** (16 GB) | **8.8 GB** (55.4%) | 10.5 – 10.8 GB (66.2 – 67.9%) | **−2.0 GB** |
| **合計 VRAM** | **22.0 GB** | 26.3 GB | **−4.3 GB** |

### 3. エージェント・ツール呼び出し多往復バースト（18K ベース + 短文 8 往復）

Hermes Agent 等の実運用を想定し、18K トークンのシステム＋ドキュメント文脈上で 7 連続のツール呼び出し＋最終要約（計 8 ターン）をプロンプトキャッシュ有効で実行した計測結果です：

| 指標 | `poodle.cpp` | `llama.cpp` | 倍率 |
| :--- | :---: | :---: | :---: |
| **Turn 1 初回 Prefill** (18,283 tok) | **11,978 ms** | 13,341 ms | **1.11×** |
| **キャッシュ効き時 Prefill 平均** (Turn 2–8) | **272.7 ms** | 292.2 ms | **1.07×** |
| **平均 Decode 速度** (全 8 ターン) | **179.49 t/s** | 122.62 t/s | **1.46×** |
| **最大 Decode 速度（瞬間最高値）** | **264.18 t/s** | 160.09 t/s | **1.65×** |
| **ツール呼び出し成功数** | **7 / 7** | 7 / 7 | 100% 一致 |

---

## 動作環境

- **GPU**: **NVIDIA Blackwell 世代 GPU** 1枚 または 2枚（`SM 10.x` / `SM 12.x`、例: RTX 5060 Ti 16 GB ×2、RTX 5090 32 GB）。Blackwell 以外の世代の GPU は起動時にエラーで停止します。
- **CUDA Toolkit**: CUDA 12.8+ / 13.x（`cudart`, `cublas`, `cublasLt`）。
- **Python**: Python 3.10 以上（OpenAI 互換サーバー・ウィザード・WebUI ダッシュボード用）。
- **推奨 Python パッケージ**（高速 Rust トークナイザ・Jinja2 テンプレート・Vision 画像読み込み用）:
  ```bash
  pip install -r requirements.txt
  ```

---

## クイックスタート

### 方法 1: ビルド済み Windows バイナリを使う（GitHub Releases）
1. このリポジトリをクローンします：
   ```bash
   git clone https://github.com/soyaakinohara/poodle.cpp.git
   cd poodle.cpp
   ```
2. [Releases](../../releases) から `poodle.cpp-v0.1.0-win64-blackwell.zip` をダウンロードし、`poodle_engine.dll` と `poodle_cli.exe` を `build/` フォルダへ展開します。
3. Python 依存パッケージをインストールします：
   ```bash
   pip install -r requirements.txt
   ```
4. 対話式ウィザード＆ランチャーを起動します：
   ```bash
   start_poodle_server.bat
   # または: python poodle_launcher.py
   ```
5. ブラウザで `http://127.0.0.1:<port>/dashboard` を開き、Hermes Agent や OpenWebUI の OpenAI Base URL に `http://127.0.0.1:<port>/v1` を設定すれば完了です。

### 方法 2: ソースコードからビルドする（Windows）
Visual Studio 2022/2026（C++20）と CUDA Toolkit 12.8/13.x が必要です：
```cmd
git clone https://github.com/soyaakinohara/poodle.cpp.git
cd poodle.cpp
build.cmd
```
`build\poodle_engine.dll` と `build\poodle_cli.exe` が `sm_120` 向けにビルドされます（データセンター Blackwell 向けは `build.cmd -DCMAKE_CUDA_ARCHITECTURES=100`）。

---

## サーバー直接起動オプション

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

- `--tp 1` でシングル GPU（RTX 5090 等）、`--tp 2` でデュアル GPU。
- `--api-key <secret>` で `/v1/*` に Bearer 認証を有効化。
- `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--max-tokens` でデフォルトのサンプリング設定を指定可能（API リクエスト単位での上書きにも対応）。

---

## ライセンス・謝辞

**[MIT License](LICENSE)** のもとで公開しています（サードパーティ表記は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照）。

`poodle.cpp` は GGUF コンテナ仕様、Q4_K / Q8_1 量子化ブロックレイアウト、Muse Glimmer 1.5 / DFlash-2 / ATEM 仕様、およびマルチモーダル前処理仕様において [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)（MIT License, Copyright (c) 2023-2026 The ggml authors）を参考にしています。
