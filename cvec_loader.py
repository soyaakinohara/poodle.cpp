#!/usr/bin/env python3
"""Auto-recognition & converter for Hugging Face refusal-direction / control-vector files.

Supports:
  - .gguf (used directly)
  - .safetensors (pure-Python parser, zero external deps!)
  - .pt / .pth / .bin (PyTorch tensor or state_dict, if torch is installed)
  - .npy / .npz (NumPy array, if numpy is installed)
  - Directory containing any of the above files

Outputs a cached GGUF v3 file with 51 F32 tensors named `direction.1` .. `direction.51`
of shape [6656], directly loadable by glimmer_engine.dll.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HIDDEN_DIM = 6656
NUM_LAYERS = 52
EXPECTED_DIRS = 51  # layers 1..51


def clean_user_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def _bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    n = len(raw) // 2
    u16 = struct.unpack(f"<{n}H", raw)
    u32 = [(x << 16) for x in u16]
    return struct.pack(f"<{n}I", *u32)


def _f16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}e", raw)
    return struct.pack(f"<{n}f", *vals)


def _dtype_to_f32_bytes(raw: bytes, dtype: str) -> bytes:
    d = dtype.upper()
    if d in ("F32", "FLOAT32"):
        return raw
    if d in ("BF16", "BFLOAT16"):
        return _bf16_bytes_to_f32_bytes(raw)
    if d in ("F16", "FLOAT16"):
        return _f16_bytes_to_f32_bytes(raw)
    if d in ("F64", "FLOAT64"):
        n = len(raw) // 8
        vals = struct.unpack(f"<{n}d", raw)
        return struct.pack(f"<{n}f", *vals)
    raise ValueError(f"Unsupported tensor dtype for control vector: {dtype}")


def _extract_layer_index(key: str) -> Optional[int]:
    # Matches: direction.12, layers.12, blk.12, layer_12, 12, etc.
    nums = re.findall(r"\d+", key)
    if not nums:
        return None
    return int(nums[-1])


def _load_from_safetensors(path: str) -> Dict[int, bytes]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len

        tensors: Dict[int, bytes] = {}
        single_2d: Optional[Tuple[List[int], str, Tuple[int, int]]] = None

        for key, meta in header.items():
            if key == "__metadata__":
                continue
            shape = list(meta["shape"])
            dtype = meta["dtype"]
            off0, off1 = meta["data_offsets"]
            if len(shape) == 2 and shape[1] == HIDDEN_DIM and shape[0] in (EXPECTED_DIRS, NUM_LAYERS):
                single_2d = (shape, dtype, (off0, off1))
                continue
            if len(shape) == 1 and shape[0] == HIDDEN_DIM:
                idx = _extract_layer_index(key)
                if idx is not None and 1 <= idx <= EXPECTED_DIRS:
                    f.seek(data_offset + off0)
                    raw = f.read(off1 - off0)
                    tensors[idx] = _dtype_to_f32_bytes(raw, dtype)

        if len(tensors) == EXPECTED_DIRS:
            return tensors

        if single_2d is not None:
            shape, dtype, (off0, off1) = single_2d
            f.seek(data_offset + off0)
            raw = f.read(off1 - off0)
            f32_all = _dtype_to_f32_bytes(raw, dtype)
            row_bytes = HIDDEN_DIM * 4
            start_row = 1 if shape[0] == NUM_LAYERS else 0
            out: Dict[int, bytes] = {}
            for i in range(EXPECTED_DIRS):
                r = start_row + i
                out[i + 1] = f32_all[r * row_bytes : (r + 1) * row_bytes]
            return out

    raise ValueError(
        f"Could not find 51 direction vectors of dim {HIDDEN_DIM} in safetensors: {path} "
        f"(found {len(tensors)} 1D vectors)"
    )


def _load_from_torch(path: str) -> Dict[int, bytes]:
    import torch  # type: ignore

    obj = torch.load(path, map_location="cpu", weights_only=True)
    tensors: Dict[int, bytes] = {}

    if isinstance(obj, torch.Tensor):
        t = obj.detach().to(torch.float32).contiguous()
        if t.ndim == 2 and t.shape[1] == HIDDEN_DIM and t.shape[0] in (EXPECTED_DIRS, NUM_LAYERS):
            start_row = 1 if t.shape[0] == NUM_LAYERS else 0
            for i in range(EXPECTED_DIRS):
                tensors[i + 1] = t[start_row + i].numpy().tobytes()
            return tensors
    elif isinstance(obj, dict):
        # Unwrap nested state_dict if needed
        if len(obj) == 1 and isinstance(next(iter(obj.values())), dict):
            obj = next(iter(obj.values()))
        for key, val in obj.items():
            if not isinstance(val, torch.Tensor):
                continue
            t = val.detach().to(torch.float32).contiguous()
            if t.ndim == 2 and t.shape[1] == HIDDEN_DIM and t.shape[0] in (EXPECTED_DIRS, NUM_LAYERS):
                start_row = 1 if t.shape[0] == NUM_LAYERS else 0
                for i in range(EXPECTED_DIRS):
                    tensors[i + 1] = t[start_row + i].numpy().tobytes()
                return tensors
            if t.ndim == 1 and t.shape[0] == HIDDEN_DIM:
                idx = _extract_layer_index(str(key))
                if idx is not None and 1 <= idx <= EXPECTED_DIRS:
                    tensors[idx] = t.numpy().tobytes()
        if len(tensors) == EXPECTED_DIRS:
            return tensors

    raise ValueError(f"Could not extract 51x{HIDDEN_DIM} refusal directions from PyTorch file: {path}")


def _load_from_numpy(path: str) -> Dict[int, bytes]:
    import numpy as np  # type: ignore

    obj = np.load(path, allow_pickle=False)
    tensors: Dict[int, bytes] = {}
    if isinstance(obj, np.ndarray):
        arr = obj.astype(np.float32, copy=False)
        if arr.ndim == 2 and arr.shape[1] == HIDDEN_DIM and arr.shape[0] in (EXPECTED_DIRS, NUM_LAYERS):
            start_row = 1 if arr.shape[0] == NUM_LAYERS else 0
            for i in range(EXPECTED_DIRS):
                tensors[i + 1] = np.ascontiguousarray(arr[start_row + i]).tobytes()
            return tensors
    else:
        for key in obj.files:
            arr = obj[key].astype(np.float32, copy=False)
            if arr.ndim == 2 and arr.shape[1] == HIDDEN_DIM and arr.shape[0] in (EXPECTED_DIRS, NUM_LAYERS):
                start_row = 1 if arr.shape[0] == NUM_LAYERS else 0
                for i in range(EXPECTED_DIRS):
                    tensors[i + 1] = np.ascontiguousarray(arr[start_row + i]).tobytes()
                return tensors
            if arr.ndim == 1 and arr.shape[0] == HIDDEN_DIM:
                idx = _extract_layer_index(str(key))
                if idx is not None and 1 <= idx <= EXPECTED_DIRS:
                    tensors[idx] = np.ascontiguousarray(arr).tobytes()
        if len(tensors) == EXPECTED_DIRS:
            return tensors
    raise ValueError(f"Could not extract 51x{HIDDEN_DIM} refusal directions from NumPy file: {path}")


def write_cvec_gguf(directions: Dict[int, bytes], out_path: str) -> str:
    """Write a standard GGUF v3 control-vector file with F32 tensors direction.1..direction.51."""
    keys = sorted(directions.keys())
    n_tensors = len(keys)
    alignment = 32

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Minimal metadata: general.architecture = "controlvector"
    kv_entries = [
        pack_str("general.architecture") + struct.pack("<I", 8) + pack_str("controlvector"),
    ]

    # Build header + tensor infos
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, n_tensors, len(kv_entries))
    for kv in kv_entries:
        header += kv

    offset = 0
    for idx in keys:
        name = f"direction.{idx}"
        data = directions[idx]
        assert len(data) == HIDDEN_DIM * 4
        header += pack_str(name)
        header += struct.pack("<I", 1)           # n_dims = 1
        header += struct.pack("<Q", HIDDEN_DIM)  # dim[0] = 6656
        header += struct.pack("<I", 0)           # GGML_TYPE_F32 = 0
        header += struct.pack("<Q", offset)
        offset += len(data)

    # Align data section to 32 bytes
    pad = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for idx in keys:
            f.write(directions[idx])
    return out_path


def find_cvec_in_dir(dir_path: str) -> Optional[str]:
    p = Path(dir_path)
    if not p.is_dir():
        return None
    exts = (".gguf", ".safetensors", ".pt", ".pth", ".bin", ".npy", ".npz")
    candidates = []
    for f in p.iterdir():
        if f.is_file() and f.suffix.lower() in exts:
            low = f.name.lower()
            score = 0
            if any(k in low for k in ("refusal", "direction", "cvec", "alesha", "ablit", "ortho")):
                score += 10
            if f.suffix.lower() == ".gguf":
                score += 5
            elif f.suffix.lower() == ".safetensors":
                score += 4
            candidates.append((score, f.stat().st_size, str(f)))
    # Filter out huge multi-GB model files (> 100 MB)
    candidates = [c for c in candidates if c[1] < 100 * 1024 * 1024]
    if not candidates:
        return None
    candidates.sort(key=lambda x: (-x[0], x[1]))
    return candidates[0][2]


def resolve_cvec_path(raw_path: str, cache_dir: Optional[str] = None) -> str:
    """Resolve user-supplied HF file/folder into a GGUF path ready for glimmer_engine.dll."""
    path = clean_user_path(raw_path)
    if not path:
        return ""
    if os.path.isdir(path):
        found = find_cvec_in_dir(path)
        if not found:
            raise FileNotFoundError(f"No control-vector / refusal-direction file found in folder: {path}")
        path = found
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Control-vector file not found: {path}")

    ext = Path(path).suffix.lower()
    if ext == ".gguf":
        return path

    # Convert HF safetensors / pt / npy -> cached GGUF v3
    st = os.stat(path)
    sig = hashlib.sha1(f"{os.path.abspath(path)}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:12]
    if cache_dir is None:
        cache_dir = str(Path(__file__).resolve().parent / ".cvec_cache")
    out_gguf = os.path.join(cache_dir, f"{Path(path).stem}_{sig}.gguf")
    if os.path.isfile(out_gguf):
        return out_gguf

    print(f"[cvec] Auto-converting HF control vector ({ext}) -> GGUF: {path}")
    if ext == ".safetensors":
        dirs = _load_from_safetensors(path)
    elif ext in (".pt", ".pth", ".bin"):
        dirs = _load_from_torch(path)
    elif ext in (".npy", ".npz"):
        dirs = _load_from_numpy(path)
    else:
        raise ValueError(f"Unsupported control-vector format '{ext}': {path}")

    write_cvec_gguf(dirs, out_gguf)
    print(f"[cvec] Cached GGUF ready ({len(dirs)} layers): {out_gguf}")
    return out_gguf
