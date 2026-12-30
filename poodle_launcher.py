#!/usr/bin/env python3
"""Interactive CLI Wizard & Preset Manager for poodle.cpp.

Features:
  - Paste / drag-and-drop model paths (auto-strips surrounding quotes & validates size)
  - Optional DFlash-2 drafter, optional HF refusal-direction (.gguf/.safetensors/.pt/.npy/folder), optional mmproj
  - Local-only (127.0.0.1) vs LAN/External (0.0.0.0), Port, Optional API Key (with `gen` generator)
  - Extra Settings section for default sampling & generation parameters (temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, dflash_always)
  - Named presets saved in presets.json (launch, create, edit, delete)
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent
PRESETS_PATH = BASE_DIR / "presets.json"
SERVER_PY = BASE_DIR / "server.py"

sys.path.insert(0, str(BASE_DIR))
from cvec_loader import clean_user_path, find_cvec_in_dir, resolve_cvec_path


def _fmt_size(path: str) -> str:
    try:
        sz = os.path.getsize(path)
        if sz >= 1024 ** 3:
            return f"{sz / (1024 ** 3):.2f} GB"
        if sz >= 1024 ** 2:
            return f"{sz / (1024 ** 2):.1f} MB"
        return f"{sz / 1024:.1f} KB"
    except OSError:
        return "?"


def _auto_find_tokenizer_dir(model_path: str) -> str:
    if model_path:
        mp = Path(model_path)
        parent = mp.parent if mp.is_file() else mp
        if (parent / "tokenizer.json").is_file():
            return str(parent)
        if parent.is_dir():
            for sub in parent.iterdir():
                if sub.is_dir() and (sub / "tokenizer.json").is_file():
                    return str(sub)
    return ""


def _auto_find_dflash(model_path: str) -> str:
    if model_path:
        parent = Path(model_path).parent
        if parent.is_dir():
            for f in parent.iterdir():
                if f.is_file() and f.suffix.lower() == ".gguf" and "dflash" in f.name.lower():
                    return str(f)
    return ""


def _auto_find_mmproj(model_path: str) -> str:
    if model_path:
        parent = Path(model_path).parent
        if parent.is_dir():
            for f in parent.iterdir():
                if f.is_file() and f.suffix.lower() == ".gguf" and "mmproj" in f.name.lower():
                    return str(f)
    return ""


def _detect_gpu_count() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            timeout=3,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        n = len([l for l in out.strip().splitlines() if l.strip()])
        return 2 if n >= 2 else 1
    except Exception:
        return 1


def _auto_find_cvec(model_path: str) -> str:
    if model_path:
        found = find_cvec_in_dir(str(Path(model_path).parent))
        if found:
            return found
    return ""


def load_presets() -> Dict[str, Dict[str, Any]]:
    if PRESETS_PATH.is_file():
        try:
            with open(PRESETS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception as exc:
            print(f"[warning] Failed to read presets.json: {exc}")
    return {}


def save_presets(presets: Dict[str, Dict[str, Any]]) -> None:
    with open(PRESETS_PATH, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2, ensure_ascii=False)


def _prompt_line(label: str, default: str = "") -> str:
    hint = f" [{default}]" if default != "" else ""
    val = input(f"  {label}{hint}: ").strip()
    return val if val != "" else default


def _prompt_float(label: str, default: float) -> float:
    raw = _prompt_line(label, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


def _prompt_int(label: str, default: int) -> int:
    raw = _prompt_line(label, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _prompt_optional_path(label: str, default: str = "", allow_dir: bool = False) -> str:
    hint = f" [{default}] (Enter=keep, 'none'=disable)" if default else " (optional, Enter=skip)"
    while True:
        raw = input(f"  {label}{hint}: ").strip()
        if not raw:
            return default
        if raw.lower() in ("none", "off", "null", "-"):
            return ""
        p = clean_user_path(raw)
        if os.path.isfile(p) or (allow_dir and os.path.isdir(p)):
            info = f"({_fmt_size(p)})" if os.path.isfile(p) else "(directory)"
            print(f"    -> OK: {p} {info}")
            return p
        print(f"    [!] Path not found: {p} (please try again)")


def run_wizard(
    existing: Optional[Dict[str, Any]] = None,
    default_name: str = "",
) -> Optional[tuple[str, Dict[str, Any]]]:
    base = dict(existing or {})
    print("\n============================================================")
    print("  poodle.cpp Preset Setup Wizard")
    print("  Tip: You can paste or drag-and-drop file paths directly.")
    print("============================================================")

    name = _prompt_line("Preset Name", default_name or "default")
    if not name:
        print("Cancelled.")
        return None

    # 1. Main Model GGUF (required)
    cur_model = base.get("model", "")
    while True:
        hint = f" [{cur_model}]" if cur_model else ""
        raw = input(f"  1) Main Model GGUF path (required){hint}: ").strip()
        p = clean_user_path(raw) if raw else cur_model
        if p and os.path.isfile(p):
            print(f"    -> OK: {p} ({_fmt_size(p)})")
            model_path = p
            break
        print(f"    [!] File not found: {p}")

    # 2. Optional Tokenizer directory (leave blank to read directly from GGUF)
    auto_tok = base.get("tokenizer_dir") if existing is not None else _auto_find_tokenizer_dir(model_path)
    while True:
        hint = f" [{auto_tok}]" if auto_tok else " [from GGUF]"
        raw = input(f"  2) Tokenizer directory (optional; Enter = read from GGUF, '-' = clear){hint}: ").strip()
        if raw == "-":
            tokenizer_dir = ""
            print("    -> OK: reading tokenizer directly from GGUF")
            break
        p = clean_user_path(raw) if raw else (auto_tok or "")
        if not p:
            tokenizer_dir = ""
            print("    -> OK: reading tokenizer directly from GGUF")
            break
        if os.path.isfile(p) and Path(p).name == "tokenizer.json":
            p = str(Path(p).parent)
        if os.path.isfile(os.path.join(p, "tokenizer.json")):
            print(f"    -> OK: {p}")
            tokenizer_dir = p
            break
        print(f"    [!] tokenizer.json not found in: {p}")

    # 3. Optional DFlash-2 drafter
    auto_df = base.get("dflash", _auto_find_dflash(model_path) if existing is None else "")
    dflash_path = _prompt_optional_path("3) DFlash-2 Drafter GGUF", auto_df)

    # 4. Optional Control Vector / Refusal Direction
    auto_cv = base.get("cvec", _auto_find_cvec(model_path) if existing is None else "")
    cvec_path = ""
    while True:
        raw_cv = _prompt_optional_path(
            "4) Control Vector / Refusal Direction (.gguf/.safetensors/.pt/.npy or folder)",
            auto_cv,
            allow_dir=True,
        )
        if not raw_cv:
            cvec_path = ""
            break
        try:
            resolved = resolve_cvec_path(raw_cv)
            print(f"    -> Validated control vector: {resolved}")
            cvec_path = raw_cv
            break
        except Exception as exc:
            print(f"    [!] Failed to load/convert control vector: {exc}")
            auto_cv = ""

    cvec_dose = float(base.get("cvec_dose", 1.0)) if cvec_path else 0.0
    if cvec_path:
        cvec_dose = _prompt_float("   Control Vector Dose (default 1.0)", cvec_dose or 1.0)

    # 5. Optional mmproj (Vision)
    auto_mm = base.get("mmproj", _auto_find_mmproj(model_path) if existing is None else "")
    mmproj_path = _prompt_optional_path("5) mmproj GGUF (optional, Vision support)", auto_mm)

    # 6. GPU Count (Blackwell Single-GPU TP=1 or Dual-GPU TP=2)
    def_tp = int(base.get("tp_size", _detect_gpu_count()))
    tp_raw = _prompt_line("6) How many Blackwell GPUs to use? [1=Single GPU (e.g. RTX 5090) / 2=Dual GPU TP=2]", str(def_tp))
    tp_size = 1 if tp_raw == "1" else 2

    # 7. Network Binding
    cur_host = base.get("host", "127.0.0.1")
    cur_net = "2" if cur_host == "0.0.0.0" else "1"
    net_choice = _prompt_line("7) Network Access [1=Local only (127.0.0.1) / 2=LAN/External (0.0.0.0)]", cur_net)
    host = "0.0.0.0" if net_choice == "2" else "127.0.0.1"

    # 8. Port
    port = _prompt_int("8) Server Port", int(base.get("port", 47832)))

    # 9. API Key
    cur_key = base.get("api_key", "")
    key_hint = f"[set: {cur_key[:8]}...]" if cur_key else "[none]"
    raw_key = input(f"  9) API Key {key_hint} (Enter=keep, 'gen'=generate, 'none'=disable): ").strip()
    if raw_key.lower() == "gen":
        api_key = "sk-poodle-" + secrets.token_urlsafe(24)
        print(f"    -> Generated API Key: {api_key}")
    elif raw_key.lower() in ("none", "off", "-"):
        api_key = ""
    elif raw_key:
        api_key = raw_key
    else:
        api_key = cur_key

    # 10. Context length
    ctx = _prompt_int("10) Max Context Length (e.g. 32768 / 131072 / 524288)", int(base.get("ctx", 524288)))

    # 11. Reasoning effort & Model ID
    effort = _prompt_line("11) Default reasoning_effort (low/medium/high/xhigh)", base.get("reasoning_effort", "high")).lower()
    if effort not in ("low", "medium", "high", "xhigh"):
        effort = "high"
    model_id = _prompt_line("12) Served Model ID (for /v1/models)", base.get("model_id", "muse-glimmer-1.5-30b"))

    # 13. Extra Settings (Sampling & Generation Defaults)
    default_temp = 0.0 if dflash_path else 0.7
    temperature = float(base.get("temperature", default_temp))
    top_p = float(base.get("top_p", 0.95))
    top_k = int(base.get("top_k", 64))
    min_p = float(base.get("min_p", 0.0))
    repeat_penalty = float(base.get("repeat_penalty", 1.0))
    max_tokens = int(base.get("max_tokens", 4096))
    dflash_always = bool(base.get("dflash_always", bool(dflash_path)))

    extra_ans = input("  13) Configure Extra Settings (Sampling / Max Tokens / DFlash Mode)? [y/N]: ").strip().lower()
    if extra_ans == "y":
        print("\n  --- Extra Settings (Default Sampling & Generation) ---")
        temperature = _prompt_float("  temperature (0.0 = greedy)", temperature)
        top_p = _prompt_float("  top_p (0.0-1.0)", top_p)
        top_k = _prompt_int("  top_k (0 = disabled)", top_k)
        min_p = _prompt_float("  min_p (0.0 = disabled)", min_p)
        repeat_penalty = _prompt_float("  repeat_penalty (1.0 = disabled)", repeat_penalty)
        max_tokens = _prompt_int("  default max_tokens", max_tokens)
        if dflash_path:
            df_def = "Y" if dflash_always else "N"
            df_raw = _prompt_line("  Keep DFlash-2 active even when API requests temp > 0? (Y/N)", df_def).lower()
            dflash_always = df_raw in ("y", "yes", "true", "1")

    cfg = {
        "model": model_path,
        "tokenizer_dir": tokenizer_dir,
        "dflash": dflash_path,
        "cvec": cvec_path,
        "cvec_dose": cvec_dose,
        "mmproj": mmproj_path,
        "tp_size": tp_size,
        "host": host,
        "port": port,
        "api_key": api_key,
        "ctx": ctx,
        "reasoning_effort": effort,
        "model_id": model_id,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "max_tokens": max_tokens,
        "dflash_always": dflash_always,
    }
    return name, cfg


def launch_preset(name: str, cfg: Dict[str, Any]) -> int:
    cmd = [
        sys.executable,
        str(SERVER_PY),
        "--preset-name", name,
        "--host", str(cfg.get("host", "127.0.0.1")),
        "--port", str(cfg.get("port", 47832)),
        "--model", cfg["model"],
        "--tp", str(cfg.get("tp_size", 2)),
        "--ctx", str(cfg.get("ctx", 524288)),
        "--reasoning-effort", str(cfg.get("reasoning_effort", "high")),
        "--model-id", str(cfg.get("model_id", "muse-glimmer-1.5-30b")),
        "--top-p", str(cfg.get("top_p", 0.95)),
        "--top-k", str(cfg.get("top_k", 64)),
        "--min-p", str(cfg.get("min_p", 0.0)),
        "--repeat-penalty", str(cfg.get("repeat_penalty", 1.0)),
        "--max-tokens", str(cfg.get("max_tokens", 4096)),
    ]
    if cfg.get("tokenizer_dir"):
        cmd += ["--tokenizer-dir", cfg["tokenizer_dir"]]
    if cfg.get("temperature") is not None:
        cmd += ["--temperature", str(cfg["temperature"])]
    if cfg.get("dflash"):
        cmd += ["--dflash", cfg["dflash"]]
        if cfg.get("dflash_always", True):
            cmd += ["--dflash-always"]
    else:
        cmd += ["--no-dflash"]
    if cfg.get("cvec"):
        cmd += ["--cvec", cfg["cvec"], "--cvec-dose", str(cfg.get("cvec_dose", 1.0))]
    if cfg.get("mmproj"):
        cmd += ["--mmproj", cfg["mmproj"]]
    if cfg.get("api_key"):
        cmd += ["--api-key", cfg["api_key"]]

    disp_host = "127.0.0.1" if cfg.get("host") == "0.0.0.0" else cfg.get("host", "127.0.0.1")
    port = cfg.get("port", 47832)
    print("\n============================================================")
    print(f"  Preset:          {name}")
    print(f"  WebUI Dashboard: http://{disp_host}:{port}/dashboard")
    print(f"  OpenAI API URL:  http://{cfg.get('host', '127.0.0.1')}:{port}/v1")
    print(f"  API Key Auth:    {'ON' if cfg.get('api_key') else 'OFF'}")
    print("============================================================\n")
    return subprocess.call(cmd)


def interactive_menu() -> int:
    while True:
        presets = load_presets()
        names = list(presets.keys())
        print("\n============================================================")
        print("  poodle.cpp CLI Launcher & Preset Manager")
        print("============================================================")
        if names:
            for idx, n in enumerate(names, 1):
                c = presets[n]
                scope = "LAN" if c.get("host") == "0.0.0.0" else "Local"
                tp = f"GPU:{c.get('tp_size', 2)}"
                df = "DF2:ON" if c.get("dflash") else "DF2:OFF"
                vis = "Vis:ON" if c.get("mmproj") else "Vis:OFF"
                cv = f"CVec:{c.get('cvec_dose', 1.0)}" if c.get("cvec") else "CVec:OFF"
                ak = "Key:ON" if c.get("api_key") else "Key:OFF"
                print(f"  [{idx}] {n}  ({scope}:{c.get('port')} | {tp} | ctx={c.get('ctx')} | {df} | {vis} | {cv} | {ak})")
        else:
            print("  (No presets saved yet. Press [N] to create one.)")
        print("------------------------------------------------------------")
        print("  [Number] Launch  |  [N] New Wizard  |  [E] Edit  |  [D] Delete  |  [Q] Quit")
        choice = input("  Select > ").strip()

        if not choice:
            continue
        low = choice.lower()
        if low == "q":
            return 0
        if low == "n":
            res = run_wizard()
            if res:
                pname, pcfg = res
                presets[pname] = pcfg
                save_presets(presets)
                print(f"\n  Saved preset '{pname}' -> {PRESETS_PATH}")
                if input("  Launch now? [Y/n]: ").strip().lower() != "n":
                    return launch_preset(pname, pcfg)
        elif low == "e":
            if not names:
                continue
            sel = input("  Preset number to edit: ").strip()
            if sel.isdigit() and 1 <= int(sel) <= len(names):
                old_name = names[int(sel) - 1]
                res = run_wizard(existing=presets[old_name], default_name=old_name)
                if res:
                    new_name, new_cfg = res
                    if new_name != old_name:
                        del presets[old_name]
                    presets[new_name] = new_cfg
                    save_presets(presets)
                    print(f"  Updated preset '{new_name}'.")
        elif low == "d":
            if not names:
                continue
            sel = input("  Preset number to delete: ").strip()
            if sel.isdigit() and 1 <= int(sel) <= len(names):
                target = names[int(sel) - 1]
                if input(f"  Delete '{target}'? [y/N]: ").strip().lower() == "y":
                    del presets[target]
                    save_presets(presets)
                    print(f"  Deleted: {target}")
        elif choice.isdigit() and 1 <= int(choice) <= len(names):
            target = names[int(choice) - 1]
            return launch_preset(target, presets[target])
        else:
            print("  [!] Invalid selection.")


def main() -> int:
    p = argparse.ArgumentParser(description="poodle.cpp CLI Wizard & Preset Launcher")
    p.add_argument("--preset", default="", help="Launch a saved preset directly by name")
    p.add_argument("--wizard", action="store_true", help="Jump directly to new preset wizard")
    args = p.parse_args()

    if args.wizard:
        presets = load_presets()
        res = run_wizard()
        if not res:
            return 0
        pname, pcfg = res
        presets[pname] = pcfg
        save_presets(presets)
        print(f"Saved preset '{pname}'.")
        if input("Launch now? [Y/n]: ").strip().lower() != "n":
            return launch_preset(pname, pcfg)
        return 0

    if args.preset:
        presets = load_presets()
        if args.preset not in presets:
            print(f"Error: preset '{args.preset}' not found. Available: {list(presets.keys())}")
            return 1
        return launch_preset(args.preset, presets[args.preset])

    return interactive_menu()


if __name__ == "__main__":
    raise SystemExit(main())
