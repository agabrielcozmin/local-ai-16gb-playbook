#!/usr/bin/env python3
"""
Local AI Auto-Tuner & Launcher (Zero Dependencies — Python 3.8+ Standard Library)

Automatically detects your GPU (VRAM), CPU (cores & NUMA nodes), RAM, and OS,
then generates an optimized llama.cpp launch script + HuggingFace download command
based on verified 16 GB VRAM MoE benchmarks (Qwen4-35B-A3B, 128K context, MTP, Vision).

Usage:
  python auto_setup.py              # Interactive wizard + generates start script
  python auto_setup.py --detect     # Print detected hardware & recommended profile only
  python auto_setup.py --benchmark  # Run a live speed test against http://127.0.0.1:11435
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_MODEL_FILE = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-F16.gguf"


def run_cmd(cmd):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def detect_hardware():
    os_name = platform.system()  # Windows, Linux, Darwin
    logical_cores = os.cpu_count() or 8
    physical_cores = max(2, logical_cores // 2)
    ram_gb = 16.0
    numa_nodes = 1
    gpu_name = "None / Unknown"
    vram_mib = 0

    # Detect NVIDIA GPU via nvidia-smi
    smi = run_cmd([
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if smi:
        first = smi.splitlines()[0].split(",")
        if len(first) >= 2:
            gpu_name = first[0].strip()
            try:
                vram_mib = int(float(first[1].strip()))
            except ValueError:
                vram_mib = 0

    # Detect RAM & CPU details per OS
    if os_name == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = round(kb / (1024 * 1024), 1)
                        break
        except Exception:
            pass
        lscpu = run_cmd(["lscpu"])
        if lscpu:
            cores_per_socket = None
            sockets = 1
            for line in lscpu.splitlines():
                if line.startswith("Core(s) per socket:"):
                    cores_per_socket = int(line.split(":")[1].strip())
                elif line.startswith("Socket(s):"):
                    sockets = int(line.split(":")[1].strip())
                elif line.startswith("NUMA node(s):"):
                    try:
                        numa_nodes = int(line.split(":")[1].strip())
                    except ValueError:
                        pass
            if cores_per_socket:
                physical_cores = cores_per_socket * sockets
    elif os_name == "Windows":
        ps = run_cmd([
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
        ])
        if ps.isdigit():
            ram_gb = round(int(ps) / (1024**3), 1)
        ps_cores = run_cmd([
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
        ])
        if ps_cores.isdigit():
            physical_cores = int(ps_cores)
    elif os_name == "Darwin":
        mem = run_cmd(["sysctl", "-n", "hw.memsize"])
        if mem.isdigit():
            ram_gb = round(int(mem) / (1024**3), 1)

    return {
        "os": os_name,
        "gpu_name": gpu_name,
        "vram_mib": vram_mib,
        "vram_gb": round(vram_mib / 1024, 1) if vram_mib else 0.0,
        "ram_gb": ram_gb,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "numa_nodes": numa_nodes,
    }


def compute_profile(hw, enable_vision=True):
    vram_gb = hw["vram_gb"]
    ram_gb = hw["ram_gb"]
    phys = hw["physical_cores"]
    # Use ~70-75% of physical cores for optimal MoE CPU throughput without OS starvation
    threads = max(4, min(phys - 2 if phys > 6 else phys, int(round(phys * 0.72))))
    if phys >= 28:
        threads = 20  # Verified sweet spot on 28-core Dual Xeon

    cache_ram_mib = 8192 if ram_gb >= 48 else (4096 if ram_gb >= 32 else 2048)

    if vram_gb >= 23.0:
        tier = "24GB+ VRAM (High-End)"
        moe_cache_mib = 16500
        ctx_size = 131072
        kv_type = "q8_0"
        cpu_share = 0.35
        vision_offload = True
        expected_speed = "60–85+ tok/s (code)"
        note = "Plenty of VRAM — 128K context + Vision + large MoE cache fit comfortably."
    elif vram_gb >= 15.0:
        tier = "16GB VRAM (Verified Production Profile)"
        moe_cache_mib = 9000
        ctx_size = 131072
        kv_type = "q8_0"
        cpu_share = 0.35
        vision_offload = False
        expected_speed = "49–68 tok/s (code)"
        note = "Exact verified RTX A4000 16GB profile: 128K context, Q8_0 KV, MTP, Vision on CPU (0 MB VRAM overhead)."
    elif vram_gb >= 11.0:
        tier = "12GB VRAM (Balanced MoE)"
        moe_cache_mib = 5500
        ctx_size = 65536
        kv_type = "q8_0"
        cpu_share = 0.40
        vision_offload = False
        expected_speed = "32–48 tok/s (code)"
        note = "64K context + Q8_0 KV keeps VRAM safely under 11.5 GB. Switch KV to q4_0 if you need 128K."
    elif vram_gb >= 7.5 and ram_gb >= 32:
        tier = "8GB VRAM + 32GB+ RAM (Hybrid Entry)"
        moe_cache_mib = 2600
        ctx_size = 32768
        kv_type = "q4_0"
        cpu_share = 0.50
        vision_offload = False
        expected_speed = "18–30 tok/s (code)"
        note = "Fits Qwen4-35B-A3B via hybrid CPU+GPU MoE caching. Requires at least 32 GB system RAM."
    else:
        tier = "Low VRAM / CPU-Focused"
        moe_cache_mib = 0
        ctx_size = 16384
        kv_type = "q8_0"
        cpu_share = 1.0
        vision_offload = False
        expected_speed = "8–18 tok/s (or use a 7B–14B dense model)"
        note = (
            "Your GPU has <8 GB VRAM (or RAM <32 GB). For Qwen4-35B-A3B (32.8 GB), you need >=32 GB RAM "
            "and >=8 GB VRAM. Otherwise, start with Qwen3-8B or Qwen3-14B Q4_K_M."
        )

    return {
        "tier": tier,
        "moe_cache_mib": moe_cache_mib,
        "moe_cache_cpu_share": cpu_share,
        "ctx_size": ctx_size,
        "kv_type": kv_type,
        "threads": threads,
        "cache_ram_mib": cache_ram_mib,
        "numa_distribute": hw["numa_nodes"] > 1 and hw["os"] == "Linux",
        "enable_vision": enable_vision,
        "vision_offload": vision_offload,
        "expected_speed": expected_speed,
        "note": note,
    }


def build_args(profile, model_path, mmproj_path, port=11435, host="127.0.0.1"):
    args = [
        "-m", model_path,
        "--alias", "qwen4-35b-a3b",
        "--host", host,
        "--port", str(port),
        "--jinja",
    ]
    if profile["numa_distribute"]:
        args += ["--numa", "distribute"]
    if profile["moe_cache_mib"] > 0:
        args += [
            "-ngl", "99",
            "--cpu-moe",
            "--moe-cache-mib", str(profile["moe_cache_mib"]),
            "--moe-cache-cpu-share", str(profile["moe_cache_cpu_share"]),
            "-ot", "per_layer_token_embd=CPU",
        ]
    else:
        args += ["-ngl", "0"]

    args += [
        "--load-mode", "none",
        "--lazy-mode", "on",
        "-c", str(profile["ctx_size"]),
        "-np", "1",
        "-b", "2048",
        "-ub", "1024",
        "-ctk", profile["kv_type"],
        "-ctv", profile["kv_type"],
        "-fa", "on",
        "-t", str(profile["threads"]),
        "--cache-ram", str(profile["cache_ram_mib"]),
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "3",
    ]
    if profile["enable_vision"] and mmproj_path:
        args += ["--mmproj", mmproj_path]
        if not profile["vision_offload"]:
            args += ["--no-mmproj-offload"]
    return args


def write_launcher(hw, profile, out_dir, llama_bin, model_path, mmproj_path, port):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = build_args(profile, model_path, mmproj_path, port=port)

    if hw["os"] == "Windows":
        script_path = out_dir / "start_local_ai.bat"
        lines = [
            "@echo off",
            f"REM Auto-generated by Local AI Auto-Tuner ({profile['tier']})",
            f"REM GPU: {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | CPU: {hw['physical_cores']} cores | RAM: {hw['ram_gb']} GB",
            "",
            f'"{llama_bin}" ^',
        ]
        for i in range(0, len(args), 2):
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                val = args[i + 1]
                qval = f'"{val}"' if (" " in val or "=" in val or "\\" in val or "/" in val) else val
                sep = " ^" if i + 2 < len(args) else ""
                lines.append(f"  {args[i]} {qval}{sep}")
            else:
                # single flag
                sep = " ^" if i + 1 < len(args) else ""
                lines.append(f"  {args[i]}{sep}")
        # Rebuild cleanly handling single boolean flags properly
        cmd_tokens = [f'"{llama_bin}"']
        for tok in args:
            if " " in tok or "=" in tok or "\\" in tok or "/" in tok:
                cmd_tokens.append(f'"{tok}"')
            else:
                cmd_tokens.append(tok)
        content = (
            "@echo off\r\n"
            f"REM Auto-generated by Local AI Auto-Tuner ({profile['tier']})\r\n"
            f"REM GPU: {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | CPU: {hw['physical_cores']} cores | RAM: {hw['ram_gb']} GB\r\n"
            "echo Starting Local AI Server on http://127.0.0.1:" + str(port) + " ...\r\n"
            + " ".join(cmd_tokens)
            + "\r\npause\r\n"
        )
        script_path.write_text(content, encoding="utf-8")
        return script_path
    else:
        script_path = out_dir / "start_local_ai.sh"
        quoted = []
        for tok in args:
            if " " in tok or "=" in tok:
                quoted.append(f'"{tok}"')
            else:
                quoted.append(tok)
        body = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"# Auto-generated by Local AI Auto-Tuner ({profile['tier']})\n"
            f"# GPU: {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | CPU: {hw['physical_cores']} cores | RAM: {hw['ram_gb']} GB\n\n"
            f'exec "{llama_bin}" \\\n  '
            + " \\\n  ".join(quoted)
            + "\n"
        )
        script_path.write_text(body, encoding="utf-8")
        try:
            script_path.chmod(0o755)
        except Exception:
            pass
        return script_path


def run_benchmark(url):
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    print(f"\nRunning live benchmark against {endpoint} ...")
    payload = {
        "model": "qwen4-35b-a3b",
        "temperature": 0.2,
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a clean TypeScript Express router with Zod validation for a "
                    "/api/products endpoint supporting GET list, POST create, and DELETE by id."
                ),
            }
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        print(f"[ERROR] Could not reach {endpoint}: {e}")
        print("Make sure your llama-server is running first!")
        return 1

    elapsed = time.perf_counter() - t0
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    pred_tps = timings.get("predicted_per_second")
    prompt_tps = timings.get("prompt_per_second")
    comp_toks = usage.get("completion_tokens") or timings.get("predicted_n") or 0

    if not pred_tps and comp_toks and elapsed > 0:
        pred_tps = comp_toks / elapsed

    print("\n================ BENCHMARK RESULT ================")
    print(f"Wall time:         {elapsed:.2f} s")
    print(f"Tokens generated:  {comp_toks}")
    if prompt_tps:
        print(f"Prefill speed:     {prompt_tps:.1f} tok/s")
    if pred_tps:
        print(f"Decode speed:      {pred_tps:.1f} tok/s")
        rating = (
            "EXCELLENT (50+ tok/s)"
            if pred_tps >= 50
            else "VERY GOOD (30–50 tok/s)"
            if pred_tps >= 30
            else "GOOD (15–30 tok/s)"
            if pred_tps >= 15
            else "SLOW (<15 tok/s — check GPU offload / VRAM)"
        )
        print(f"Rating:            {rating}")
    print("==================================================\n")
    return 0


def print_summary(hw, profile):
    print("\n================ HARDWARE DETECTED ================")
    print(f"OS:                {hw['os']}")
    print(f"GPU:               {hw['gpu_name']} ({hw['vram_gb']} GB VRAM / {hw['vram_mib']} MiB)")
    print(f"CPU:               {hw['physical_cores']} physical cores ({hw['logical_cores']} logical) | NUMA nodes: {hw['numa_nodes']}")
    print(f"RAM:               {hw['ram_gb']} GB")
    print("\n============== RECOMMENDED PROFILE ================")
    print(f"Profile Tier:      {profile['tier']}")
    print(f"MoE GPU Cache:     {profile['moe_cache_mib']} MiB (cpu-share: {profile['moe_cache_cpu_share']})")
    print(f"Context Length:    {profile['ctx_size']:,} tokens (KV: {profile['kv_type']})")
    print(f"CPU Threads:       {profile['threads']} | RAM Prompt Cache: {profile['cache_ram_mib']} MiB")
    print(f"Vision (mmproj):   {'Enabled (' + ('GPU' if profile['vision_offload'] else 'CPU, 0 MB VRAM') + ')' if profile['enable_vision'] else 'Disabled'}")
    print(f"Expected Speed:    {profile['expected_speed']}")
    print(f"Notes:             {profile['note']}")
    if profile["numa_distribute"]:
        print("\n[Linux Dual-CPU Tip] Run once to avoid NUMA latency spikes:")
        print("  sudo sysctl -w kernel.numa_balancing=0")
    print("===================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Local AI Auto-Tuner & Launcher")
    parser.add_argument("--detect", action="store_true", help="Only detect hardware and print recommended profile")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark a running llama-server")
    parser.add_argument("--url", default="http://127.0.0.1:11435", help="Server URL for --benchmark")
    parser.add_argument("--no-vision", action="store_true", help="Disable Vision (mmproj)")
    parser.add_argument("--out", default=".", help="Directory to write the generated launcher script")
    args = parser.parse_args()

    if args.benchmark:
        sys.exit(run_benchmark(args.url))

    hw = detect_hardware()
    profile = compute_profile(hw, enable_vision=not args.no_vision)
    print_summary(hw, profile)

    if args.detect:
        return

    default_bin = "llama-server.exe" if hw["os"] == "Windows" else "/opt/llama-cpp/llama-server"
    default_model = (
        r"C:\models\qwen4-35b-a3b\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        if hw["os"] == "Windows"
        else "/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    )
    default_mmproj = (
        r"C:\models\qwen4-35b-a3b\mmproj-F16.gguf"
        if hw["os"] == "Windows"
        else "/models/qwen4-35b-a3b/mmproj-F16.gguf"
    )

    print("Press ENTER to accept defaults, or type your local paths:")
    llama_bin = input(f"Path to llama-server [{default_bin}]: ").strip() or default_bin
    model_path = input(f"Path to GGUF model   [{default_model}]: ").strip() or default_model
    mmproj_path = ""
    if profile["enable_vision"]:
        mmproj_path = input(f"Path to mmproj-F16   [{default_mmproj}] (type 'none' to skip): ").strip()
        if mmproj_path.lower() == "none":
            mmproj_path = ""
        elif not mmproj_path:
            mmproj_path = default_mmproj

    port_str = input("Server port          [11435]: ").strip() or "11435"
    port = int(port_str) if port_str.isdigit() else 11435

    script_path = write_launcher(hw, profile, args.out, llama_bin, model_path, mmproj_path, port)
    print(f"\n[OK] Generated ready-to-run launcher: {script_path.resolve()}")
    print("\nNeed the model files? Download them with HuggingFace CLI:")
    print(f"  pip install -U huggingface_hub")
    print(f"  huggingface-cli download {DEFAULT_MODEL_REPO} --include \"*UD-Q4_K_M*\" \"mmproj-F16.gguf\" --local-dir ./models/qwen4-35b-a3b")
    print("\nAfter starting your server, verify your real speed with:")
    print(f"  python auto_setup.py --benchmark --url http://127.0.0.1:{port}\n")


if __name__ == "__main__":
    main()
