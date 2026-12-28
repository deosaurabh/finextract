# %% [markdown]
# # FinExtract 02: serve with vLLM, evaluate and load-test on a free Kaggle T4
#
# **Settings:** Accelerator = *GPU T4 x2*, Internet = *On*, secret `HF_TOKEN`.
#
# For each variant (untuned base, tuned fp16, tuned 4-bit) this notebook starts a vLLM OpenAI-compatible
# server, scores it on the human-reviewed gold set, sweeps concurrency for throughput and latency, then
# uploads every result file to your HF dataset repo so you can analyse on your laptop.
#
# T4 facts that shape the results: Turing (compute 7.5) has fp16 but no bf16 and no FP8. 4-bit saves memory
# but may not cut latency on this card - measure it rather than assume it.
# If the newest vLLM refuses to start on a T4, pin an older release that supports Turing, or swap in
# llama.cpp server: every script here talks to any OpenAI-compatible endpoint.

# %%
HF_USER = "deosaurabh"
REPO_URL = "https://github.com/deosaurabh/finextract.git"
RUN_NAME = "qwen25-1p5b-r16"
DATA_REPO = f"{HF_USER}/finextract-data"
BASE_MODEL_HF = "Qwen/Qwen2.5-1.5B-Instruct"
FT_MODEL = f"{HF_USER}/finextract-{RUN_NAME}"
GPU_HOURLY_USD = 0.35   # list price of one T4 elsewhere (VERIFY); Kaggle itself costs you $0

VARIANTS = {
    "base-fp16": [BASE_MODEL_HF],
    "ft-fp16": [FT_MODEL],
    "ft-bnb4": [FT_MODEL, "--quantization", "bitsandbytes"],
}

# %%
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

# %%
# vLLM releases after 0.32.0 are built for CUDA 13, which needs NVIDIA driver 580 or newer. Check before installing.
import subprocess
driver = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
).split()[0]
print("NVIDIA driver:", driver)
if int(driver.split(".")[0]) < 580:
    raise RuntimeError(f"Driver {driver} is older than 580: the newest vLLM may not start. Pick a CUDA 12.9 build of vLLM 0.32.0 or older.")

# 4-bit bitsandbytes support now lives in a separate vLLM plugin (it installs bitsandbytes too).
!pip -q install vllm vllm-bnb-plugin
!pip list 2>/dev/null | grep -i -E "^(vllm|torch|bitsandbytes)"
!git clone -q {REPO_URL} repo
!pip -q install -e repo

# %%
import re, subprocess, time, urllib.request
from huggingface_hub import HfApi, snapshot_download

data_dir = snapshot_download(DATA_REPO, repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["gold.jsonl"])
GOLD = f"{data_dir}/gold.jsonl"
os.makedirs("results", exist_ok=True)


def start_vllm(args, port=8000, log_path="vllm.log"):
    cmd = ["vllm", "serve", *args, "--served-model-name", "finextract", "--dtype", "half",
           "--max-model-len", "2048", "--gpu-memory-utilization", "0.85", "--port", str(port)]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError(open(log_path).read()[-4000:])
            time.sleep(5)
    proc.kill()
    raise TimeoutError("vLLM did not become healthy in 20 minutes")


def stop_vllm(proc):
    proc.terminate()
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()


def weight_memory_lines(log_path="vllm.log"):
    # vLLM pre-allocates KV cache, so nvidia-smi always looks ~85% full; the log reports weight memory.
    return [l.strip() for l in open(log_path) if re.search(r"(weights|model loading took|KV cache)", l, re.I)][-4:]

# %%
for name, args in VARIANTS.items():
    print(f"\n===== {name} =====")
    proc = start_vllm(args)
    try:
        !python -m finextract.run_eval --provider local --data {GOLD} --out results/{name}.preds.jsonl --concurrency 16 --logprobs
        !python -m finextract.bench --data {GOLD} --label {name} --gpu-hourly-usd {GPU_HOURLY_USD} --out results/{name}.bench.json
        print("\n".join(weight_memory_lines()))
        !cp vllm.log results/{name}.vllm.log
    finally:
        stop_vllm(proc)

# %%
!python -m finextract.report "results/*.metrics.json"

# %%
HfApi().upload_folder(folder_path="results", repo_id=DATA_REPO, repo_type="dataset",
                      path_in_repo=f"results/{RUN_NAME}", token=os.environ["HF_TOKEN"])
print(f"Uploaded to https://huggingface.co/datasets/{DATA_REPO}/tree/main/results/{RUN_NAME}")

# %% [markdown]
# **Optional, if quota allows:** use both T4s. Either `--tensor-parallel-size 2` for one bigger model, or two
# replicas on ports 8000/8001 (CUDA_VISIBLE_DEVICES=0 and 1) behind a round-robin client. For a 1.5B model,
# two replicas roughly double throughput; tensor parallelism mostly adds communication overhead.
