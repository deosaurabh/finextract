# %% [markdown]
# # FinExtract 01: QLoRA fine-tune on a free Kaggle T4
#
# **Notebook settings (right panel):** Accelerator = *GPU T4 x2*, Internet = *On*.
# **Add-ons > Secrets:** add `HF_TOKEN` (a Hugging Face token with write access).
#
# Expect roughly 20-40 minutes for ~600 examples x 2 epochs on a 1.5B model. Stop the session when done:
# idle time still counts against the weekly GPU quota.
#
# Why QLoRA here: the base model is loaded in 4-bit (NF4) and only small LoRA adapters are trained, so a
# 16 GB T4 has room to spare. T4s have no bf16, so the maths runs in fp16.

# %%
HF_USER = "deosaurabh"
REPO_URL = "https://github.com/deosaurabh/finextract.git"
BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
RUN_NAME = "qwen25-1p5b-r16"
DATA_REPO = f"{HF_USER}/finextract-data"
LORA_R, LORA_ALPHA, EPOCHS, LR, MAX_SEQ_LEN = 16, 16, 2, 2e-4, 1024

# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Unsloth trains on one GPU; the second stays free
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

# %%
!pip -q install unsloth
!git clone -q {REPO_URL} repo
!pip -q install -e repo --no-deps

# %%
# Import unsloth before transformers/trl so its patches apply.
import json, sys, time
import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from huggingface_hub import snapshot_download
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, "repo/src")
from finextract.prompts import build_messages
from finextract.schema import parse_output

# %%
data_dir = snapshot_download(DATA_REPO, repo_type="dataset", token=os.environ["HF_TOKEN"])
ds = load_dataset("json", data_files={"train": f"{data_dir}/train.jsonl", "val": f"{data_dir}/val.jsonl"})
print(ds)

# %%
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=True, dtype=None
)
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=42,
)
model.print_trainable_parameters()

# %%
def to_text(batch):
    return {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}

ds = ds.map(to_text, batched=True, remove_columns=ds["train"].column_names)
print(ds["train"][0]["text"][-400:])

# %%
args = SFTConfig(
    output_dir="outputs",
    dataset_text_field="text",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    warmup_ratio=0.05,
    lr_scheduler_type="linear",
    optim="adamw_8bit",
    weight_decay=0.01,
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=25,
    save_strategy="no",
    report_to="none",
    seed=42,
)
trainer = SFTTrainer(
    model=model, processing_class=tokenizer, train_dataset=ds["train"], eval_dataset=ds["val"], args=args
)
# Loss only on the assistant's JSON, not on the prompt.
trainer = train_on_responses_only(
    trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n"
)

# %%
t0 = time.time()
stats = trainer.train()
run_card = {
    "base_model": BASE_MODEL,
    "method": "QLoRA (4-bit NF4 base, LoRA adapters)",
    "lora_r": LORA_R,
    "lora_alpha": LORA_ALPHA,
    "epochs": EPOCHS,
    "lr": LR,
    "train_examples": len(ds["train"]),
    "train_minutes": round((time.time() - t0) / 60, 1),
    "peak_gpu_mem_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    "final_train_loss": round(stats.training_loss, 4),
    "gpu": torch.cuda.get_device_name(0),
}
print(json.dumps(run_card, indent=2))
json.dump(run_card, open("run_card.json", "w"), indent=2)

# %%
# Sanity check on a few gold examples (the real eval runs under vLLM in notebook 02).
FastLanguageModel.for_inference(model)
gold = [json.loads(l) for l in open(f"{data_dir}/gold.jsonl", encoding="utf-8")][:5]
for ex in gold:
    ids = tokenizer.apply_chat_template(build_messages(ex["text"]), add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=128, do_sample=False)
    raw = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    pred, json_ok, schema_ok = parse_output(raw)
    print(ex["text"][:110], "\n  pred:", raw, f"(schema_ok={schema_ok})\n  gold:", ex["label"], "\n")

# %%
# Publish three artefacts: the adapter, merged fp16 weights (for vLLM) and a 4-bit GGUF (for CPU / CI).
# Make the GGUF repo public, or add HF_TOKEN as a GitHub secret, so CI can download it.
token = os.environ["HF_TOKEN"]
lora_repo = f"{HF_USER}/finextract-{RUN_NAME}-lora"
merged_repo = f"{HF_USER}/finextract-{RUN_NAME}"
gguf_repo = f"{HF_USER}/finextract-{RUN_NAME}-gguf"

model.push_to_hub(lora_repo, token=token)
tokenizer.push_to_hub(lora_repo, token=token)
model.push_to_hub_merged(merged_repo, tokenizer, save_method="merged_16bit", token=token)
model.push_to_hub_gguf(gguf_repo, tokenizer, quantization_method="q4_k_m", token=token)

from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="run_card.json", path_in_repo="run_card.json", repo_id=merged_repo, token=token)
print("Done. Check the GGUF repo for the exact .gguf file name - CI needs it (GGUF_FILE).")
