# tuner

[Deutsch](README.de.md) · English

Local fine-tuning for decoder LLMs with automatic configuration detection.
The system works out *how* a model has to be tuned (LoRA target modules, chat template,
quantization, per-device batch size), trains on one or more GPUs, measures the effect with
defensible metrics, and exports to GGUF for llama.cpp / llama-swap.

The goal is not "as much model as possible" but **traceable runs**: every run writes its plan,
dataset check, loss curve and adapter metadata, and every number is reproducible. Whatever is not
proven is listed as a limitation in [`EVIDENCE.md`](EVIDENCE.md).

## Status

- **188 tests**, branch coverage **70 %**, **12/12 manual mutants** killed (`make gauntlet`, exit 0)
- `ruff` and `mypy` clean, `pip-audit` with no known vulnerabilities, secret scan with no hits
- Verified on: 1× RTX 4060 Max-Q (8 GB VRAM), Linux, Python 3.14, torch 2.16 (CUDA 13.0)
- Multi-GPU/multi-node: planner, rank mapping, launcher command lines and the shared-filesystem probe
  are tested; **real NCCL scaling has not been measured** (no hardware available)
- Evidence and measurements: [`EVIDENCE.md`](EVIDENCE.md)

## Capabilities

| Area | Implementation |
|---|---|
| Model detection | LoRA target modules from the **actual weight names** (no model whitelist), chat-template presence, GQA/MHA, MoE (including fused experts), multimodal guard, base hash |
| Hardware planning | Inventory (cuda/rocm/mps/cpu), plans for foreign machines (`--hardware spec.json`), fit **per rank**, `single` / `ddp` / `ddp_qlora` / `fsdp`, batch invariant across `world_size` |
| Datasets | Validator (leakage, empty answers, duplicates, template mix, token collapse); builders for documents, CSV, logs, augmentation; deterministic split |
| Training | QLoRA/LoRA, prompt masking, per-batch padding, live loss, checkpoints, preflight guard |
| MoE | `shared_attention` (default), `all_experts` also for **fused** experts via PEFT `target_parameters` |
| Distillation | Response distillation through OpenAI-compatible endpoints (cache, cost limit, judge); logit distillation only with a local teacher |
| Evaluation | exact match, field accuracy, paired bootstrap (95 % CI), holdout loss/perplexity, judge |
| Export | adapter, merge, GGUF (llama.cpp), ready-made llama-swap entry |
| Interface | CLI and local web UI (wizard in the style of common fine-tuning services) |

## Requirements

- Linux (tested), Python ≥ 3.12, [`uv`](https://docs.astral.sh/uv/)
- CUDA GPU; 8 GB VRAM is enough for models up to ~1.5 B (bf16) or ~3 B (4-bit)
- Optional: a `llama.cpp` checkout for GGUF export, `pdftotext` (poppler) for PDF sources

## Installation

```bash
uv sync --group dev          # exactly uv.lock
uv run python -m tuner hardware
```

## Quick start

```bash
# 1. What is this model, how is it trained?
uv run python -m tuner inspect --model Qwen/Qwen3-0.6B

# 2. Does it fit on this machine?
uv run python -m tuner plan --model Qwen/Qwen3-0.6B --seq-len 512

# 3. Check the data (blocks on leakage, empty answers, template mix)
uv run python -m tuner validate --data data/santa.jsonl --model Qwen/Qwen3-0.6B

# 4. Train
uv run python -m tuner train --model Qwen/Qwen3-0.6B --data data/santa.jsonl \
  --out runs/santa --steps 60 --lr 2e-4 --seq-len 256

# 5. Before / after
uv run python -m tuner chat --model Qwen/Qwen3-0.6B --prompt "Who are you?"
uv run python -m tuner chat --model Qwen/Qwen3-0.6B --adapter runs/santa/adapter --prompt "Who are you?"

# 6. Web UI
make serve                    # http://127.0.0.1:8000
```

A complete run on an RTX 4060 (Qwen3-0.6B, 60 steps, 24 examples):
loss 5.44 → 0.75, VRAM peak 1.36 GB, 9.5 s.

## Building datasets

Every generator writes a report (`written`, `dropped` with reasons, cost, cache hits) and refuses to
start without a cost limit.

```bash
# Documents: chunking, teacher generates pairs, grounding check against the chunk, judge filter
uv run python -m tuner dataset from-docs --input manual.txt --out data/docs.jsonl \
  --base-url http://127.0.0.1:8080/v1 --teacher-model qwen2.5-7b-instruct --no-auth \
  --max-cost 0 --max-chunks 10 --chunk-size 420

# Extraction from structured data (the target is in the source, no hallucination)
uv run python -m tuner dataset from-csv --input sms.csv --out data/sms.jsonl \
  --keys amount,category,merchant

# Logs / tickets
uv run python -m tuner dataset from-logs --input tickets.jsonl --out data/tickets.jsonl

# Variants of existing examples
uv run python -m tuner dataset augment --input data/sms.jsonl --out data/aug.jsonl \
  --variants 2 --base-url ... --teacher-model ... --max-cost 1.00

# Leakage-safe split
uv run python -m tuner dataset split --input data/all.jsonl --out data/train.jsonl \
  --eval-out data/eval.jsonl --eval-ratio 0.15
```

For legal language there is a standalone tool that needs neither a model nor a GPU:
[`tools/legal_dataset.py`](tools/README.md) builds a `prompt`/`completion` corpus from the German
federal trial API (court decisions and legislation, chunking, dedup, split, manifest).

## Training

```bash
uv run python -m tuner train \
  --model ibm-granite/granite-3.1-1b-a400m-instruct \
  --data data/legal/train.jsonl --out runs/legal \
  --steps 300 --lr 2e-4 --seq-len 512 --batch 2
```

Important options:

| Option | Meaning |
|---|---|
| `--moe-strategy shared_attention\|all_experts\|router` | MoE strategy; `all_experts` uses PEFT `target_parameters` for fused experts |
| `--teacher DIR --alpha-distill 0.5 --temperature 2` | logit distillation (local teacher only, same tokenizer) |
| `--allow-cpu-offload` | model does not fit in VRAM: host RAM plus streaming (slow; not allowed with `all_experts`) |
| `--target-effective-batch N` | effective batch size, independent of the number of GPUs |
| `--moe-strategy` with Granite 1B | `all_experts` runs on 8 GB; OLMoE (13.8 GB) needs ~14 GB per device |

The preflight checks model, data and memory **before** the first step and aborts with numbers instead
of hitting an OOM halfway through.

### Example: training all experts (Granite 3.1 MoE 1B, 8 GB)

```
inspect:  arch=granitemoe, 1.335 B total / 0.429 B active  (IBM: "1B, 400M active")
          fused experts = block_sparse_moe.experts.gate_up_proj, …down_proj
train:    --moe-strategy all_experts --steps 20 --seq-len 256 --batch 4
          20 steps · 8.3 s · VRAM peak 6.36 GB · loss 3.64 → 0.42
adapter:  target_parameters = [gate_up_proj, down_proj]
          96 of 288 adapter tensors live in the experts
chat:     base   → "I am an artificial intelligence designed to assist…"
          tuned  → "Hohoho! Ich bin der Weihnachtsmann vom Nordpol, wo die Wichtel…"
```

Granite answers in English by default; after training the persona comes back in German.
`all_experts` reaches the fused expert tensors through PEFT `target_parameters` while base weights and
router stay untouched. For comparison: OLMoE (13.8 GB of fused experts) does not fit in 8 GB — the
planner refuses with a number instead of risking an OOM.

## Multi-GPU and multi-node

```bash
# Plan for another machine (without owning it)
uv run python -m tuner plan --model meta-llama/Llama-3.2-1B --hardware plan.json

# Start via torchrun (c10d rendezvous, elastic restarts)
torchrun --nnodes=2 --nproc-per-node=8 --rdzv-endpoint=node0:29511 -m tuner.train ...
```

`cluster.toml` describes the nodes; duplicate hosts, invalid ports, mixed bf16 capabilities and a
**shared-filesystem probe** before the start are checked (rank 0 writes, every node reads and writes
back). Under Slurm the `SLURM_*` variables are read and `--plan slurm` produces the `srun` command.
For elastic restarts the effective batch size stays constant or the run aborts.

## Evaluation

Loss is not a measure of quality. Four metrics, depending on the task:

```bash
# Extraction: field accuracy plus paired bootstrap
uv run python -m tuner eval --model ... --adapter runs/x/adapter \
  --data data/eval.jsonl --keys amount,category,merchant

# Style / language corpus: holdout loss and perplexity on unseen lines
uv run python -m tuner eval --model ... --adapter runs/x/adapter --data data/legal/eval.jsonl --loss

# Export check: base vs. adapter vs. GGUF on the same set
uv run python -m tuner eval --model Qwen/Qwen3-0.6B --adapter runs/x/adapter \
  --data data/eval.jsonl --keys amount,category \
  --gguf http://127.0.0.1:8080/completion --gguf-model my-model
```

### Export check: the same model before and after GGUF export

A model that looked good during training can get worse after export — through quantization, different
template handling in llama.cpp, or different decoding parameters. `tuner eval --gguf` checks that on
**one** set:

- Prompts are rendered **once** and the same string goes to all three paths.
- All paths use identical greedy decoding (`temperature=0`), the same stop tokens and the same maximum
  answer length.
- Reported metrics are exact match and field accuracy, plus a paired bootstrap
  (GGUF ↔ adapter and adapter ↔ base) with a 95 % confidence interval.
- The tolerance (`--tolerance`, default 0.02) is **reported, not enforced**: the export never aborts,
  the report says either "inside tolerance" or "WARNING".

| Path | File | Exact record | parsed |
|---|---|---|---|
| Base (Transformers) | – | 0/12 | 12/12 |
| Adapter (PEFT) | 20 MB | **12/12** | 12/12 |
| GGUF f16 | 1.2 GB | **12/12** | 12/12 |
| GGUF Q4_K_M | 379 MB (5.24 BPW) | **12/12** | 12/12 |

Qwen3-0.6B with an SMS-extraction adapter, 12 examples, `keys=amount,category,merchant`.
GGUF vs. adapter: **+0.000 [+0.000, +0.000]** · adapter vs. base: +1.000 [+1.000, +1.000] ·
gate: inside tolerance.

With 12 examples the confidence interval is zero-width as soon as every example scores the same. The
statement is therefore "no measurable regression on this set", not "Q4 is lossless". A defensible gate
needs 100+ examples and a task where errors actually occur.

Q4 was produced with a self-built `llama-quantize` (`cmake -B build-quant -DLLAMA_CURL=OFF` and
`cmake --build build-quant --target llama-quantize`); the llama-swap image does not ship that binary.

Example (Granite 3.1 1B MoE, legal-language corpus, 300 steps): holdout loss 2.097 → 1.752
(perplexity 8.14 → 5.77). Example (Qwen3-0.6B, SMS extraction, 80 steps): field accuracy
base 0/12 → tuned 12/12, bootstrap +1.000 [+1.000, +1.000].

Details and limits of the measurements: [`docs/QUALITY.md`](docs/QUALITY.md).

## Export to llama.cpp / llama-swap

```bash
uv run python -m tuner export --model ... --adapter runs/x/adapter --merge runs/x/merged
uv run python -m tuner export --model runs/x/merged --gguf runs/x/model-f16.gguf --llama-cpp ~/llama.cpp
```

`llama_swap_entry()` produces the matching `models:` block. Without a llama.cpp checkout the export is
refused with a reason instead of being faked.

## Project structure

```
tuner/
  profile.py     model detection (target modules, template, MoE, multimodal guard, base hash)
  hardware.py    inventory and planner (per rank, DDP/QLoRA/FSDP)
  launcher.py    cluster, rank mapping, torchrun/slurm, shared-FS probe
  data.py        formats, masking, padding, validator
  train.py       training loop, logit distillation, CPU offload, checkpoints
  distill.py     API teacher (cache, cost limit, judge), distillation modes
  logit.py       token-level distillation (local teacher)
  evaluate.py    exact match, fields, bootstrap, holdout loss
  dataset.py     builders: documents, CSV, logs, augmentation, split
  export.py      merge, GGUF, llama-swap entry, adapter compatibility
  web.py         FastAPI + SSE, wizard
tools/
  legal_dataset.py   legal-language corpus from the federal API (stdlib only)
  mutate.py          mutants for the package
  mutate_legal.py    mutants for the corpus tool
  secrets.py         secret scan
tests/           188 tests, incl. a 2-rank DDP simulation over gloo
```

## Tests and evidence

```bash
make gauntlet    # ruff, mypy, pytest, coverage, 12 mutants, pip-audit, secret scan
make smoke       # real 60-step run
```

The gauntlet is a single entry point; all numbers are in [`EVIDENCE.md`](EVIDENCE.md) with commit hash
and environment. The mutation tests are not decoration: they uncovered two real test gaps and one
silent adapter bug.

## Limitations

- **No real multi-GPU training verified.** Rank mapping, launcher and shared FS are tested, NCCL
  scaling is not. `make gauntlet` runs unchanged on the target machine.
- **MoE training with very large fused experts** (e.g. OLMoE, 13.8 GB) does not fit in 8 GB; the
  planner refuses with a number. Granite 3.1 1B-A400M (2.67 GB) is the reference model for 8 GB.
- **Legal language:** style is trainable (holdout loss drops measurably), **citations get invented**.
  For legal advice, citations must come from retrieval, not from weights.
- **Multimodal** is detected and refused, not half-supported.
- **Logit distillation** only with a local teacher (an API returns no logits).
- **Quality** is not automatically good: the tests prove the pipeline, not the result. Every run needs
  evaluation and a human spot check.

## Data and licences

- The code is released under the [MIT licence](LICENSE).
- **Not** covered by MIT are the contents generated or fetched as training data.
  `tools/legal_dataset.py` uses the German federal trial API, for which terms of use have not been
  settled yet; the tool's manifest records that instead of inventing a licence.
- The sample data under `data/demo` and `data/santa.jsonl` is synthetic and free to use.
- Trained adapters can reproduce content from their training data; check before publishing
  (personal data, copyright, professional secrecy).
