# tuner

Deutsch · [English](README.md)

Lokales Fine-Tuning für Decoder-LLMs mit automatischer Konfigurationserkennung.
Das System ermittelt selbst, *wie* ein Modell zu tunen ist (LoRA-Zielmodule, Chat-Template,
Quantisierung, Batchgröße pro Gerät), trainiert auf einer oder mehreren GPUs, misst die Wirkung
mit belastbaren Kennzahlen und exportiert nach GGUF für llama.cpp / llama-swap.

Der Anspruch ist nicht „möglichst viel Modell", sondern **nachvollziehbare Läufe**: jeder Lauf
schreibt Plan, Datenprüfung, Loss-Verlauf und Adapter-Metadaten; jeder Messwert ist reproduzierbar.
Was nicht belegt ist, steht als Grenze in [`EVIDENCE.md`](EVIDENCE.md).

## Status

- **173 Tests**, Branch-Coverage **72 %**, **12/12 manuelle Mutanten** getötet (`make gauntlet`, Exit 0)
- `ruff` und `mypy` ohne Befund, `pip-audit` ohne bekannte Lücken, Secret-Scan ohne Treffer
- Verifiziert auf: 1× RTX 4060 Max-Q (8 GB VRAM), Linux, Python 3.14, torch 2.16 (CUDA 13.0)
- Multi-GPU/Multi-Node: Planer, Rank-Abbildung, Launcher-Zeilen und Shared-Filesystem-Probe sind
  getestet; **echte NCCL-Skalierung wurde nicht gemessen** (keine Hardware vorhanden)
- Nachweise und Messzahlen: [`EVIDENCE.md`](EVIDENCE.md)

## Funktionsumfang

| Bereich | Umsetzung |
|---|---|
| Modellerkennung | LoRA-Zielmodule aus den **echten Weight-Namen** (keine Modell-Whitelist), Chat-Template-Präsenz, GQA/MHA, MoE (inkl. fused Experten), Multimodal-Guard, Base-Hash |
| Hardware-Planung | Inventur (cuda/rocm/mps/cpu), Plan für fremde Maschinen (`--hardware spec.json`), Fit **pro Rank**, `single` / `ddp` / `ddp_qlora` / `fsdp`, Batch-Invarianz über `world_size` |
| Datensätze | Validator (Leakage, leere Antworten, Duplikate, Template-Mix, Token-Kollaps); Builder für Dokumente, CSV, Logs, Augmentation; deterministischer Split |
| Training | QLoRA/LoRA, Prompt-Maskierung, Padding pro Batch, Live-Loss, Checkpoints, Preflight-Guard |
| MoE | `shared_attention` (Default), `all_experts` auch für **fused** Experten via PEFT `target_parameters` |
| Destillation | Response-Destillation über OpenAI-kompatible Endpunkte (Cache, Kostenlimit, Judge); Logit-Destillation nur mit lokalem Teacher |
| Evaluation | exact match, Feld-Genauigkeit, gepaarter Bootstrap (95-%-CI), Holdout-Loss/Perplexity, Judge |
| Export | Adapter, Merge, GGUF (llama.cpp), fertiger llama-swap-Eintrag |
| Bedienung | CLI und lokale Web-UI (Wizard im Stil gängiger Finetuning-Dienste) |

## Voraussetzungen

- Linux (getestet), Python ≥ 3.12, [`uv`](https://docs.astral.sh/uv/)
- GPU mit CUDA; 8 GB VRAM genügen für Modelle bis ~1,5 B (bf16) bzw. ~3 B (4-bit)
- Optional: `llama.cpp`-Checkout für GGUF-Export, `pdftotext` (poppler) für PDF-Quellen

## Installation

```bash
uv sync --group dev          # exakt uv.lock
uv run python -m tuner hardware
```

## Schnellstart

```bash
# 1. Was kann dieses Modell, wie wird es trainiert?
uv run python -m tuner inspect --model Qwen/Qwen3-0.6B

# 2. Passt es auf diese Maschine?
uv run python -m tuner plan --model Qwen/Qwen3-0.6B --seq-len 512

# 3. Daten prüfen (blockiert bei Leakage, leeren Antworten, Template-Mix)
uv run python -m tuner validate --data data/santa.jsonl --model Qwen/Qwen3-0.6B

# 4. Trainieren
uv run python -m tuner train --model Qwen/Qwen3-0.6B --data data/santa.jsonl \
  --out runs/santa --steps 60 --lr 2e-4 --seq-len 256

# 5. Vorher/Nachher
uv run python -m tuner chat --model Qwen/Qwen3-0.6B --prompt "Wer bist du?"
uv run python -m tuner chat --model Qwen/Qwen3-0.6B --adapter runs/santa/adapter --prompt "Wer bist du?"

# 6. Web-UI
make serve                    # http://127.0.0.1:8000
```

Ein vollständiger Lauf auf einer RTX 4060 (Qwen3-0.6B, 60 Schritte, 24 Beispiele):
Loss 5,44 → 0,75, VRAM-Peak 1,36 GB, 9,5 s.

## Daten erzeugen

Alle Generatoren schreiben einen Report (`written`, `dropped` mit Begründung, Kosten, Cache-Treffer)
und verweigern den Start ohne Kostenlimit.

```bash
# Dokumente: Chunking, Teacher erzeugt Paare, Belegprüfung gegen den Chunk, Judge-Filter
uv run python -m tuner dataset from-docs --input handbuch.txt --out data/docs.jsonl \
  --base-url http://127.0.0.1:8080/v1 --teacher-model qwen2.5-7b-instruct --no-auth \
  --max-cost 0 --max-chunks 10 --chunk-size 420

# Extraktion aus strukturierten Daten (Ziel steht in der Quelle, keine Halluzination)
uv run python -m tuner dataset from-csv --input sms.csv --out data/sms.jsonl \
  --keys betrag,kategorie,haendler

# Logs/Tickets
uv run python -m tuner dataset from-logs --input tickets.jsonl --out data/tickets.jsonl

# Varianten bestehender Beispiele
uv run python -m tuner dataset augment --input data/sms.jsonl --out data/aug.jsonl \
  --variants 2 --base-url ... --teacher-model ... --max-cost 1.00

# Leakage-sicherer Split
uv run python -m tuner dataset split --input data/all.jsonl --out data/train.jsonl \
  --eval-out data/eval.jsonl --eval-ratio 0.15
```

Für Rechtssprache existiert ein eigenständiges Werkzeug ohne Modell- und GPU-Bedarf:
[`tools/legal_dataset.py`](tools/README.md) baut aus der Bundes-Testphase-API einen
`prompt`/`completion`-Korpus (Entscheidungen und Gesetzestexte, Chunking, Dedup, Split, Manifest).

## Training

```bash
uv run python -m tuner train \
  --model ibm-granite/granite-3.1-1b-a400m-instruct \
  --data data/legal/train.jsonl --out runs/legal \
  --steps 300 --lr 2e-4 --seq-len 512 --batch 2
```

Wichtige Optionen:

| Option | Bedeutung |
|---|---|
| `--moe-strategy shared_attention\|all_experts\|router` | MoE-Strategie; `all_experts` nutzt für fused Experten PEFT `target_parameters` |
| `--teacher DIR --alpha-distill 0.5 --temperature 2` | Logit-Destillation (nur lokaler Teacher, gleicher Tokenizer) |
| `--allow-cpu-offload` | Modell passt nicht in VRAM: Host-RAM + Streaming (langsam; mit `all_experts` unzulässig) |
| `--target-effective-batch N` | effektive Batchgröße, unabhängig von der GPU-Zahl |
| `--moe-strategy` bei Granite 1B | `all_experts` läuft auf 8 GB; OLMoE (13,8 GB) braucht ~14 GB pro Gerät |

Der Preflight prüft Modell, Daten und Speicher **vor** dem ersten Schritt und bricht mit Zahlen ab,
statt mitten im Lauf in einen OOM zu laufen.

### Beispiel: alle Experten trainieren (Granite 3.1 MoE 1B, 8 GB)

```
inspect:  arch=granitemoe, 1,335 B total / 0,429 B aktiv  (IBM: "1B, 400M active")
          fused experts = block_sparse_moe.experts.gate_up_proj, …down_proj
train:    --moe-strategy all_experts --steps 20 --seq-len 256 --batch 4
          20 Schritte · 8,3 s · VRAM-Peak 6,36 GB · Loss 3,64 → 0,42
adapter:  target_parameters = [gate_up_proj, down_proj]
          96 von 288 Adapter-Tensoren liegen in den Experten
chat:     Basis  → "I am an artificial intelligence designed to assist…"
          Tuned  → "Hohoho! Ich bin der Weihnachtsmann vom Nordpol, wo die Wichtel…"
```

Granite antwortet im Ausgangszustand englisch; nach dem Training kommt die Persona auf Deutsch.
`all_experts` erreicht die fused Expertentensoren über PEFT `target_parameters`, während Basisgewichte
und Router unverändert bleiben. Zum Vergleich: OLMoE (13,8 GB fused Experten) passt nicht in 8 GB —
der Planer lehnt dort mit Zahl ab, statt einen OOM zu riskieren.

## Multi-GPU und Multi-Node

```bash
# Plan für eine andere Maschine (ohne sie zu besitzen)
uv run python -m tuner plan --model meta-llama/Llama-3.2-1B --hardware plan.json

# Start über torchrun (c10d-Rendezvous, elastische Restarts)
torchrun --nnodes=2 --nproc-per-node=8 --rdzv-endpoint=node0:29511 -m tuner.train ...
```

`cluster.toml` beschreibt Knoten; geprüft werden doppelte Hosts, ungültige Ports, gemischte
bf16-Fähigkeiten und ein **Shared-Filesystem-Probe** vor dem Start (Rank 0 schreibt, jeder Knoten
liest und schreibt zurück). Unter Slurm wird `SLURM_*` gelesen, `--plan slurm` erzeugt das
`srun`-Kommando. Für Elastic-Restarts bleibt die effektive Batchgröße konstant oder der Lauf bricht ab.

## Evaluation

Loss ist kein Qualitätsmaß. Vier Kennzahlen, je nach Aufgabe:

```bash
# Extraktion: Feld-Genauigkeit + gepaarter Bootstrap
uv run python -m tuner eval --model ... --adapter runs/x/adapter \
  --data data/eval.jsonl --keys betrag,kategorie,haendler

# Stil-/Sprachkorpus: Holdout-Loss und Perplexity auf ungesehenen Zeilen
uv run python -m tuner eval --model ... --adapter runs/x/adapter --data data/legal/eval.jsonl --loss

# Export-Kontrolle: Basis vs. Adapter vs. GGUF auf demselben Satz
uv run python -m tuner eval --model Qwen/Qwen3-0.6B --adapter runs/x/adapter \
  --data data/eval.jsonl --keys betrag,kategorie \
  --gguf http://127.0.0.1:8080/completion --gguf-model mein-modell
```

### Export-Kontrolle: dasselbe Modell vor und nach dem GGUF-Export

Ein Modell, das im Training gut aussieht, kann nach dem Export schlechter werden — durch
Quantisierung, abweichende Template-Behandlung in llama.cpp oder unterschiedliche Decoding-Parameter.
`tuner eval --gguf` prüft das auf **einem** Satz:

- Die Prompts werden **einmal** gerendert und derselbe String geht an alle drei Pfade.
- Alle Pfade nutzen identisches Greedy-Decoding (`temperature=0`), dieselben Stop-Tokens und dieselbe
  maximale Antwortlänge.
- Bewertet werden exact match und Feld-Genauigkeit, dazu ein gepaarter Bootstrap
  (GGUF ↔ Adapter und Adapter ↔ Basis) mit 95-%-Konfidenzintervall.
- Die Toleranz (`--tolerance`, Standard 0,02) wird **berichtet, nicht durchgesetzt**: der Export
  bricht nie ab, der Report nennt „inside tolerance" oder „WARNING".

| Pfad | Datei | Exact record | geparst |
|---|---|---|---|
| Basis (Transformers) | – | 0/12 | 12/12 |
| Adapter (PEFT) | 20 MB | **12/12** | 12/12 |
| GGUF f16 | 1,2 GB | **12/12** | 12/12 |
| GGUF Q4_K_M | 379 MB (5,24 BPW) | **12/12** | 12/12 |

Qwen3-0.6B mit SMS-Extraktions-Adapter, 12 Beispiele, `keys=betrag,kategorie,haendler`.
GGUF gegen Adapter: **+0,000 [+0,000, +0,000]** · Adapter gegen Basis: +1,000 [+1,000, +1,000] ·
Gate: innerhalb der Toleranz.

Bei 12 Beispielen ist das Konfidenzintervall nullbreit, sobald alle Beispiele gleich abschneiden. Die
Aussage lautet deshalb „kein messbarer Rückgang auf diesem Set", nicht „Q4 ist verlustfrei". Für ein
belastbares Gate braucht es 100+ Beispiele und eine Aufgabe, bei der Fehler tatsächlich vorkommen.

Q4 wurde mit einem selbst gebauten `llama-quantize` erzeugt (`cmake -B build-quant -DLLAMA_CURL=OFF`
und `cmake --build build-quant --target llama-quantize`); das llama-swap-Image enthält das Binary nicht.

Beispiel (Granite 3.1 1B MoE, Rechtssprach-Korpus, 300 Schritte): Holdout-Loss 2,097 → 1,752
(Perplexity 8,14 → 5,77). Beispiel (Qwen3-0.6B, SMS-Extraktion, 80 Schritte): Feld-Genauigkeit
Basis 0/12 → Tuned 12/12, Bootstrap +1,000 [+1,000, +1,000].

Details und Grenzen der Messungen: [`docs/QUALITY.md`](docs/QUALITY.md).

## Export nach llama.cpp / llama-swap

```bash
uv run python -m tuner export --model ... --adapter runs/x/adapter --merge runs/x/merged
uv run python -m tuner export --model runs/x/merged --gguf runs/x/model-f16.gguf --llama-cpp ~/llama.cpp
```

`llama_swap_entry()` erzeugt den passenden `models:`-Block. Ohne llama.cpp-Checkout wird der Export
mit Begründung abgelehnt, nicht vorgetäuscht.

## Projektstruktur

```
tuner/
  profile.py     Modell-Erkennung (Zielmodule, Template, MoE, Multimodal-Guard, Base-Hash)
  hardware.py    Inventur und Planer (pro Rank, DDP/QLoRA/FSDP)
  launcher.py    Cluster, Rank-Abbildung, torchrun/slurm, Shared-FS-Probe
  data.py        Formate, Maskierung, Padding, Validator
  train.py       Trainingsschleife, Logit-Destillation, CPU-Offload, Checkpoints
  distill.py     API-Teacher (Cache, Kostenlimit, Judge), Destillationslösungen
  logit.py       Token-Level-Destillation (lokaler Teacher)
  evaluate.py    exact match, Felder, Bootstrap, Holdout-Loss
  dataset.py     Builder: Dokumente, CSV, Logs, Augmentation, Split
  export.py      Merge, GGUF, llama-swap-Eintrag, Adapter-Kompatibilität
  web.py         FastAPI + SSE, Wizard
tools/
  legal_dataset.py   Rechtssprach-Korpus aus der Bundes-API (stdlib only)
  mutate.py          Mutanten für das Paket
  mutate_legal.py    Mutanten für das Korpus-Werkzeug
  secrets.py         Secret-Scan
tests/           173 Tests, inkl. 2-Rank-DDP-Simulation über gloo
```

## Tests und Nachweise

```bash
make gauntlet    # ruff, mypy, pytest, Coverage, 12 Mutanten, pip-audit, Secret-Scan
make smoke       # echter 60-Schritt-Lauf
```

Der Gauntlet ist ein einzelner Einstiegspunkt, alle Zahlen stehen in [`EVIDENCE.md`](EVIDENCE.md)
mit Commit-Hash und Umgebung. Die Mutationstests sind keine Dekoration: sie haben zwei echte
Testlücken und einen stillen Adapter-Fehler aufgedeckt.

## Grenzen

- **Kein echtes Multi-GPU-Training verifiziert.** Rank-Mapping, Launcher und Shared-FS sind getestet,
  NCCL-Skalierung nicht. `make gauntlet` läuft auf der Zielmaschine unverändert.
- **MoE-Training mit riesigen fused Experten** (z. B. OLMoE, 13,8 GB) passt nicht auf 8 GB; der Planer
  lehnt mit Zahl ab. Granite 3.1 1B-A400M (2,67 GB) ist das Referenzmodell für 8 GB.
- **Rechtssprache:** Stil ist trainierbar (Holdout-Loss sinkt messbar), **Zitate werden erfunden**.
  Für Rechtsberatung müssen Zitate aus Retrieval kommen, nicht aus Gewichten.
- **Multimodal** wird erkannt und verweigert, nicht halb unterstützt.
- **Logit-Destillation** nur mit lokalem Teacher (API liefert keine Logits).
- **Qualität** ist nicht automatisch gut: die Tests belegen die Pipeline, nicht das Ergebnis.
  Jeder Lauf braucht Evaluation und eine menschliche Stichprobe.

## Daten und Lizenzen

- Der Code steht unter der [MIT-Lizenz](LICENSE).
- **Nicht** unter MIT stehen die Inhalte, die als Trainingsdaten erzeugt oder abgerufen werden.
  `tools/legal_dataset.py` nutzt die Testphase-API des Bundes, für die noch keine
  Nutzungsbedingungen festgelegt sind; das Manifest des Werkzeugs schreibt das fest.
- Die Beispiel-Daten unter `data/demo` und `data/santa.jsonl` sind synthetisch und dürfen frei
  verwendet werden.
- Trainierte Adapter können Inhalte aus den Trainingsdaten reproduzieren; vor Veröffentlichung
  prüfen (Personenbezug, Urheberrecht, Berufsgeheimnis).
