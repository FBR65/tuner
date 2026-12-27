# tuner

Lokales Auto-Finetuning für beliebige Decoder-LLMs: erkennt selbst, *wie* ein Modell zu tunen ist,
trainiert auf einer GPU oder über mehrere Knoten, exportiert GGUF für llama.cpp / llama-swap.

Basis: die drei Artikel in diesem Ordner (LoRA/QLoRA, Chat-Template- und Padding-Fallen, GGUF).
Spec: `SPEC.md` · Nachweise: `EVIDENCE.md` · Qualitätsmessung: `docs/QUALITY.md`

## Los

```bash
uv sync --group dev
uv run python -m tuner hardware                       # was ist da?
uv run python -m tuner inspect --model Qwen/Qwen3-0.6B
uv run python -m tuner validate --data data/santa.jsonl --model Qwen/Qwen3-0.6B
uv run python -m tuner train --model Qwen/Qwen3-0.6B --data data/santa.jsonl \
  --out runs/santa --steps 60 --lr 2e-4 --seq-len 256
uv run python -m tuner chat --model Qwen/Qwen3-0.6B --adapter runs/santa/adapter --prompt "Wer bist du?"
make serve                                            # Web-UI: http://127.0.0.1:8000
```

## Datensätze bauen

```bash
uv run python -m tuner dataset from-csv   --input sms.csv  --out data/all.jsonl --keys betrag,kategorie
uv run python -m tuner dataset from-logs  --input tickets.jsonl --out data/logs.jsonl
uv run python -m tuner dataset from-docs  --input handbuch.pdf  --out data/docs.jsonl \
  --base-url https://api.example.com/v1 --teacher-model gpt-x --max-cost 3.00 --questions 2
# lokaler Teacher (llama-swap / llama.cpp) ohne Key:
uv run python -m tuner dataset from-docs --input handbuch.txt --out data/hb.jsonl \
  --base-url http://127.0.0.1:8080/v1 --teacher-model qwen2.5-7b-instruct --no-auth \
  --max-cost 0 --max-chunks 10 --chunk-size 420
uv run python -m tuner dataset augment    --input data/all.jsonl --out data/aug.jsonl \
  --variants 2 --base-url ... --teacher-model ... --max-cost 1.00
uv run python -m tuner dataset split      --input data/all.jsonl --out data/train.jsonl \
  --eval-out data/eval.jsonl --eval-ratio 0.15
```

Jeder Lauf schreibt einen Report: geschrieben, verworfen mit Grund, Kosten, Cache-Treffer.

### Rechtssprach-Korpus aus der Bundes-API (ohne Modell, ohne GPU)

`tools/legal_dataset.py` ist ein eigenständiges stdlib-Werkzeug (kein `tuner`-Import): es zieht
Entscheidungen und Gesetzestexte von `https://testphase.rechtsinformationen.bund.de/v1`, extrahiert
die Volltexte deterministisch und schreibt `prompt`/`completion`-JSONL, das `tuner` direkt nutzt.

```bash
uv run python tools/legal_dataset.py --out data/legal --decisions 40 --legislation 8
uv run python tools/legal_dataset.py --out data/bgh --court BGH --date-from 2025-01-01 --decisions 100
uv run python -m tuner validate --data data/legal/train.jsonl --fmt completion --eval data/legal/eval.jsonl
uv run python -m tuner train --model Qwen/Qwen3-0.6B --data data/legal/train.jsonl --out runs/legal --seq-len 1024
```

Ergebnis: `corpus.jsonl`, `train.jsonl`, `eval.jsonl`, `manifest.json` (Filter, Dokumente, SHA-256,
Lizenzhinweis). Antworten werden gecacht (`.cache/legal/`), 429/5xx werden respektiert.
Alle API-Aufrufe, Optionen und Formate: **`tools/README.md`**.

## Was es kann

| Fähigkeit | Kommando / Modul |
|---|---|
| Architektur-, Template- und Zielmodul-Erkennung aus echten Weight-Namen | `tuner inspect` |
| Plan pro Rank: `single` / `ddp` / `ddp_qlora` / `fsdp`, Multi-Node inkl. Slurm | `tuner plan`, `tuner.hardware`, `tuner.launcher` |
| Datensatz-Prüfung, die Training blockiert (Leakage, leere Antworten, Template-Mix) | `tuner validate` |
| QLoRA/LoRA mit Maskierung, dynamischem Padding, Live-Loss | `tuner train` |
| Logit-Destillation von einem **lokalen** Teacher (gleicher Tokenizer, VRAM-Guard) | `--teacher <dir> --alpha-distill 0.5 --temperature 2` |
| Response-Destillation + Judge über OpenAI-kompatiblen Endpunkt | `tuner distill` |
| Bewertung: exact match, Feld-Genauigkeit, gepaarter Bootstrap | `tuner eval --keys a,b` |
| Bewertung von Stil-/Sprachkorpora: Holdout-Loss/Perplexity | `tuner eval --loss --data eval.jsonl` |
| Merge → GGUF → llama-swap-Eintrag | `tuner export --merge DIR --gguf x.gguf --llama-cpp ~/llama.cpp` |
| MoE: Erkennung, Default `shared_attention`; `all_experts` auch für fused Experten (PEFT `target_parameters`). Referenz: Granite 3.1 1B-A400M läuft auf 8 GB; OLMoE (13,8 GB) braucht ~14 GB VRAM | `--moe-strategy` |

## Grenzen (bewusst)

- Text-only: multimodale Checkpoints werden erkannt und **verweigert**, nicht halb unterstützt.
- Ein API-Teacher kann keine Logits liefern → `--teacher` muss ein lokales Verzeichnis sein.
- Multi-Node ist über Rank-Mapping, Launcher-Zeilen und Shared-FS-Probe getestet, nicht auf echter
  Cluster-Hardware gemessen (siehe `EVIDENCE.md` §7).
- Der GGUF-Export braucht ein llama.cpp-Checkout (`~/llama.cpp` mit `convert_hf_to_gguf.py`).

## Tests

```bash
make gauntlet   # lint, types, tests, coverage, 6 Mutanten, pip-audit, Secret-Scan
make smoke      # echter 60-Schritt-Lauf
```
