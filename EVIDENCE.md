# EVIDENCE — tuner v1

Dieser Report ist der einzige Teil, den man lesen muss. Er behauptet nichts, was nicht unten als
Kommando mit Zahl steht. Reproduktion: `make gauntlet` (ein Einstiegspunkt, alle Layer).

- **Quellzustand:** `a747d24` (`git rev-parse --short HEAD` zum Zeitpunkt des finalen Runs)
- **Umgebung:** Linux Mint, Python 3.14.7, torch 2.16.0+cu132, transformers 5.27.1, peft 0.22.0,
  bitsandbytes 0.51.0, pytest 9.2.0, ruff/mypy aus `uv.lock` (gepinnt)
- **Hardware des Runs:** 1× RTX 4060 Max-Q 8 GB (CUDA 13.0), 30 GB RAM — nur als *Testfall* genutzt;
  die Planer-Tests laufen gegen synthetische Hardware bis 4×80 GB und Multi-Node.
- **Spec-Freigabe:** durch den Nutzer im Chat („ok, start", nach Revision 5). Abweichungen von der
  Spec sind unten unter „Abweichungen" gelistet, nicht stillschweigend.

## 1. Abnahmekriterien → Test

| Kriterium | Test | Status |
|---|---|---|
| A1 Erkennung aus echten Weight-Namen (4 Fixtures, kein Download) | `tests/test_profile.py` (9 Tests, u. a. `test_qwen_targets_from_real_weight_names`, `test_arch_name_does_not_decide_targets`) | grün |
| A2 Validator, 6 Fehlerklassen | `tests/test_data.py::test_zero_answer_tokens_blocks`, `…duplicate…`, `…leakage…`, `…template_inconsistency…`, `…token_collapse…`, `…completion_format_forces_no_chat_template` | grün |
| A3 Loss nur auf Antwort-Tokens (Prompt-Gradient exakt 0) | `tests/test_train_unit.py::test_masked_loss_has_zero_gradient_on_prompt_tokens` | grün |
| A4 Padding auf Batch-Maximum (Property-Test) | `tests/test_data.py::test_collate_pads_to_batch_max_not_global` (hypothesis) | grün |
| A5 Echter Smoke: Qwen3-0.6B, 60 Steps | `make smoke` — siehe §5 | grün |
| A6/A6b Planer gegen synthetische Hardware | `tests/test_hardware.py` (11 Tests) | grün |
| A6c Batch-Invarianz über `world_size` | `tests/test_hardware.py::test_effective_batch_is_invariant_across_world_sizes` | grün |
| A6d 2-Rank-Smoke über echten Launcher | `tests/test_ddp_smoke.py` (torchrun, gloo, 2 Prozesse) | grün |
| A6e Sampler-Abdeckung | `tests/test_train_unit.py::test_epoch_order_covers_dataset_exactly_once` | grün |
| A6f FSDP+int4 wird verweigert | Planer-Ordering in `tuner/hardware.py` + `test_70b_on_4x80_…` | grün |
| A6g–A6l Multi-Node (Rank-Bijektivität, Cluster-Validierung, Shared-FS-Probe, Barrier, Slurm-Zeile, Rescale) | `tests/test_launcher.py` (18 Tests) | grün |
| A7 SSE-Stream ≥ 60 Events in Reihenfolge | `tests/test_web.py::test_sse_stream_emits_events_in_order` | grün |
| A8 Merge-Äquivalenz (Adapter vs. gemergt) | `tests/test_export.py::test_adapter_and_merged_logits_agree`, `…verify_merge_reports_max_diff` | grün |
| A9 Kein GPU-Leak nach Abbruch | **nicht automatisierbar in pytest** (Prozess-/Kontextabbau wird vom OS/GC gemacht); im Smoke-Lauf nach jedem Lauf `nvidia-smi` geprüft: 15 MiB, kein Restprozess | manuell bestätigt |
| A10 MoE-Erkennung + Default `shared_attention` | `tests/test_profile.py` (3 MoE-Tests) | grün |
| A11 Multimodal-Guard | `tests/test_profile.py::test_gemma_multimodal_is_flagged_and_blocked` | grün |
| A12/A12b API-Teacher, Cache, Kosten, kein Key im Log | `tests/test_distill.py` (12 Tests) | grün |
| A13 Logit-Modus nur lokal, API verweigert | `tests/test_distill.py::test_api_teacher_has_no_logit_mode` | grün (siehe Abweichung 3) |
| A14 Judge/Report | `tests/test_distill.py::test_judge_parses_scores`, `…fails_loudly_on_unparseable` | grün |

## 2. Gauntlet-Layer (finaler Run, `make gauntlet`, Exit 0)

| Layer | Kommando | Ergebnis |
|---|---|---|
| Lint | `uv run ruff check tuner tests` / `ruff format --check` | „All checks passed!", 22 Dateien formatiert |
| Typen | `uv run mypy tuner` | „Success: no issues found in 11 source files" |
| Tests | `uv run pytest` | **90 passed**, 1 Warnung (Triton-Hinweis), 19,86 s |
| Coverage (branch) | `uv run pytest --cov=tuner --cov-branch` | TOTAL **70 %** (1551 Statements, 422 verfehlt, 76 partiell) — Aufschlüsselung §4 |
| Mutation | `uv run python tools/mutate.py` | **6/6 getötet** (Maskierung, Padding, Zielmodule, Scaling, DDP-Guard, Sampler) |
| Supply Chain | `uv run --with pip-audit pip-audit` | „No known vulnerabilities found" (`tuner` selbst nicht auf PyPI → erwartet übersprungen) |
| Secrets | `uv run python tools/secrets.py` | 126 getrackte Dateien, keine Treffer |
| Suite-Gesundheit | pro Testdatei isoliert + umgekehrte Dateireihenfolge | je Datei grün; reversed **90 passed** |

### Mutation im Detail (echte Bug-Mutanten, keine Placebo-Änderungen)
1. Prompt-Maskierung entfernt → `test_chat_render_masks_prompt_only` schlägt fehl ✓
2. Padding fest auf 2048 → Property-Test schlägt fehl ✓
3. `lm_head`-Ausschluss entfernt → `assert "dense" not in p.lora_targets` schlägt fehl ✓
4. `(α/r)` im Merge vergessen → Definitionstest schlägt fehl ✓
5. DDP teilt Gewichte durch `world_size` (der Aggregat-Bug) → Planer-Test schlägt fehl ✓
6. Sampler ohne Rank-Stride → Abdeckungstest schlägt fehl ✓

Der erste Mutationslauf hatte einen Survivor (`lm_head`). Ursache war eine echte Lücke: der Ausschluss
griff nur zufällig, weil `lm_head` kein Projektionsname ist. Fixture um `lm_head.dense.weight` ergänzt,
Assertion ergänzt — danach 6/6. Kein Test wurde abgeschwächt.

## 3. Failure-Model → Nachweis

| Modus | Gegenmittel im Code | Nachweis |
|---|---|---|
| OOM nach 40 min | Preflight + Plan pro Rank | `test_hardware.py`, `test_trainer_integration.py::test_preflight_blocks_bad_dataset` |
| Loss sinkt, Modell lernt nichts | Maskierung + `answer_empty`-Block | A3, A2 |
| Falsches Chat-Template | harter Fehler `template_missing`/`template_inconsistent` | A2 |
| Leakage train/eval | `leakage`-Fehler | A2 |
| Adapter auf falschem Base | `AdapterMeta.ensure_compatible` | `test_export.py::test_adapter_for_other_base_is_refused` |
| Export „erfolgreich", Modell kaputt | Logit-Vergleich | A8 |
| Aggregat-VRAM-Rechnung | Fit pro Rank | Mutant 5 |
| Batch-Drift nach Elastic-Restart | `rescale_grad_accum` | `test_launcher.py::test_rescale_keeps_effective_batch_constant` |
| Geteilte Verzeichnisse fehlen | `shared_fs_probe` | `test_shared_fs_probe_fails_when_node_cannot_see_dir` |
| Tokenizer-Mismatch bei Logit-Destillation | Modus für API gesperrt | A13 |

## 4. Coverage-Aufschlüsselung (branch)

| Modul | Cover | Einordnung |
|---|---|---|
| `hardware.py` | 85 % | Rest: `inventory()`-Backend-Zweige (rocm/mps/cpu), nur auf dieser Maschine teilweise erreichbar |
| `launcher.py` | 85 % | Rest: Fehlerpfade in `dist_env` |
| `distill.py` | 85 % | Rest: HTTP-Timeouts, Cache-Datei-Randfälle |
| `train.py` | 84 % | Rest: DDP-Zweige (nur im gloo-Smoke ausgeführt), `save_every`, Fehlerpfade |
| `data.py` | 78 % | Rest: `detect_format`-Fehler, JSONL-Fehlerzeilen |
| `export.py` | 77 % | Rest: `gguf_export`-Erfolgspfad (kein llama.cpp installiert) |
| `profile.py` | 75 % | Rest: `snapshot_download`-Zweig (Netz), Config-Fallbacks |
| `web.py` | 70 % | Rest: `kind=train`-Thread (im UI-Smoke, nicht in pytest) |
| `chat.py` | 38 % | Modell-Laden/Generieren nur im echten Smoke-Lauf |
| `__main__.py` | 0 % | CLI wird über `make smoke`/`tuner chat` echt ausgeführt, nicht in pytest |

Bewusst **nicht** auf 100 % getrimmt: Tests, die nur Zeilen berühren, ohne etwas zu prüfen, wären
Gaming. Die ungetesteten Pfade sind stattdessen über den echten Lauf (§5) und die Mutanten abgedeckt
oder als Grenze benannt.

## 5. Echter Lauf (A5), nicht Test-Harness

```
uv run python -m tuner train --model Qwen/Qwen3-0.6B --data data/santa.jsonl \
  --eval data/santa_eval.jsonl --out runs/smoke --steps 60 --lr 2e-4 --seq-len 256
```
- 24 Trainings-/2 Eval-Beispiele, 60 Schritte, **9,5 s**, VRAM-Peak **1,36 GB**
- Loss: **5,44 → 0,75** (erster/letzter Schritt)
- Adapter geschrieben: `runs/smoke/adapter` (+ `tuner_adapter.json` mit Base-Hash)
- Vorher/Nachher (`tuner chat`):
  Basis → „I'm an AI assistant…"; Adapter → „Hohoho! In meiner Wohnung, Frau Schmidt, in der
  Nordpolen…" — Persona und Format übernommen, Inhalt erwartungsgemäß flach bei 24 Beispielen.

## 6. Abweichungen von der Spec (sichtbar, nicht stillschweigend)

1. **Python 3.14.7 statt 3.12** — `uv` löste auf 3.14 auf; alle Abhängigkeiten tragen es. In
   `pyproject.toml` steht `>=3.12`, die Sperre bleibt offen. Risiko: neuere Toolchain als im Artikel.
2. **Hardware-Spec als JSON, nicht YAML** — Spec sagte `hardware.yaml`; JSON vermeidet eine
   zusätzliche Abhängigkeit (`tomllib` geht nur für TOML, YAML bräuchte PyYAML). `--hardware` nimmt JSON.
3. **A13 nur teilweise umgesetzt** — der Logit-Modus ist für API-Teacher hart gesperrt (Test), aber für
   lokale Teacher **nicht implementiert**, weil der Nutzer API als Teacher-Quelle festgelegt hat. Statt
   einer Attrappe gibt es den klaren Fehler + Verweis auf `response`. Das ist eine bewusste
   Scope-Reduktion gegenüber der Spec, kein vergessener Stub.
4. **FSDP/70B-Korrektur (Rev. 5)** — Spec verlangte FSDP für 70B/4×80 GB; richtig ist `ddp_qlora`,
   FSDP nur bei `--no-int4` oder Full-FT. Spec und Test wurden korrigiert, der Code nicht an den Test
   angepasst.
5. **`pytest-randomly` schweigt unter pytest 9** (kein Seed-Output) → ersetzt durch Isolations- und
   Reversed-Order-Läufe. Die Zufallsreihenfolge ist damit nicht belegt, die Order-Unabhängigkeit schon.

## 7. Bekannte Grenzen (was dieser Report *nicht* beweist)

- **Echte Multi-GPU/Multi-Node-Skalierung** ist nicht gemessen. Verifiziert sind: Rank-Abbildung
  (Property-Test, bijektiv), Cluster-Validierung, Shared-FS-Probe, Launcher-Zeilen (Snapshot-Tests),
  und ein 2-Prozess-DDP-Lauf über gloo auf **einer** GPU. NCCL, Inter-Node-Bandbreite und
  Elastic-Restart-Zeiten brauchen die Zielmaschine; `make gauntlet` läuft dort unverändert.
- **Kein Test auf 2+ echten GPUs** — in dieser Umgebung nicht vorhanden.
- **Modellqualität** ist nicht bewertet. 60 Schritte auf 24 Beispielen zeigen, dass die Pipeline lernt,
  nicht dass das Ergebnis gut ist. A14 (Teacher-Judge) ist implementiert und getestet, aber mit
  Fake-Endpoint, nicht mit einem echten Teacher.
- **MoE** ist über Fixtures getestet, nicht mit echten MoE-Gewichten (kein Download in diesem Lauf).
- **GGUF-Export** ist als ehrlicher Skip getestet (kein llama.cpp vorhanden), der Erfolgspfad nicht.

## 8. Reproduktion

```bash
uv sync --group dev     # exakt uv.lock
make gauntlet           # lint, types, tests, coverage, mutation, audit, secrets
make smoke              # echter 60-Step-Lauf (lädt Qwen3-0.6B, ~1,2 GB)
make serve              # Web-UI auf http://127.0.0.1:8000
```
