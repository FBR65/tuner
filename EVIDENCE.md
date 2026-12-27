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

---

# Nachtrag (Rev. 6) — llama.cpp, MoE-Gewichte, Logit-Destillation, Qualitätsmessung

**Quellzustand:** `1e51e91` · **119 Tests**, Coverage **71 %** (1912 Statements), **8/8 Mutanten**,
`pip-audit` und Secret-Scan (135 Dateien) sauber, `make gauntlet` Exit 0.

## 9. llama.cpp / llama-swap (echter Erfolgspfad)

Nicht mehr Skip, sondern gemessen:

```
merge_adapter_to_dir("Qwen/Qwen3-0.6B", "runs/smoke/adapter", "runs/smoke/merged")
convert_hf_to_gguf.py runs/smoke/merged --outfile …/santa-f16.gguf --outtype f16
```
- Merge + Konvertierung: **1,19 GB** GGUF, `n_tensors = 310`, `arch = qwen3`, Chat-Template eingebettet
  (mit `gguf.GGUFReader` geprüft).
- Serviert über den vorhandenen llama-swap-Container (`unified-cuda`) mit **temporärer** Config
  (die produktive `config.yaml` wurde nicht angefasst):
  `GET /v1/models` → `santa`; Chat-Completion →
  „Hohoho! In meiner Wohnung, Frau Schmidt, in der Nordpolen…" — gleiche Persona wie über Transformers,
  also ist der Export nicht nur strukturell gültig, sondern benutzbar.
- `llama_swap_entry()` erzeugt den passenden `models:`-Block (`llama-server … -m <gguf>`), damit das
  Modell ohne Handarbeit in llama-swap landet.
- Voraussetzung dokumentiert: `~/llama.cpp` mit `convert_hf_to_gguf.py` + `conversion/`,
  Python-Paket `gguf`, `sentencepiece`.

## 10. MoE mit echten Gewichten (`allenai/OLMoE-1B-7B-0924`, 13,8 GB)

Erkennung gegen echte Shards: `arch=olmoe`, **6,92 B gesamt / 1,28 B aktiv**, 64 Experten,
`chat_template=None` → `completion`-Format erzwungen, Zielmodule nur `q/k/v/o_proj`,
kein Experten-Pfad, `moe_strategy=shared_attention`.

**Der entscheidende Fund:** `bnb_quantizable = 0.054`. Nur 5 % der Parameter liegen in `nn.Linear`;
die Experten sind ein fused 3D-Tensor, den bitsandbytes nicht quantisiert. Der Planer rechnet jetzt
mit 13,2 GB statt 4,1 GB und **verweigert auf 7,6 GB**:

```
cannot plan: model of 6.9B at seq_len=256 needs about 13.2 GB with the least aggressive setting,
but the smallest device has 7.6 GB (1 device(s), 7.6 GB in total).
```
Vor diesem Fix lief derselbe Lauf in einen echten OOM (`7,59 GiB in use, 7,19 MiB free`) — der Guard
hat also nicht theoretisch, sondern an einem gemessenen Fehler gegriffen.

**Zweiter Fund:** der Experten-Pattern `experts.experts.*.w1` matchte nichts, PEFT warnte nur und baute
den Adapter still ohne Experten. Jetzt: (a) Pattern wird aus dem echten Pfad gebaut
(`block_sparse_moe.experts.*.w1`, Test), (b) `all_experts`/`router` werden bei fused Experten mit
Begründung **verweigert**, (c) nach `get_peft_model` wird geprüft, dass mindestens ein Expertenmodul
einen Adapter hat — sonst `RuntimeError` statt stillem Teil-Training.

Training auf MoE-Gewichten selbst ist auf dieser GPU **nicht möglich** (13,2 GB > 7,6 GB); das ist eine
Hardware-Grenze, keine Code-Lücke. Der Codepfad ist über ein echtes transformers-MoE (tiny Mixtral,
Experten als `nn.Linear`) end-to-end getestet: Preflight, 2 Schritte, Adapter gespeichert, keine
Experten im Adapter (`test_moe_training_targets_experts_when_asked`).

## 11. Logit-Destillation (jetzt implementiert, nicht mehr gesperrt)

`L = α·CE + (1−α)·T²·KL(teacher/T ‖ student/T)`, nur auf Antwort-Tokens.
Nachweise (`tests/test_logit.py`, 12 Tests):
- Formel gegen Handrechnung (**1e-5**), α=1 ⇒ reines CE, α=0 ⇒ reines KL,
  T²-Skalierung (`warm/cold ≈ 16` bei T 4 vs. 1),
- **kein Gradient** auf maskierten Positionen (auch im KL-Term),
- Vocab-Mismatch, α∉[0,1], T≤0 werden abgelehnt,
- API-Teacher im Logit-Modus ⇒ klarer Fehler; lokaler Teacher ⇒ Tokenizer-Hash muss exakt passen,
- gemeinsamer VRAM-Guard (`joint_fits`).
Mutanten „KL ignoriert Maske" und „T² fehlt" wurden von genau diesen Tests getötet.

## 12. Qualitätsmessung (`tuner eval`, `docs/QUALITY.md`)

- `field_accuracy` (pro JSON-Schlüssel + ganzer Datensatz, numerisch/case-insensitiv normalisiert),
- `exact_match_rate` (whitespace/case-normalisiert),
- `paired_bootstrap` (2 000 Resamples, 95-%-CI, `significant` nur wenn CI 0 ausschließt),
- `run_eval` paart Basis- und Adapterantworten auf einem Holdout-Set; Verdrahtung mit Fake-Session
  getestet, damit die Logik ohne Modelllauf prüfbar bleibt.
Grenzen (bewusst, in `docs/QUALITY.md` benannt): Judge braucht Kalibrierung, Regression-Suite und
menschliche Stichproben sind nicht automatisierbar, Perplexity auf Holdout ist nicht im Eval-Report.

## 13. Was weiterhin nicht bewiesen ist

- MoE-**Training** auf echten MoE-Gewichten (Hardware-Grenze, s. o.).
- GGUF-Qualität jenseits einer Stichprobe (eine Completion, keine Messreihe).
- Echte Multi-GPU-/Multi-Node-Skalierung (unverändert: nur gloo-Simulation + Planer-Tests).

---

# Nachtrag (Rev. 7) — `all_experts` auf fused MoE

**Quellzustand:** `b7654cd` · **120 Tests**, Coverage **70 %**, **10/10 Mutanten**, `make gauntlet` Exit 0.

## 14. Was gebaut wurde

`probe_model()` instanziiert die Architektur auf dem **meta-Device** (kein RAM, kein Download, keine
Whitelist) und liefert (a) den Anteil der Parameter in `nn.Linear` — also was bitsandbytes quantisieren
kann — und (b) Namen und Shapes der fused Experten-Parameter. Für OLMoE real gemessen:

```
fused_expert_params = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
bnb_quantizable     = 0.054
```

Der Trainer baut daraus `LoraConfig(target_parameters=[...])`. PEFT wendet LoRA dann **blockweise pro
Experte** an: aus `(E, d, k)` werden `lora_A (E·r, k)` und `lora_B (d, E·r)`, also `E·r·(d+k)` pro
Schicht — die `r·(d+k)`-Formel aus Teil 1, mal Expertenzahl. Suffix-Matching über alle Layer wurde
empirisch geprüft (2 Layer → 8 Adapter-Parameter).

Zwei Schutzregeln statt stiller Teil-Läufe:
1. Nach `get_peft_model` wird geprüft, dass tatsächlich ein Experten-Adapter existiert — sonst `RuntimeError`.
2. `all_experts` zusammen mit `--allow-cpu-offload` wird mit Begründung verweigert: PEFT adaptiert
   Parameter in place, Offload hält sie im Host-RAM.

## 15. Nachweise

- `tests/test_trainer_integration.py::test_moe_training_targets_experts_when_asked`: tiny Mixtral
  (fused `gate_up_proj`/`down_proj`), 2 echte Schritte auf CPU, Adapter gespeichert mit
  `target_parameters` inkl. Experten, `moe_note` verweist auf `target_parameters`.
- `tests/test_train_unit.py::test_expert_offload_combination_is_refused`.
- Neue Mutanten (beide getötet): `target_parameters` entfernt, Offload-Guard entfernt.

**Der erste Mutationslauf hat eine Testlücke gefunden, nicht nur einen Bug:** mein Testumbau war durch
Ruff-Formatierung nie angekommen, der Test prüfte weiter den alten `shared_attention`-Pfad. Erst nach
dem Fix tötet der Mutant. Genau dafür gibt es Mutationstests — die Zahl „10/10" ist erst seit diesem
Lauf aussagekräftig.

## 16. Grenze: auf dieser GPU läuft `all_experts` auf OLMoE nicht

Fused Experten bleiben bf16 (13,8 GB), 4-bit hilft nicht. Zwei Offload-Versuche, beide dokumentiert:

1. `device_map="auto"` → accelerate füllt die GPU bis auf 311 MiB und der nächste Matmul wirft OOM.
2. Mit GPU-Budget (`max_memory` 55 %) → `RuntimeError: unsupported scalarType` im PEFT-Forward, weil
   der Parameter im Host-RAM liegt.

Ergebnis: `all_experts` auf OLMoE braucht **~14 GB VRAM** auf einem Gerät (oder FSDP über mehrere
Geräte mit residenten Experten). Der Planer sagt das vorher mit Zahl, statt in einen OOM zu laufen.
Ein Lauf auf echten OLMoE-Gewichten ist hier deshalb **nicht** erfolgt — das ist eine Hardware-Grenze,
keine offene Code-Stelle; der Codepfad ist am gleichen Architekturtyp (fused, tiny) end-to-end belegt.

---

# Nachtrag (Rev. 8) — `all_experts` auf echten MoE-Gewichten: Granite 3.1 MoE 1B

**Quellzustand:** `2764f29` · **124 Tests**, Coverage **71 %**, **10/10 Mutanten**, `make gauntlet` Exit 0.

## 17. Ergebnis: ja, es läuft — auf 8 GB

`ibm-granite/granite-3.1-1b-a400m-instruct` (Apache-2.0, 2,67 GB bf16):

```
inspect:  arch=granitemoe, params_b=1.335, active_params_b=0.429  (IBM: "1B, 400M active")
          fused_expert_params = (block_sparse_moe.experts.gate_up_proj,
                                 block_sparse_moe.experts.down_proj)
          bnb_quantizable = 0.094
train:    --moe-strategy all_experts --steps 20 --seq-len 256 --batch 4
          20 Schritte, 8,3 s, VRAM-Peak 6,36 GB, Loss 3,64 → 0,42
adapter:  target_modules=[q_proj,k_proj,o_proj,v_proj]
          target_parameters=[block_sparse_moe.experts.gate_up_proj,
                             block_sparse_moe.experts.down_proj]
          96 von 288 Adapter-Tensoren liegen in den Experten
chat:     Basis  → "I am an artificial intelligence designed to assist…"
          Tuned  → "Hohoho! Ich bin der Weihnachtsmann vom Nordpol, wo die Wichtel…"
```

Die Persona **und** die Datensprache (Deutsch) sitzen, obwohl Granite englisch antwortet — die
Experten-LoRA wirkt also tatsächlich. Das ist der erste echte `all_experts`-Lauf auf echten
MoE-Gewichten in diesem Projekt.

## 18. Drei Bugs, die dieser Test gefunden hat

1. **Experten-Erkennung war namensabhängig.** Granite benennt die fused Tensoren im Checkpoint
   `input_linear`/`output_linear`, die instanziierte Architektur dagegen `experts.gate_up_proj`.
   Regel jetzt: **jeder 3-D-Parameter ohne „embed" ist ein fused Expertentensor** — unabhängig vom Namen.
   Test: `test_granite_style_fused_experts_are_found_by_shape_not_name`.
2. **Parameterzahl doppelt gezählt.** `_count_params` addierte `layer0 × n_layers` **plus** alle übrigen
   Layer → 2,565 B statt 1,335 B. Fix: Nicht-Layer-Anteil schließt jeden Layer-Index aus
   (`.layers.\d+.`). Test: `test_param_count_does_not_double_count_layers`.
3. **`active_params` war `total`.** Zwei Ursachen: `num_local_experts`/`intermediate_size` wurden nicht
   gelesen, und die fused Summe wurde mit `n_layers` multipliziert, obwohl die Shapes schon alle Layer
   enthalten. Jetzt 0,429 B — plausibel gegen IBMs 400 M. Test: `test_active_params_use_the_routing_ratio`.

Zusätzlich: Granites Chat-Template ruft `strftime_now()`; unsere Jinja-Umgebung kannte die von
transformers injizierten Helfer nicht → `UndefinedError`. Jetzt werden `strftime_now` und
`raise_exception` bereitgestellt (`test_template_helpers_like_transformers_are_available`).

## 19. Was daraus für OLMoE folgt

Die Grenze aus Rev. 7 bleibt korrekt: OLMoE hat 13,8 GB fused Experten, Granite 2,67 GB. `all_experts`
ist damit keine Frage des Codes mehr, sondern der Modellgröße. Empfehlung im README: für echte
MoE-Trainingsläufe auf 8 GB ist Granite 3.1 1B-A400M das Referenzmodell.

---

# Nachtrag (Rev. 9) — Datensatz-Erzeugung

**Quellzustand:** `fe0807e` · **137 Tests**, Coverage **72 %**, **12/12 Mutanten**, `make gauntlet` Exit 0.

## 20. Was gebaut wurde

`tuner dataset` mit vier Generatoren und einem Split, alle mit Report (`written`, `dropped` + Gründe,
Kosten, Usage, Provenienz):

| Generator | Verhalten |
|---|---|
| `from-docs` | Chunking (≤ size inkl. Overlap), Teacher liefert JSON-Paare, **Belegprüfung gegen den Chunk** (Token-Overlap ≥ 0,6), Judge-Filter, Near-Dup |
| `from-csv` | Prompt-Template + Zielschlüssel, Typkonvertierung (`12.50` → 12.5), leere Ziele werden verworfen |
| `from-logs` | JSONL/JSON, Rollen-Normalisierung (`human`/`gpt`/`from`) , kaputte Zeilen gezählt |
| `augment` | Varianten der User-Turns, Antwort bleibt, Judge-Filter, Near-Dup-Ausschluss |
| `split` | deterministisch per Hash über den User-Text, leakage-sicher, feste Eval-Anzahl |

Gemeinsame Regeln: kein Teacher-Lauf ohne `--max-cost`, Response-Cache, unparsebares Judge-Urteil ist
ein Fehler (und >20 % davon bricht ab).

## 21. Echter Durchlauf (ohne API-Key, mit echten Daten)

```
from-csv   data/demo/sms_big.csv (64 Zeilen) → 64 geschrieben, 0 verworfen
from-logs  data/demo/tickets.jsonl           → 2 geschrieben, 1 verworfen (malformed)
split      64 → 52 train / 12 eval
train      Qwen3-0.6B, 80 Schritte, seq 384, batch 2
           Loss 1,95 → 1,4e-5, VRAM-Peak 2,01 GB, Adapter runs/sms/adapter
eval       12 Beispiele, keys=betrag,kategorie,haendler
           tuned: 12/12 Datensätze exakt · base: 0/12
           gepaarter Bootstrap: +1,000 [+1,000, +1,000] n=12 significant
```

Damit ist die Kette Datensatz → Training → Messung einmal vollständig mit Zahlen belegt.

## 22. Vier Bugs, die dieser Block gefunden hat

1. **`from-csv` Default-Prompt crashte** (`KeyError: 'fields'`): `str.format` kollidierte mit den
   Platzhaltern `{fields}`/`{keys}`. Jetzt werden Zeilenfelder zuerst ersetzt, dann die Sonderplatzhalter.
2. **ChatSession stoppte nicht am Turn-Ende.** Das Modell generierte nach der (korrekten) JSON-Antwort
   weiter (`"…"}"  {"…"}"`), weil nur `eos_token` als Stop-Token gesetzt war, nicht `<|im_end|>`.
   Jetzt werden `<|im_end|>`, `<|end_of_text|>`, `<|eot_id|>` mitgegeben.
3. **`parse_json_answer` nahm „erste bis letzte Klammer"** und scheiterte an wiederholter Ausgabe.
   Jetzt wird das erste **balancierte** Objekt gesucht (mit String-/Escape-Behandlung).
4. **`tuner eval --keys` verglich exact match statt Felder.** Ergebnis war „+0.000, nicht signifikant",
   obwohl das Modell 12/12 Felder korrekt lieferte. Der Bootstrap nutzt jetzt die Feld-Korrektheit pro
   Beispiel — dieselbe Messung, andere (richtige) Kennzahl.

Zusätzlich zwei Testerwartungen an die eigene Spec angepasst: `augment` verlangt `max_cost_usd`
(Spec: kein bezahlter Lauf ohne Limit) und ein systematisch unparsebares Judge-Urteil bricht ab,
statt still zu nullen.

## 23. Was weiterhin offen ist

- `from-docs` und `augment` sind mit einem Fake-Teacher getestet; ein echter Lauf braucht den
  OpenAI-kompatiblen Endpunkt (kein Key in dieser Umgebung). Kostenpfad, Cache und Judge-Abbruch sind
  aber genau die Stellen, die die Tests abdecken.
- Der CSV-Datensatz ist synthetisch (64 Zeilen) — er belegt die Kette, nicht die Modellqualität.

---

# Nachtrag (Rev. 10) — echter Teacher über llama-swap

**Quellzustand:** `a262682` · **141 Tests**, Coverage **72 %**, **12/12 Mutanten**, `make gauntlet` Exit 0.

## 24. Setup

Teacher: `qwen2.5-7b-instruct` über `http://127.0.0.1:8080/v1` (llama-swap, llama.cpp). Dafür zwei
Erweiterungen: `--no-auth` (lokale Endpunkte brauchen keinen Key) und `--max-chunks`/`--chunk-size`
(Kostenkontrolle). Kein Bezahl-Endpunkt, `--max-cost 0` mit Preis 0.

## 25. Echter Datensatz aus einem Dokument

Quelle: `data/demo/handbuch.txt` (Produkthandbuch, 6 Absätze, ~1.400 Zeichen).

```
from-docs, chunk-size 420, max-chunks 10, questions 2, judge-threshold 3
→ 12 Paare behalten, 1 verworfen (ungrounded)
→ 19 Teacher-Requests, 4.212 Prompt- / 984 Completion-Tokens, 21 s
```
Beispiele: „Welche Menge Wasser fasst der Wassertank?" → „1,4 Liter"; „Wann darf der Netzstecker
eingesetzt werden?" → „… erst gesteckt werden, nachdem der Tank eingerastet ist."

## 26. Training und ehrliche Bewertung

```
train: Qwen3-0.6B, 120 Schritte, seq 256, batch 2 → Loss 8,69 → 8,7e-5, VRAM 1,56 GB
judge (mit Quelle):  base 5/15  ·  tuned 7/15  (3 Domänenfragen)
```
Von Hand gelesen: 1 von 3 Antworten korrekt („15 bar"), 2 falsch (Entkalker-Verhältnis, Fehlercode).
Das ist das erwartbare Ergebnis von **12 Beispielen** auf einem 0,6B-Modell — Format und Ton sitzen,
Fakten nur teilweise. Genau deshalb existiert `tuner eval`; hier ist der Judge die einzige Kennzahl,
weil freie Antworten keinen exact match erlauben.

## 27. Drei Bugs, die der echte Teacher gefunden hat

1. **Judge ohne Quelltext.** Die erste Fassung bewertete Q&A-Paare ohne das Dokument und gab
   „Zeit ist nicht korrekt" für eine Antwort, die wörtlich im Handbuch stand. Folge: 1 von 5 Paaren
   behalten. Jetzt `judge_grounded()` mit Quelle im Prompt → 12 Paare. Test:
   `test_document_judge_sees_the_source`.
2. **Judge war zu lasch.** Nach dem Quelltext-Fix vergab er 5/5 für eine reine Denk-Ramme ohne Antwort.
   Prompt geschärft („bewerte nur die ANTWORT; nicht direkt antwortende Antworten höchstens 2") →
   Basis fiel auf 2/1/2. Das ist Kalibrierung, nicht Kosmetik — und der Grund, warum
   `docs/QUALITY.md` sie verlangt.
3. **Urteil mit Prosa danach war unparsebar.** `qwen2.5` liefert ` ```json {"score": …} ``` ` plus
   Fließtext; `_parse_judgement` nutzte `json.loads` auf dem Ganzen. Jetzt derselbe balancierte
   Objekt-Parser wie in `evaluate` (Test `test_judge_tolerates_prose_after_the_json`).

Zusätzlich: `--chunk-size` fehlte in der CLI (nur intern vorhanden) — ergänzt.

## 28. Grenze

Der Judge ist auch nach der Schärfung ein Modell, keine Wahrheit: bei 3 Fragen trennt er 5 von 7
Punkten, das ist eine Tendenz, kein Beweis. Für Entscheidungen bleibt die menschliche Stichprobe
nötig (`docs/QUALITY.md` §4).

## 29. Revision 10 — Rechtssprach-Korpus aus der Bundes-API (eigenständig, ohne Modell/GPU)

- **Spec-Freigabe:** nicht eingeholt (autonomer Lauf). Die Spec steht als `SPEC.md` §12; geprüft
  wurde gegen sie, nicht gegen eine vorab bestätigte Fassung.
- **Quellzustand des finalen Runs:** `ff06b0a` (Code + Datensatz); dieser Report-Commit folgt darauf.
- **Umgebungsänderungen:** keine neuen Abhängigkeiten. `tools/legal_dataset.py` nutzt nur die
  Standardbibliothek; `.gitignore` ignoriert jetzt `.cache/` (Antwort-Cache).

### 29.1 Abnahmekriterien → Test

| Kriterium | Test | Status |
|---|---|---|
| XML: `num`/`heading` als Label, Text ohne Label, Fußnoten/Marker raus | `test_legislation_articles_extract_num_heading_and_text` | grün |
| Entscheidungen: Feldreihenfolge, leere Felder übersprungen | `test_decision_sections_keep_order_and_skip_empty_fields` | grün |
| Chunks ≤ `size`, kein Inhaltsverlust (Property) | `test_chunks_respect_size_and_lose_no_content` (hypothesis) | grün |
| Absatz-Packing und lange Wörter | `test_paragraph_packing_respects_size`, `test_chunks_split_long_unpunctuated_text` | grün |
| 429 ⇒ `Retry-After`, 5xx/Netz ⇒ Backoff, 4xx ohne Retry | `test_api_retries_on_429_…`, `test_api_gives_up_after_retryable_errors`, `test_api_does_not_retry_404`, `test_api_retries_connection_errors` | grün |
| Cache: zweiter Aufruf ohne Netz; `--no-cache` schreibt nichts | `test_api_reads_second_time_from_cache`, `test_no_cache_means_no_cache_files` | grün |
| `/v1/...`-Pfade werden nicht doppelt präfigiert | `test_api_resolves_v1_paths_without_doubling_the_prefix` | grün |
| Paging über `view.next` | `test_collection_pages_and_unwraps_items` | grün |
| Dedup normalisiert; Split deterministisch; Manifest-Hashes stimmen | `test_build_is_deterministic_and_deduplicates`, `test_build_writes_completion_rows_split_and_manifest` | grün |
| Ausgabe ist `tuner`-kompatibles `completion` | `test_output_is_tuner_compatible_completion` (`detect_format` + `validate`, 0 Issues) | grün |
| Kein `tuner`/`torch`/`transformers`-Import im Werkzeug | `test_tool_does_not_import_tuner_torch_or_transformers` (Subprozess) | grün |
| Fehlerpfade zählen statt abbrechen | `test_builder_counts_fetch_and_no_text_drops`, `…bad_xml_and_missing_encoding` | grün |

### 29.2 Gauntlet-Layer (finaler Run, `ff06b0a`)

| Layer | Kommando | Ergebnis |
|---|---|---|
| Lint | `uv run ruff check tools tests` | 0 Findings |
| Format | `uv run ruff format --check tools/legal_dataset.py tests/test_legal_dataset_tool.py` | sauber |
| Typen | `uv run mypy tools/legal_dataset.py` | `Success: no issues found` |
| Volle Suite | `uv run pytest -q` | **171 Tests, Exit 0**, 30 davon für das Werkzeug |
| Coverage (Werkzeug, branch) | `uv run coverage run --branch --source=tools -m pytest tests/test_legal_dataset_tool.py && uv run coverage report` | **96 %** (346 Statements, 5 verfehlt; Rest sind seltene Fehlerzweige) |
| Mutation (Werkzeug) | `uv run python tools/mutate_legal.py` | **5/5 getötet** (Fußnote, Chunk-Limit, Dedup, Split, Manifest-Hash) |
| Mutation (tuner, unverändert) | `make gauntlet` | **12/12 getötet** |
| Supply chain | `make gauntlet` → `pip-audit` | keine bekannten Schwachstellen (nur `tuner` selbst ist nicht auf PyPI) |
| Secrets | `make gauntlet` → `tools/secrets.py` | 161 Dateien, keine Funde |

### 29.3 Echter Lauf gegen die API (kein Fixture)

```
uv run python tools/legal_dataset.py --out data/legal --decisions 40 --legislation 8
```

| Kennzahl | Wert |
|---|---|
| Dokumente | 48 (40 Entscheidungen, 8 Gesetze) |
| Zeilen | 1079 (964 Rechtsprechung, 115 Legislation) |
| Split | 918 train / 161 eval |
| Verworfen | 17 Duplikate, 10 zu kurze Fragmente |
| Chunk-Länge | p50 1104, p95 1196, max 1200 Zeichen |
| Validierung | `tuner validate --data data/legal/train.jsonl --fmt completion --eval data/legal/eval.jsonl` → `blocked: false`, 0 Errors, 0 Warnings, 0 Duplikate, 0 Leakage |
| Corpus-SHA-256 | `4d1a6a73a1ccc464d2df0ad7d5598b6219920a42419d65be394d0f15078aae5c` |
| Reproduzierbarkeit | zweiter Lauf aus dem Cache auf `/tmp`: identische `corpus.jsonl`/`eval.jsonl`-Hashes (Zeitstempel steht nur im Manifest) |
| Modell/GPU | keine: reine stdlib-Extraktion, Laufzeit 7 s, 0 VRAM |

Aufrufe, Optionen, Ausgabeformat und HTTP-Verhalten sind vollständig in `tools/README.md`
dokumentiert (fünf konkrete API-Aufrufe inkl. Query-Parameter und Fallback-Pfad).

### 29.4 Bekannte Grenzen

- **Lizenz ungeklärt:** Die Testphase-API hat noch keine Nutzungsbedingungen (erwartet 2028). Das
  Manifest sagt das; der Datensatz ist kein Lizenzversprechen.
- **Nur aktuelle Gesetzesfassungen:** Die Testphase liefert keine historischen Versionen (angekündigt
  für 2028). Der Korpus ist damit zeitpunktabhängig; der Cache friert den abgerufenen Stand ein.
- **Struktureller Korpus, keine Aufgaben:** Es sind Text-/Zitatpaare, keine Q&A- oder
  Klassifikationsaufgaben. Genau deshalb ist das Werkzeug modellunabhängig — Aufgaben wären eine
  andere Spec.
- **Dedup ist exakt (normalisiert), nicht semantisch:** Wiederholte Formulierungen in verschiedenen
  Entscheidungen bleiben erhalten; Near-Dup-Filter bräuchte einen Schwellenwert und wäre eine
  Bewertungsentscheidung.
- **Eval-Split ist hash-, nicht themenstratifiziert:** Rechtsgebiete können zwischen train/eval
  ungleich verteilt sein; für ein reines Sprachkorpus ist das akzeptabel, für Fähigkeitsmessung
  nicht.
- **Personenbezug:** Gerichtsentscheidungen sind öffentlich, enthalten aber Namen/Sachverhalte.
  Vor Veröffentlichung eines trainierten Modells ist eine Prüfung nötig.

---

# Nachtrag (Rev. 11) — Rechtssprach-Korpus auf Granite 3.1 MoE 1B

**Quellzustand:** `c36542d` · **173 Tests**, Coverage **72 %**, **12/12 Mutanten**, `make gauntlet` Exit 0.

## 29. Datensatz (Werkzeug des Nutzers, unverändert genutzt)

`tools/legal_dataset.py` gegen die Bundes-Testphase-API, Cache warm:

```
40 Entscheidungen + 8 Gesetze → 1.079 Zeilen (918 train / 161 eval)
verworfen: duplicate 17, too_short 10
Format: prompt/completion (Fortsetzungstext, kein Chat)
```

## 30. Neue Messung: Holdout-Loss statt Textvergleich

Für Stil-/Sprachkorpora ist exact match sinnlos. Neu in `tuner.evaluate.holdout_loss` (und
`tuner eval --loss`): maskierte Cross-Entropy auf **ungesehenen** Zeilen, mit Perplexity.
Tests: endlich, deterministisch, leere Antworten werden abgelehnt.

```
Granite 3.1 1B-A400M, seq 512, 80 Eval-Zeilen (31.281 Antwort-Tokens)
base  : loss 2,0970 · ppl 8,14
tuned : loss 1,7522 · ppl 5,77
delta : -0,3448
```
Training: 300 Schritte, 918 Zeilen, Loss 2,23 → 1,49, VRAM-Peak **5,72 GB**, 70 s.

Interpretation: Das Modell sagt ungesehenen juristischen Text um **30 % besser** vorher. Das ist
Sprachstil, nicht Rechtswissen.

## 31. Qualitative Probe — und der Haken

Prompt: `BGH, Urteil vom 2026-12-15 – VIII ZR 152/24\nEntscheidungsgründe\n\n`

- Basis: „1. Die Klägerin hat die Beschwerde der Klägerin gegen die Entscheidung des Amtsgerichts in Hamm…"
- Tuned: „Diese Regelung ist nicht in der Lage, die Einhaltung von den gesetzlichen Anforderungen an das
  Verfahren zu erfüllen. Denn es wird im Wesentlichkeitsfeld des § 37 Absatz 8 Satz 1 Nr. 1 BGB
  (vgl. auch Senatsurteile vom 9. Juni 2° und vom 10…"

Der Ton sitzt („Senatsurteile vom …", „§ … Absatz … BGB"), aber die **Zitate sind erfunden** — genau der
Fehlermodus, den ich vorher angekündigt habe. Ein 1B-Modell lernt die Form der Zitation, nicht ihre
Richtigkeit. Konsequenz für den Einsatz: Zitate nur aus Retrieval, nie aus den Gewichten; im Training
Citation-Tokens maskieren, wenn Rechtsberatung das Ziel wäre.

## 32. Prozessfehler, den ich korrigiert habe

Der erste Vorher/Nachher-Vergleich war **ungültig**: `PeftModel.from_pretrained(base, …)` injiziert die
Adapter in dasselbe Objekt, also generierte auch „base" mit Adapter — beide Ausgaben waren identisch.
Erst mit zwei getrennten Modellinstanzen (Basismodell generieren, freigeben, dann Adapter laden) zeigt
sich der Unterschied. Lehre: Vorher/Nachher braucht zwei unabhängig geladene Modelle.

---

# Nachtrag (Rev. 12) — Export-Kontrolle: wird vor und nach dem GGUF-Export dasselbe gemessen?

**Quellzustand:** `dcd3156` · **188 Tests**, Coverage **70 %**, **12/12 Mutanten**, `make gauntlet` Exit 0.

## 33. Antwort: vorher nein, jetzt ja

Bisher gab es **keine** Bewertung nach dem Export — nur eine Strukturprüfung des GGUF und eine
einzelne qualitative Antwort. Neu: `tuner eval --gguf` vergleicht drei Pfade auf **demselben** Satz
mit **einem** gerenderten Prompt-String und identischem Greedy-Decoding:

```
Basis (Transformers) → Adapter (Transformers+PEFT) → GGUF (llama.cpp /completion, temp=0)
```
Kennzahlen: exact match, Feld-Genauigkeit, gepaarter Bootstrap (GGUF↔Adapter, Adapter↔Basis).
Toleranz (`--tolerance`, Default 0,02) wird **berichtet, nie durchgesetzt** (so vom Nutzer gewählt).

## 34. Messung (Qwen3-0.6B, SMS-Extraktion, 12 Beispiele, keys betrag/kategorie/haendler)

| Pfad | Datei | Exact record | parsed |
|---|---|---|---|
| Basis | – | 0/12 | 12/12 |
| Adapter | PEFT | **12/12** | 12/12 |
| GGUF f16 | 1,2 GB | **12/12** | 12/12 |
| GGUF Q4_K_M | 379 MB (5,24 BPW) | **12/12** | 12/12 |

GGUF vs. Adapter: **+0,000 [+0,000, +0,000]** · Adapter vs. Basis: +1,000 [+1,000, +1,000] ·
Gate: innerhalb der Toleranz. Q4 wurde mit einem eigens gebauten `llama-quantize` erzeugt
(`cmake --build build-quant --target llama-quantize`), weil das llama-swap-Image das Binary nicht enthält.

## 35. Grenze dieser Messung (wichtig)

Bei 12 Beispielen ist das Konfidenzintervall **nullbreit**, wenn alle Beispiele gleich abschneiden.
Die Aussage lautet daher: „kein messbarer Rückgang auf diesem Set", **nicht** „Q4 ist verlustfrei".
Für ein echtes Export-Gate braucht es 100+ Beispiele und eine Aufgabe, bei der Fehler vorkommen —
die SMS-Extraktion ist nach 80 Schritten zu leicht, um Quantisierung zu stressen.

## 36. Bug, den der echte Server aufgedeckt hat

`/v1/completion` gibt bei llama-swap **404**; gültig sind `/completion` (nativ) und
`/v1/completions` (OpenAI-Format). Zusätzlich routet llama-swap nur mit gesetztem `model`-Feld.
Der Client leitet die URL jetzt korrekt ab, liest beide Antwortformate (`content` und
`choices[0].text`) und meldet Transportfehler mit URL. Tests: 4 URL-Formen, OpenAI-Payload,
Transportfehler.
