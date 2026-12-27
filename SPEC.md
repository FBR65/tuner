# SPEC — „tuner": lokales Auto-Finetuning beliebiger Decoder-LLMs

Status: **freigegeben (Rev. 12)** · umgesetzt, siehe EVIDENCE.md · Tier 2 (normale Features, aber teure Fehlkonfiguration → Failure-Model unten)
Vorbild-UI: https://pro.byhand.ai/workflow/fine-tune-santa · Fachliche Basis: PDFs Teil 1–3 (LoRA/QLoRA, Chat-Template- und Padding-Fallen, GGUF-Export)

## 1. Ziel

Ein Kommando/Web-UI, das für ein **beliebiges HF-Decoder-Modell** selbst herausfindet, *wie* es zu tunen ist
(Chat-Template, LoRA-Zielmodule, Quantisierung, Batchgröße), trainiert, den Fortschritt live zeigt und
den Adapter als GGUF exportiert. Daten verlassen den Rechner nicht.

Nicht-Ziel (v1): Cloud-Pflicht (läuft komplett lokal, Cloud nur als Ziel-Hardware-Profil).
Verteiltes Training ist **im Scope** (3.0): DDP ab 2 GPUs, FSDP für Modelle, die pro Gerät nicht passen,
**Multi-Node** inklusive (torchrun/c10d, statisch und elastisch, Slurm-Start).
Tensor-/Pipeline-Parallelismus bleibt v1 draußen — der Planer lehnt ihn mit Begründung ab, statt es zu versuchen.
MoE: wird **erkannt und ehrlich behandelt** (siehe 3.1 Regel 5), nicht optimiert.
Multimodal: v1 nur als Erweiterungspunkt im Profil (`modality`, Prozessor-Hook), kein Abnahmekriterium —
eigener Spec-Zweig, falls benötigt (andere Pipeline: Bild-Kollation, Vision-Tower-Targeting).

## 2. Setup-Plan (durch Freigabe autorisiert)

- `git init` im Projektordner, Checkpoint-Commits an SPEC / RED / GREEN / REFACTOR.
- `uv`-Projekt (`pyproject.toml`, `.python-version`), Python 3.12.
- Neue Abhängigkeiten, je mit Begründung:
  - `torch` (cu12x) — Training.
  - `transformers`, `peft`, `bitsandbytes`, `datasets`, `accelerate` — QLoRA-Standardstack (bitsandbytes: NF4-4-bit, sonst kein QLoRA auf 8 GB).
  - `fastapi`, `uvicorn` — Web-UI + SSE-Lossstream.
  - `pytest`, `pytest-cov`, `ruff`, `mypy` — Gauntlet.
  - `hypothesis` — Property-Tests für Dataset-Validierung/Collate.
  - Kein `trl`/`unsloth` in v1: eigener Loop (wie Teil 3), weil wir Loss-Events und VRAM-Guard selbst brauchen.
- Modelle werden erst im Smoke-Test geladen (~3 GB Disk): `Qwen/Qwen3-0.6B` (Apache).
- Gated Modelle (Llama, Gemma) sind **nicht** automatisch ladbar → Erkennung wird gegen gespeicherte
  `config.json`/`tokenizer_config.json`-Fixtures getestet, kein Download nötig.

## 3. Verträge

### 3.0 Hardware-Abstraktion & Parallel-Planer `tuner.hardware`
Das System darf **keine** Annahme über die konkrete GPU enthalten. Alles Hardware-Wissen kommt aus einer
Inventur und geht durch einen Planer:

1. **Inventur** `inventory() -> Hardware`: pro Gerät `name, total_vram, free_vram, compute_capability,
   bf16_support, interconnect (nvlink|pcie), backend (cuda|rocm|mps|cpu)`, plus `world_size`, `host_ram`,
   `disk_free`. Quellen: `torch.cuda`, `nvidia-smi`/`rocm-smi` als Fallback, `psutil`-frei über `/proc`.
2. **Override** `--hardware hardware.yaml` bzw. `--gpus 0,1`: Planung für eine **andere** Maschine (z. B.
   4×A100-Node), ohne sie zu besitzen. Der Planer ist damit unabhängig von der laufenden Hardware testbar.
3. **Planer** `plan(model_profile, hardware, objective) -> Plan` wählt aus:
   - `single`: 1 Gerät, Modell passt.
   - `ddp`: Modell passt pro Gerät (Adapter repliziert, `torchrun --nproc_per_node=N`). Standard bei LoRA,
     weil die trainierbaren Parameter klein sind — nahezu lineare Skalierung.
   - `ddp_qlora`: Modell passt nur in 4-bit pro Gerät; jede Rank lädt ihre eigene 4-bit-Kopie
     (bewusster Kompromiss: QLoRA + FSDP ist mit bitsandbytes nicht belastbar, siehe Failure-Model).
   - `fsdp`: Modell passt **auch in 4-bit nicht** pro Gerät, oder Full-Finetuning gewünscht →
     `FULL_SHARD`/`SHARD_GRAD_OP`, bf16, ohne bitsandbytes.
   - `teacher_sharded`: Teacher nur zur Inferenz über `device_map` verteilt (Destillation `response`).
4. **Harte Regel:** „passt" wird **pro Rank** geprüft (kleinste GPU), nie über die Summe. Aggregate-VRAM-
   Rechnung ist genau der Fehler, der auf 2×8 GB ein 10B-Modell „passend" macht, das dann OOM geht.
5. **Heterogene GPUs** (z. B. 8 GB + 24 GB): DDP/FSDP nur bei homogener Klasse erlaubt; sonst Verweigerung
   mit Vorschlag (`--gpus` auf die homogene Teilmenge begrenzen).
6. **Effektive Batchgröße ist invariant** gegenüber `world_size`: `batch = f(plan)`, `grad_accum` wird
   gegenläufig angepasst, `lr` folgt einer dokumentierten Regel (Default: linear mit effektiver Batch,
   abschaltbar). Damit sind Läufe auf 1 vs. 8 GPUs vergleichbar.
7. **Precision pro Gerät**: bf16 nur bei `compute_capability >= 8.0`, sonst fp16 + GradScaler, sonst fp32;
   die Wahl steht im Run-Protokoll. Bei Multi-Node gilt die **schwächste** beteiligte GPU für die
   Precision-Entscheidung, damit alle Ranks identische Dtypes verwenden.
8. **Multi-Node** (`cluster.toml`, kein YAML-Paket — `tomllib` aus der stdlib):
   - Topologie: `nodes[]` mit `host`, `gpus`, `role`; `world_size = Σ gpus`. Globaler Rank = `node_rank ×
     gpus_per_node + local_rank` — diese Abbildung ist eine reine Funktion und wird getestet.
   - **Rendezvous**: Default `torchrun --nnodes=N --rdzv-backend=c10d --rdzv-endpoint=<master>:<port>` mit
     `--max-restarts`; statischer Modus (`--node-rank`, `--master-addr`) als Option für feste Cluster.
     Unter Slurm wird **nicht** torchrun gestartet, sondern `SLURM_NNODES/NODEID/PROCID` gelesen;
     `--plan slurm` gibt ein `srun`/`sbatch`-Kommando aus, das dasselbe `tuner.train` startet.
   - **Shared-State-Pflicht**: Checkpoints/Adapter müssen für alle Nodes sichtbar sein. Vor dem Start
     schreibt Rank 0 eine Run-Token-Datei, jeder Node muss sie lesen **und** eine eigene Node-Marke
     zurückschreiben; scheitert das, wird mit klarer Meldung verweigert (kein „läuft, aber Ranks sehen
     verschiedene Verzeichnisse").
   - **Rendezvous-Sicherheit**: Endpoint bindet standardmäßig auf die private/localhost-Adresse; öffentliche
     Bindung nur mit explizitem `--allow-public-rdzv`.
   - **Effektive Batch bleibt global invariant** (`world_size = nodes × gpus`). Ändert ein Elastic-Restart
     die Node-Zahl, wird `grad_accum` neu berechnet, damit `batch_eff` konstant bleibt; ohne
     `--allow-rescale` bricht der Lauf stattdessen ab.
   - **Schnelles Scheitern statt Hänger**: Startup-Barrier mit Timeout, `TORCH_NCCL_HEARTBEAT_TIMEOUT`,
     `NCCL_ASYNC_ERROR_HANDLING=1`, und Log-Zeile pro Node (Hostname, Rank, GPU-Name, bf16-Fähigkeit)
     **vor** dem ersten Trainingsschritt.
   - **Topologie-Warnung**: FSDP über Node-Grenzen ist bandbreitenlimitiert. Der Planer warnt, wenn
     Inter-Node-Bandbreite unbekannt oder < konfigurierter Schwelle ist, und nennt die erwartete Größenordnung.
     Cross-Node-All-Reduce wird nicht als „kostenlos" dargestellt.

### 3.1 Modell-Erkennung `tuner.profile.detect(model_dir) -> ModelProfile`
Felder: `arch`, `n_params`, `tied_embeddings`, `chat_template` (+ Marker-Check `{%`), `lora_targets`,
`attention` (`mha|gqa`, `n_kv_heads`), `hidden_size`, `max_ctx`, `bnb_ok`, `vram_estimate(seq_len, batch)`.

Regeln (jede Regel = ein Test):
1. Zielmodule werden aus den **echten Modulnamen** abgeleitet (`q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`
   bzw. `c_attn/c_proj` bei GPT-2-Stil, `Wqkv` bei Falcon), nicht aus einer Modell-Whitelist. Fallback: alle `nn.Linear` außer `lm_head`.
2. GQA: bei `n_kv_heads < n_heads` werden `k_proj/v_proj` kleiner dimensioniert; die Param-Formel `r*(d+k)` nutzt die echten Shapes.
3. Fehlendes Chat-Template ⇒ Profil `chat_template=None` und Dataset-Format `completion` wird erzwungen (kein stiller Fallback auf ein fremdes Template).
4. VRAM-Schätzung nach Teil 1/2: Basisgewichte `params*bits/8`, LoRA-Gradient+Adam `trainable*(2+4+8)`, Aktivierungen ~`batch*seq*hidden*layers*2*1.5`. Die Formel ist **pro Rank** und wird gegen `Hardware` (3.0) gerechnet, nicht gegen eine feste Zahl. Liegt die Schätzung > 90 % des kleinsten Geräts ⇒ Vorschlag `batch=1` + `grad_accum` hoch bzw. Wechsel des Plans, nicht Ablehnung.
5. MoE (`num_experts`/`router` in der Config): Profil setzt `is_moe=True`, `moe_experts`, `moe_active_params`.
   Standardstrategie `shared_attention` (LoRA nur auf Attention + Shared-FFN, Router bleibt unangetastet).
   Strategien `router` und `all_experts` sind wählbar, aber nur mit expliziter Warnung (Routing-Kollaps bzw.
   Parameter-Explosion: `r × Experten × Matrizen`). Passt der Modell-Rohumfang nicht ins VRAM (z. B.
   Qwen1.5-MoE 14B gesamt auf 8 GB), wird **vor** dem Download verweigert, mit Zahl und Alternative.
6. Multimodal: Profil füllt `modality` (`text|image-text|audio`) und `processor_available`. Bei `!= text`
   verweigert v1 den Trainingsstart mit Verweis auf den Erweiterungspunkt — kein halbfertiger Bildpfad.

### 3.2 Datensatz `tuner.data`
Formate: `chat` (`{"messages":[{role,content}...]}`), `qa` (`{"question","answer"}`), `completion` (`{"prompt","completion"}`).
Validator liefert strukturierten Report und **blockiert** Training bei:
- Template-Inkonsistenz: derselbe Datensatz, zwei verschiedene Renderings für semantisch gleiche Rolle/Reihenfolge.
- Antwort ohne Loss: nach Maskierung bleiben 0 Antwort-Token übrig (verhindert den stillen Leer-Train-Fall).
- Tokendifferenz-Check wie Teil 3: Warnt, wenn Antwort-Tokens durch Whitespace-Varianten kollabieren (`"Rs.1 debited"` vs `"Rs.1debited"`).
- Duplikate (normalisiert) und Leakage zwischen train/eval (exakter + normalisierter Vergleich).
- Längenstatistik (p50/p95/max) mit Empfehlung für `max_seq_len`.

### 3.3 Training `tuner.train`
- Basis in 4-bit NF4 (compute `bf16`), LoRA in bf16; `r/alpha` aus Profil-Default (`r=16`, `alpha=32`, `dropout=0`) überschreibbar.
- **Label-Masking**: Prompt-Tokens `-100`, nur Antwort trägt Loss (Teil 3).
- **Dynamisches Padding pro Batch** auf das längste Sample des Batches, nicht auf `max_seq_len` (Teil 3: −53 % Positionen).
- `lr=1e-4`, `weight_decay=0.01`, AdamW, Cosine, Seed fix, `grad_accum` aus Profil.
- Events: `step`, `loss`, `lr`, `tokens/s`, `vram_peak` als SSE-Stream; Checkpoint + Resume.
- Preflight: schätzt VRAM **pro Rank**, prüft Dataset, wählt Plan aus 3.0; sonst Start verweigern statt OOM mitten im Lauf.
- **Launcher-agnostisch**: Trainingscode liest `LOCAL_RANK/RANK/WORLD_SIZE`; Start über `torchrun` bei
  `world_size > 1`, sonst direkter Prozess. DDP: Gradienten werden über `no_sync` je `grad_accum`-Block
  gesammelt, Adapter bleibt repliziert, Checkpoints werden nur auf Rank 0 geschrieben.
- Determinismus: Seed pro Rank gesetzt; Datenverteilung über `DistributedSampler`, damit jedes Beispiel pro
  Epoche genau einmal gesehen wird (Test: Union der Ranks = Datensatz, Schnittmenge = leer).
- Logging: Loss/VRAM werden je Rank erfasst und auf Rank 0 gemittelt gestreamt (`vram_peak_max`, nicht Summe);
  im Multi-Node-Betrieb wird pro Node eine Log-Datei geschrieben, damit ein hängender Node identifizierbar ist.
- **Globaler Rank statt lokaler**: `rank = node_rank × gpus_per_node + local_rank`; der `DistributedSampler`
  bekommt `rank/num_replicas` global, und der Epochen-Seed stammt aus der Run-Config (nicht aus der Uhr),
  sonst sieht jeder Node bei gleichem Seed andere Shards.
- **Resume nach Node-Ausfall**: `torchrun --max-restarts` plus Checkpoint-Autoload; nach dem Neustart wird
  `world_size` erneut geprüft und `grad_accum` angepasst (3.0 Punkt 8), Batchgröße bleibt konstant.
- Kein Netzwerkzugriff während des Trainings (Modell lokal gecacht).

### 3.4 UI (`tuner.web`)
Wizard wie byhand: Datei → Validierungsreport → Modell (nur Profile, die ins VRAM passen) → Precision →
Training (Steps-Slider, LR, Live-Loss-Chart) → Chat mit Adapter (Before/After-Umschalter) → Export.
Abbruch/„Start over" muss jederzeit möglich sein, ohne verwaiste GPU-Prozesse.

### 3.5 Teacher-Modell / Destillation `tuner.distill`
Ziel: kleines Student-Modell lernt von einem stärkeren Teacher — entweder als Datengenerator oder als
zweite Loss-Quelle. Begriffe: klassisches Transfer Learning ist bereits 3.3 (Pretrain→Finetune);
hier ist es **Destillation**.

Modi (`--teacher <openai://base_url/model>` oder lokale HF-ID):
1. **`response`** (Default, **einziger Modus für API-Teacher**): Teacher generiert Antworten auf die Prompts
   des Datensatzes; Ergebnis ist ein neuer `chat`-Datensatz, der durch den normalen Validator aus 3.2 muss.
   Regeln:
   - Konfiguration: `base_url`, `model`, Key **nur** aus Env (`TUNER_TEACHER_API_KEY`), wird nie geloggt
     oder in Run-Dateien geschrieben; fehlt der Key, bricht der Lauf vor dem ersten Request ab.
   - **Response-Cache** (`runs/<id>/teacher_cache.jsonl`, Schlüssel = Hash aus Prompt + Modell + Temperatur +
     `max_tokens`): ein Wiederholungslauf kostet nichts und erzeugt bitgleiche Daten. Cache ist die Grundlage
     für Reproduzierbarkeit mit einem nichtdeterministischen Teacher.
   - Kostenkontrolle: Preflight schätzt Tokens × Beispielzahl und verlangt `--max-cost`-Bestätigung, bevor
     Geld ausgegeben wird; laufende Kosten werden im Report ausgewiesen.
   - Robustheit: Retry mit exponentiellem Backoff, Rate-Limit-Drosselung, Timeout; endgültig fehlgeschlagene
     Beispiele werden gezählt und **nicht** leer aufgefüllt. Antworten tragen `teacher`-Metadaten (Modell,
     Zeitstempel), Prompts ohne Antwort bleiben als Lücke sichtbar.
2. **`logit`** (nur **lokaler** Teacher, API ausgeschlossen): `L = α·CE + (1−α)·T²·KL(...)`, Teacher eingefroren
   in 4-bit. Harte Voraussetzung: identischer Tokenizer (Hash über `tokenizer.json`/`vocab.json`+`merges`);
   Mismatch ⇒ Modus verweigert, `response` vorgeschlagen. Teacher und Student müssen gemeinsam ins VRAM
   passen (Guard nach 3.1 Regel 4, inkl. Teacher). `T` und `α` sind Pflicht im Run-Protokoll.
   Multi-Node: Teacher darf über `device_map` über Nodes verteilt werden (3.0 `teacher_sharded`).
3. **`judge`** (kein Training, API-tauglich): Teacher bewertet Holdout-Antworten von Basis und Student
   (0–5, Begründung) per festem JSON-Schema; unparsebare Antworten ⇒ Lauf gilt als fehlgeschlagen
   (kein stilles 0). Damit ist „hat das Finetuning geholfen?" messbar, nicht nur der Loss.

Kein neues Paket für die API: `urllib.request` (stdlib) reicht für OpenAI-kompatible `/v1/chat/completions`.

### 3.6 Export `tuner.export`
- Adapter separat speichern (immer).
- `merge` → fp16/bf16 Vollmodell.
- GGUF: Konvertierung über `llama.cpp` (Pfad konfigurierbar); fehlt es, klare Meldung + Skip-Grund, kein Fake-Erfolg.

## 4. Abnahmekriterien

- A1 `detect()` liefert für 4 Fixtures (Qwen3-0.6B, SmolLM2-360M, TinyLlama-1.1B, Gemma-3-270m) korrekte
  Zielmodule/Attention-Art, ohne Gewichte zu laden; 4. Fixture mit kaputtem Template ⇒ `chat_template=None`.
- A2 Validator: 6 Fehlerklassen aus 3.2 mit je einem Test, jede Meldung nennt Zeile + Beispieldatensatz.
- A3 Maskierung: Test beweist, dass Loss ausschließlich auf Antwort-Tokens berechnet wird (Prompt-Gradienten exakt 0).
- A4 Collate: Batch mit Längen `[7, 128]` wird auf 128 gepaddet, nicht auf `max_seq_len` (Property-Test).
- A5 Smoke: `Qwen3-0.6B`, 60 Steps, Beispieldaten → Loss fällt monoton im Trend, Adapter speicherbar, Chat antwortet im Zielformat.
- A6 Preflight verweigert ein 3B-Modell bei `seq=4096,batch=8` auf 8 GB mit konkreter Empfehlung **und** bietet
  den Plan an, der stattdessen passt (Batch/Accum oder `fsdp`), statt nur abzulehnen.
- A6b Planer-Unit-Tests gegen synthetische Hardware (kein GPU nötig): 1×8 GB → `single`/`ddp_qlora`;
  2×8 GB + 3B-Modell bei seq 4096 → `ddp_qlora`, nicht „passt wegen 16 GB Summe"; 4×80 GB + 70B →
  `ddp_qlora` (QLoRA-DDP, Standardroute) und `fsdp` **nur** wenn 4-bit ausgeschlossen wird; 8 GB + 24 GB
  heterogen → Verweigerung mit Teilmenge-Vorschlag; `--hardware 4xA100.yaml` plant für fremde Maschine.

  *Korrektur Rev. 5 (beim ersten Testlauf aufgefallen):* die ursprüngliche Fassung verlangte FSDP bei
  70B/4×80 GB. Das war falsch begründet — bei LoRA ist 4-bit-DDP speichereffizienter als bf16-FSDP, und
  FSDP für LoRA ist nur sinnvoll, wo 4-bit nicht erlaubt ist oder Full-FT läuft. Test und Spec wurden
  entsprechend korrigiert, nicht der Code an den Test angepasst.
- A6c Effektive Batch-Invarianz: Für `world_size ∈ {1,2,4,8}` ist `batch_global × grad_accum × world_size`
  identisch; Property-Test über zufällige Hardware-Configs, inkl. `lr`-Regel.
- A6d Multi-Rank-Smoke ohne GPU: 2 Prozesse, `torch.distributed` gloo, Tiny-Modell (Zufallsgewichte), 10 Steps
  über den echten Launcher — beweist, dass DDP-Pfad, Sampler-Verteilung und Rank-0-Checkpoint funktionieren.
- A6e `DistributedSampler`-Abdeckung: Union der Ranks == Datensatz, Schnittmenge leer (Test mit 2 Rängen).
- A6f FSDP+bitsandbytes wird nicht stillschweigend kombiniert: Plan mit `fsdp` und `precision=int4` ⇒ Fehler
  mit Verweis auf `ddp_qlora`/`fsdp`-bf16.
- A6g Rank-Abbildung: `rank_of(node_rank, local_rank, gpus_per_node)` == erwartete globale Nummer für
  2×8, 4×8 und 3×4 Knoten; Property-Test, dass die Abbildung bijektiv über `world_size` ist.
- A6h Cluster-Validierung: `cluster.toml` mit unbekanntem Host, doppeltem `node_rank`, `gpus=0`,
  gemischten Precision-Fähigkeiten (eine Node ohne bf16) ⇒ je ein Fehler; Präzision wird global auf die
  schwächste Node gesenkt, nicht pro Node gemischt.
- A6i Shared-FS-Probe: temporäres Verzeichnis als „geteilt", zweiter Prozess mit simulierter Node-Rolle
  schreibt/liest die Marke ⇒ Probe besteht; nicht geteiltes Verzeichnis ⇒ Start verweigert mit
  Meldung, die das Verzeichnis nennt.
- A6j Multi-Node-Simulation ohne zweiten Host: 2 Prozesse, je „eine Node mit 1 GPU", `gloo`, Epochen-Seed
  aus Config ⇒ Datensatz-Abdeckung korrekt (Union = Datensatz), Start-Barrier-Timeout greift, wenn ein
  Prozess nie joined.
- A6k Launcher-Erzeugung: `--plan slurm` erzeugt genau ein `srun`-Kommando mit korrektem
  `world_size`/`node_rank`-Mapping; `--plan torchrun` erzeugt das `--nnodes/--rdzv-endpoint`-Äquivalent;
  Snapshots der erzeugten Kommandos sind getestet, damit ein Refactor die Startzeile nicht still verändert.
- A6l Elastic-Rescale: Wechsel `world_size 4 → 3` bei `--allow-rescale` hält `batch_eff` konstant
  (Zahlentest); ohne Flag ⇒ Abbruch mit Meldung statt stillem Batch-Drift.
- A7 SSE-Stream liefert ≥ 60 Loss-Events in korrekter Reihenfolge; UI zeigt sie ohne Reload.
- A8 Export: merged Modell lädt und produziert für identischen Prompt (nahezu) gleiche Logits wie Adapter-Pfad (Toleranz 1e-2).
- A9 Kein GPU-Leak: nach Abbruch ist `nvidia-smi`-Speicher wieder frei.
- A10 MoE-Erkennung: Fixture mit `num_experts>1` ⇒ `is_moe=True` und Strategie `shared_attention` als Default;
  Strategie `router` erzeugt Warnung im Profil; ein 14B-MoE wird vor Download mit VRAM-Zahl verweigert.
- A11 Multimodal-Guard: `modality != text` ⇒ Trainingsstart verweigert, Meldung nennt Erweiterungspunkt.
- A12 Response-Destillation (API, Fake-Endpoint): entsteht ein Datensatz, der den Validator besteht; fehlgeschlagene
  Teacher-Antworten werden gezählt und **nicht** leer aufgefüllt; zweiter Lauf trifft den Cache (0 zusätzliche
  HTTP-Requests, bitgleiche Daten); API-Key erscheint in keinem Log, Report oder Run-File.
- A12b Preflight-Kostencheck: ohne `--max-cost` startet kein API-Lauf; Kostenschätzung > Limit ⇒ Verweigerung.
- A13 Logit-Destillation (nur lokaler Teacher): Tokenizer-Mismatch ⇒ Verweigerung + Fallback `response`;
  API-Teacher mit `--mode logit` ⇒ klarer Fehler statt leerem Verhalten; bei Match sinkt der KL-Term über
  30 Schritte, `L = α·CE + (1−α)·T²·KL` wird gegen Handrechnung geprüft (1e-5).
- A14 Teacher-Judge: Report enthält pro Holdout-Beispiel Basis- und Student-Score; bei konstanten Bewertungen
  (Teacher antwortet unparsebar) schlägt der Lauf fehl, statt eine 0 einzutragen.

Invarianten: globale Python-Umgebung bleibt unangetastet (alles in `.venv`); keine Schreibzugriffe außerhalb
`runs/`, `.venv`, `~/.cache/huggingface`; Trainingsdaten werden nie hochgeladen.

## 5. Failure-Model (was hier schiefgehen kann)

| Modus | Gegenmittel |
|---|---|
| OOM mitten im Lauf nach 40 min | Preflight-Schätzung + Guard vor Start (A6) |
| Loss sinkt, Modell lernt nichts (falsches Masking) | Label-Check + Test A3 |
| Falsches Chat-Template → Qualitätsverlust ohne Fehler | Konsistenz-Validator + harter Fehler |
| Leakage train/eval → Eval lügt | Duplikat-/Leakage-Check |
| Adapter passt nicht zum Basismodell (anderer Stand) | Base-Hash im Adapter-Ordner, Check beim Laden |
| Export „erfolgreich", aber Modell kaputt | A8 Logit-Vergleich |
| Verwaiste GPU-Prozesse nach UI-Abbruch | A9 |
| MoE-Routing kollabiert, Loss sieht gesund aus | Expert-Load-Balance im Log; Default `shared_attention` (A10) |
| Teacher und Student mit verschiedenem Tokenizer → KL ist Müll | Hash-Prüfung, harter Abbruch (A13) |
| Synthetische Teacher-Daten wiederholen sich / sind falsch | Validator + Provenienz + Judge-Report (A12/A14) |
| Teacher zu groß → OOM beim gemeinsamen Laden | gemeinsamer VRAM-Guard vor Start |
| Aggregat-VRAM-Rechnung lässt 10B auf 2×8 GB „passen" | Prüfung pro Rank, A6b |
| `world_size` ändert die effektive Batchgröße → Läufe unvergleichbar | Invarianz-Test A6c |
| Doppelte/fehlende Beispiele durch falschen Sampler | Abdeckungs-Test A6e |
| NCCL-Hang bei Geräte-Mismatch | Homogenitätsprüfung + Timeout + klare Fehlermeldung |
| QLoRA + FSDP stillschweigend kombiniert → undefiniertes Verhalten | harter Fehler A6f |
| Checkpoint von 8 Rängen überschreibt sich | Schreiben nur auf Rank 0, Test A6d |
| Jeder Node sieht ein anderes Verzeichnis → Ranks laufen auseinander | Shared-FS-Probe vor Start (A6i) |
| Ein Node hängt beim Join, Lauf blockiert 30 min | Startup-Barrier mit Timeout + Fail-Fast-Log (A6j) |
| Elastic-Restart ändert heimlich die Batchgröße | Rescale-Regel + Test A6l |
| Slurm-Startzeile driftet bei Refactor | Snapshot-Test der Launcher-Kommandos (A6k) |
| Rendezvous offen im Netz | Bindung privat, `--allow-public-rdzv` nur explizit |
| Node ohne bf16 mitten in bf16-Lauf | Precision global = schwächste Node (A6h) |

## 6. Gauntlet (nach Freigabe)

pytest (randomisiert) · ruff · mypy · changed-line coverage · 5 manuelle Mutanten (Maskierung, Padding, Zielmodule,
Scaling, Guard) · Property-Tests (Dataset/Collate/Batch-Invarianz) · echter Smoke-Lauf A5 · 2-Rank-gloo-Smoke A6d ·
`pip-audit` · Secret-Scan · EVIDENCE.md mit einem Reproduktions-Kommando (`make gauntlet`), Commit-SHA, allen Zahlen.

**Bekannte Grenze, die im Evidence-Report steht:** Multi-GPU/Multi-Node wird hier über mehrere Prozesse auf
einem Host (gloo) und Planer-/Launcher-Tests gegen synthetische Topologien verifiziert, nicht auf 2+ echten
Hosts mit NCCL. Derselbe `make gauntlet` läuft auf dem echten Cluster unverändert weiter; der Nachweis echter
NCCL-Skalierung, Inter-Node-Bandbreite und Elastic-Restart-Zeiten ist dort zu führen. Das ist bewusst als
offener Punkt dokumentiert statt als „getestet" behauptet.

## 7. Offene Annahme (bitte bestätigen oder korrigieren)

Fixtures für Llama/Gemma werden aus öffentlichen `config.json` gebaut; echte Gewichte dieser Modelle werden
nicht geladen, weil gated. Falls du HF-Zugang hast, sag es — dann kommt Gemma in den echten Smoke-Test.

Teacher: Für A12/A13/A14 werden ein **kleiner lokaler** Teacher (≤0.6B, z. B. Qwen3-0.6B als Fake-Student/Teacher-Paar)
und ein **Fixture-API-Teacher** (lokal gemockter HTTP-Endpoint) genutzt. Ein echter 7B-Teacher als Logit-Teacher
ist auf 8 GB nur mit kurzer Sequenz realistisch — das ist ein dokumentierter Grenzfall, kein Abnahmekriterium.
Für den echten Einsatz: Teacher per `openai://`-Endpoint (dann immer `response`-Modus) oder lokal ≤3B.

## 8. Revision 6 — nachgetragene Verträge (durch den Nutzer beauftragt)

1. **Logit-Destillation ist implementiert** (vorher bewusst gesperrt): nur lokale Teacher,
   Tokenizer-Hash-Gleichheit erzwungen, gemeinsamer VRAM-Guard, `L = α·CE + (1−α)·T²·KL` nur auf
   Antwort-Tokens. API-Teacher bleiben auf `response` beschränkt (keine Logits).
2. **Qualitätsmessung** `tuner eval`: exact match, Feld-Genauigkeit, gepaarter Bootstrap mit 95-%-CI.
   Details und Grenzen in `docs/QUALITY.md`.
3. **GGUF-Export ist kein Skip mehr**: `merge_adapter_to_dir` + llama.cpp-Konvertierung, verifiziert bis
   zur echten Chat-Completion über llama-swap. Neuer Vertrag: `llama_swap_entry()` liefert den
   `models:`-Block für llama-swap.
4. **MoE-Grenze ist jetzt gemessen statt vermutet**: fused Experten (z. B. OLMoE) sind mit
   bitsandbytes nicht 4-bit-quantifizierbar. Der Planer rechnet den quantifizierbaren Anteil
   (`bnb_quantizable`) mit und verweigert, statt in einen OOM zu laufen. `all_experts`/`router` werden
   für solche Checkpoints verweigert; ein Experten-Pattern, das nichts trifft, ist ein harter Fehler.

## 9. Revision 7 — `all_experts` für fused MoE (beauftragt)

- `probe_model()` ermittelt auf dem meta-Device ohne Download: quantifizierbaren Parameteranteil und
  Namen/Shapes fused Experten-Parameter. Keine Architektur-Whitelist.
- `moe_strategy=all_experts` nutzt für fused Experten PEFT `target_parameters` (LoRA blockweise pro
  Experte, `E·r·(d+k)`); für Modul-Experten weiterhin `target_modules`.
- Harte Regeln: Adapter muss nachweislich an mindestens einem Experten hängen, sonst Abbruch;
  `all_experts` + CPU-Offload wird verweigert (Parameter müssen resident sein).
- Speicherwahrheit: fused Experten bleiben bf16 → OLMoE `all_experts` braucht ~14 GB VRAM.
  Der Planer verweigert auf 7,6 GB mit Zahl; kein stiller OOM.

## 10. Revision 8 — MoE-Erkennung generalisiert (Granite 3.1 MoE 1B)

- Fused Experten werden über die **Shape** erkannt (3-D-Parameter ohne „embed"), nicht über den Namen.
  Granite benennt sie im Checkpoint `input_linear`/`output_linear`, die Architektur `experts.gate_up_proj`.
- Parameterzählung: Layer-Anteil × Tiefe **plus** Nicht-Layer-Rest; kein Layer darf doppelt zählen.
- aktive Parameter: Routing-Verhältnis `num_experts_per_tok / experts`, Experten aus `num_experts`
  oder `num_local_experts`, Größe aus `moe_intermediate_size` oder `intermediate_size`.
- Chat-Template-Helfer von transformers (`strftime_now`, `raise_exception`) stehen im Renderer bereit.
- Beleg: `all_experts` auf Granite 3.1 1B-A400M trainiert real auf 8 GB (6,36 GB Peak),
  Adapter enthält 96 Experten-Tensoren. OLMoE bleibt mit 13,8 GB die dokumentierte Hardware-Grenze.

## 11. Revision 9 — Datensatz-Erzeugung (beauftragt)

Bisher erzeugte das System nur Antworten zu gelieferten Prompts. Neu: `tuner dataset` baut Datensätze
aus Rohmaterial, mit Kostenkontrolle, Provenienz und Judge-Filter.

| Generator | Eingabe | Ausgabe | Prüfungen |
|---|---|---|---|
| `from-docs` | PDF/TXT/MD | chat-Paare pro Chunk | Antwort muss im Chunk belegbar sein (Token-Overlap ≥ 0.6), sonst `ungrounded` |
| `from-csv` | CSV/TSV + Prompt-Template | prompt/completion mit JSON-Ziel | leere Zielwerte, Typkonvertierung, Duplikate |
| `from-logs` | JSONL/JSON mit Rollen | chat-Paare | Rollen-Normalisierung, leere Turns, Mindestlänge |
| `augment` | bestehender Datensatz | Varianten der User-Turns | Semantik-Drift: Judge ≥ Schwelle, Near-Dup-Ausschluss |

Gemeinsame Regeln:
- **Kosten:** ohne `--max-cost` startet kein Teacher-Lauf; Preflight schätzt und verweigert bei Überschreitung.
- **Cache:** identischer Prompt ⇒ kein zweiter Call (über `tuner.distill.Teacher`).
- **Judge-Filter:** jedes Beispiel wird 0–5 bewertet; unter Schwelle ⇒ verworfen und gezählt.
  Unparsebares Urteil wird gezählt; >20 % unparsebar ⇒ Abbruch (Template-Drift), kein stilles Nullen.
- **Dedup:** normalisiert exakt + Near-Dup (Token-Jaccard ≥ 0.9).
- **Split:** deterministisch per Hash über den User-Text; gleiche Frage landet nie in beiden Splits.
- **Report:** `written`, `dropped` mit Gründen, `cost_usd`, `usage`, `provenance`.

## 12. Revision 10 — Rechtssprach-Korpus aus der Bundes-API (beauftragt)

Ziel: ein Datensatz zum Training von Rechtssprache, **ohne Modell und ohne GPU** bei der Erzeugung.
Quelle: `https://testphase.rechtsinformationen.bund.de/v1` (Rechtsprechung + Legislation).

- **Eigenständiges Werkzeug** `tools/legal_dataset.py`: kein `tuner`-Import, kein Teacher, kein Judge,
  keine Kosten, kein Tokenizer, nur stdlib (`urllib`, `json`, `xml.etree`, `hashlib`).
  `tuner` konsumiert nur das Ergebnis; die Kopplung ist das Dateiformat, nicht Code.
- Abruf: Suche über `/rechtsprechung` (Filter `--court`, `--date-from`, `--date-to`, `--search-term`)
  und `/legislation` (`mostRelevantOn`), Volltexte je Dokument über JSON bzw. LegalDocML-XML.
  Antworten werden per URL-Hash gecacht (`.cache/legal/`), 429 ⇒ `Retry-After`, 5xx ⇒ Backoff.
- Extraktion: Entscheidungen aus den strukturierten Feldern (`leitsatz`, `tenor`, `tatbestand`,
  `entscheidungsgruende`, `gruende`, `abweichendeMeinung`); Normen aus `article`-Elementen
  (`num` + `heading` + Text), Marker/Fußnoten werden verworfen.
- Ausgabeformat: **`completion`** (`prompt` = Zitatkopf + Abschnitt, `completion` = Text-Chunk),
  damit `tuner validate --fmt completion` und `tuner train` ohne Anpassung funktionieren.
  Bewusst kein `chat`: Chat setzt ein modellspezifisches Template voraus.
- Chunks ≤ `--chunk-size` (Default 1200), satzgrenzenbewusst, keine Überlappung; Fragmente
  < `--min-chars` werden verworfen. Dedup über normalisierten Text-Hash.
- Split deterministisch per Hash (Default 15 % Eval), Dateien `corpus.jsonl`, `train.jsonl`,
  `eval.jsonl`, `manifest.json` (Filter, Dokumentliste, Zähler, SHA-256 je Datei, Lizenzhinweis).
- Lizenz: Die Testphase-API hat noch keine Nutzungsbedingungen (erwartet 2028); das Manifest
  schreibt das fest, statt eine Lizenz zu erfinden.

## 12. Revision 11 — Stil-Korpora und Rechtssprache

- Neue Kennzahl `holdout_loss` (maskierte CE auf ungesehenen Zeilen + Perplexity) und
  `tuner eval --loss`: die richtige Messung für Sprach-/Stilkorpusse, wo exact match sinnlos ist.
- Rechtssprach-Korpus aus `tools/legal_dataset.py` (Fortsetzungsformat, 918/161) auf Granite 3.1
  MoE 1B: Holdout-Loss 2,097 → 1,752 (ppl 8,14 → 5,77), VRAM 5,72 GB.
- Grenze dokumentiert: Zitate werden erfunden; für Rechtsberatung sind Zitate aus Retrieval zu beziehen,
  nicht aus Gewichten.

## 13. Revision 12 — Export-Kontrolle (beauftragt)

`tuner eval --gguf <url>` vergleicht drei Pfade auf **demselben** Satz mit **einem** Prompt-String:
Basis (Transformers), Adapter (Transformers+PEFT), GGUF (llama.cpp `/completion` oder
`/v1/completions`, roher Prompt, `temperature=0`). Kennzahlen: exact match, Feld-Genauigkeit,
gepaarter Bootstrap GGUF-gegen-Adapter und Adapter-gegen-Basis. Toleranz (`--tolerance`, Default 0,02)
wird **berichtet, nicht durchgesetzt** — kleine Eval-Sets vertragen keinen harten Abbruch.

Belegt (Rev. 12): Qwen3-0.6B + SMS-Adapter, 12 Beispiele — Basis 0/12, Adapter 12/12, f16-GGUF 12/12,
Q4_K_M-GGUF 12/12. Bei 12 Beispielen ist das CI nullbreit: kleine Verschlechterungen sind damit
**nicht** nachweisbar, dafür braucht es ein größeres Eval-Set.
