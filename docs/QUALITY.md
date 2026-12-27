# Wie man Modellqualität testet

Loss ist kein Qualitätsmaß. Ein Modell kann den Loss halbieren und trotzdem schlechter antworten
(oder Format, Persona und Fachlichkeit gegen ein leeres Template eintauschen). Deshalb vier
voneinander unabhängige Messungen, alle in `tuner eval` und `tuner.evaluate` implementiert.

## 1. Format-Treffer (exact match, normalisiert)

Die billigste, härteste Frage: Ist die Antwort *exakt* die Zielantwort? Normalisiert werden
Whitespace und Groß-/Kleinschreibung, nicht der Inhalt.

```bash
uv run python -m tuner eval --model Qwen/Qwen3-0.6B --adapter runs/x/adapter \
  --data data/eval.jsonl --out runs/eval/report.json
```

Grenze: bei freien Antworten ist exact match fast immer 0. Deshalb nur für Aufgaben mit
deterministischem Zielformat (Klassifikation, Extraktion, feste Sätze) sinnvoll.

## 2. Feld-Genauigkeit für strukturierte Ausgaben

Für JSON-Aufgaben (der SMS-Extraktor aus Teil 3) ist das die aussagekräftigste Zahl: pro Schlüssel
richtig, plus „ganzer Datensatz exakt". Zahlen werden numerisch verglichen (`12.5 == 12.50`),
Strings case-insensitiv. Nicht parsebare Antworten zählen als falsch, werden aber separat
ausgewiesen (`parsed`), damit „Modell antwortet Prosa" nicht wie „Modell antwortet falsch" aussieht.

```bash
uv run python -m tuner eval --model ... --adapter ... --data data/sms_eval.jsonl \
  --keys betrag,kategorie,haendler
```

Typische Zielwerte: ein Feld unter 80 % ist ein Datenproblem, nicht ein Hyperparameter-Problem.

## 3. Gepaarter Vergleich mit Konfidenzintervall

„Nachher 62 %, vorher 55 %" ist ohne Unsicherheit wertlos. `paired_bootstrap` zieht 2 000
Bootstrap-Stichproben über die Differenz pro Beispiel und liefert ein 95-%-Intervall. Enthält es 0,
ist der Unterschied nicht belegt — unabhängig davon, wie gut er aussieht. Das ist der einzige
eingebaute Test, der auch bei kleinen Eval-Sets ehrlich bleibt.

Ergebnis im Report:
```
tuned vs base: +0.070 [-0.010, +0.150] n=24 not significant
```

## 4. LLM-as-Judge (Teacher als Prüfer)

Für Aufgaben ohne eindeutige Referenz (Persona, Ton, Zusammenfassungen) bewertet ein stärkeres
Modell die Antwort 0–5 nach festem JSON-Schema. `tuner.distill.judge` erzwingt parsebare Antworten:
ein unparsebares Urteil ist ein Fehler, keine 0 — sonst sehen kaputte Läufe wie schlechte Modelle aus.
Vor dem Einsatz kalibrieren: 20 Beispiele selbst bewerten und die Judge-Scores vergleichen.
Belegt: ein Judge **ohne Quelle** bewertet korrekte Antworten falsch („Zeit ist nicht korrekt", obwohl
sie im Handbuch steht), und ein zu weicher Prompt vergibt 5/5 an eine reine Denk-Ramme. Für
dokumentgestützte Daten deshalb `judge_grounded()` (Quelle im Prompt) und eine Formulierung, die
nicht direkt antwortende Antworten auf ≤2 begrenzt.

## Was man zusätzlich prüfen sollte (und warum es nicht eingebaut ist)

| Prüfung | Warum | Status |
|---|---|---|
| **Kontamination** (Eval-Beispiele im Trainingsset) | macht jede Zahl wertlos | eingebaut als `leakage`-Check im Validator |
| **Regression-Suite** (goldene Prompts, die immer gehen müssen) | Fine-Tuning zerstört gern bestehende Fähigkeiten | nicht eingebaut: braucht kuratiierte Prompts pro Projekt |
| **Perplexity auf Holdout** | erkennt Overfitting schneller als Loss | Holdout-Loss wird im Training mitgeloggt, nicht im Eval |
| **Länge/Truncation-Quote** | abgeschnittene Antworten zählen sonst als falsch | nicht eingebaut, im Report als Detail einsehbar |
| **Baseline-Vergleich (Prompting statt Fine-Tuning)** | oft reicht ein guter Prompt | manuell: `tuner chat` ohne Adapter |
| **Menschliche Stichprobe** | Judge ist auch nur ein Modell | nicht ersetzbar |

## Empfohlene Reihenfolge

1. `tuner validate` — Datenqualität (blockiert Training, wenn Antworten leer/dupliziert/geleakt sind).
2. Trainings-Loss nur als Gesundheitscheck (fällt er nicht, ist die Pipeline kaputt).
3. `tuner eval` mit `--keys` auf einem **nie trainierten** Holdout-Set.
4. Gepaarter Bootstrap: ist der Unterschied belegt?
5. Judge + 20 menschliche Stichproben für alles, was nicht messbar ist.
6. Erst dann über Hyperparameter reden.
