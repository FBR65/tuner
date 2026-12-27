# tools/

Eigenständige Werkzeuge, die **nicht** Teil des `tuner`-Pakets sind. Sie importieren weder `tuner`
noch `torch`; die Kopplung an das Training ist ausschließlich das Dateiformat.

| Werkzeug | Zweck |
|---|---|
| `legal_dataset.py` | Rechtssprach-Korpus aus der Bundes-API bauen (stdlib, ohne Modell/GPU) |
| `mutate_legal.py` | 5 Mutanten für `legal_dataset.py`; keiner darf überleben |
| `mutate.py`, `secrets.py` | Gauntlet-Layer des `tuner`-Projekts |

---

# `legal_dataset.py` — Rechtssprach-Korpus aus der Bundes-API

Quelle: **`https://testphase.rechtsinformationen.bund.de/v1`** (Testphase, kein API-Key).
Erzeugt aus Entscheidungen und Gesetzestexten ein `prompt`/`completion`-JSONL, das `tuner` direkt
validieren und trainieren kann. Kein Teacher, kein Judge, kein Tokenizer, keine GPU.

```bash
python tools/legal_dataset.py --out data/legal --decisions 40 --legislation 8

# nur BGH-Entscheidungen ab 2025, 100 Stück:
python tools/legal_dataset.py --out data/bgh --court BGH --date-from 2025-01-01 --decisions 100
```

## 1. API-Aufrufe

Alle Aufrufe sind `GET`, ohne Authentifizierung, `Accept: application/json, application/xml`.
`{Basis}` ist `https://testphase.rechtsinformationen.bund.de/v1`.

| # | Aufruf | Query-Parameter | Wofür |
|---|---|---|---|
| 1 | `{Basis}/rechtsprechung` | `pageIndex`, `size=100`, `sort=-date`, `court`, `dateFrom`, `dateTo`, `searchTerm` | Suche nach Entscheidungen; liefert `member[].item.documentNumber` |
| 2 | `{Basis}/rechtsprechung/{documentNumber}` | – | Volltext + Metadaten einer Entscheidung (JSON) |
| 3 | `{Basis}/legislation` | `pageIndex`, `size=100`, `mostRelevantOn`, `searchTerm` | Suche nach Gesetzen; liefert `legislationIdentifier` (ELI) und `encoding` |
| 4 | `{Basis}/legislation/{eli}` | – | Fallback: `encoding` nachladen, wenn das Suchergebnis keinen XML-Link enthält |
| 5 | `{contentUrl}` aus `encoding` (z. B. `…/regelungstext-1.xml`) | – | LegalDocML-XML mit den `article`-Elementen (Volltext) |

Details:

- **Paging:** `pages = ceil(N / 100)`, `size=100`, `pageIndex=0…`. Abbruch, wenn `member` leer ist
  oder `view.next` fehlt. Es werden höchstens die ersten `N` Treffer verarbeitet.
- **Filter:** `--court`, `--date-from`, `--date-to` wirken nur auf Entscheidungen.
  `--search-term` wirkt auf beide Suchen. `--date-to` dient bei Gesetzen zugleich als
  `mostRelevantOn` (Default: heutiges Datum).
- **XML-Link:** bevorzugt `encodingFormat == "application/xml"` aus dem Suchergebnis; fehlt er,
  wird Aufruf 4 gemacht. Ein `contentUrl` mit `/v1/…` wird gegen den Ursprung der Basis-URL
  aufgelöst, nicht doppelt präfigiert.
- **Rechtsprechungs-Felder:** `leitsatz`, `tenor`, `tatbestand`, `entscheidungsgruende`, `gruende`,
  `abweichendeMeinung` — in dieser Reihenfolge, leere Felder entfallen.
- **Legislation-XML:** je `article` werden `num` + `heading` zur Abschnittsüberschrift; der Body
  entsteht aus den übrigen Kindelementen (`p`, `blockList`, `item`, `num`). `marker`,
  `authorialNote`, `note`, `footnote` werden verworfen.

## 2. HTTP-Verhalten

| Aspekt | Verhalten |
|---|---|
| Timeout | 60 s pro Request |
| Retries | 4 Wiederholungen (5 Versuche) |
| `429 Too Many Requests` | wartet `Retry-After` (Fallback 1 s) |
| `5xx` / Netzwerkfehler | exponentieller Backoff (1, 2, 4, … s, max. 60 s) |
| `4xx` außer 429 | kein Retry, Fehler wird gemeldet |
| Drosselung | 0,1 s Mindestabstand zwischen Requests (API-Limit: ~600/min) |
| Cache | `.cache/legal/<sha256(url)>.bin`; read-through, atomar geschrieben |
| `--no-cache` | weder lesen noch schreiben |

Der Cache enthält die **Rohantworten**. Ein erneuter Lauf mit denselben Filtern ist damit ohne
Netzwerk möglich und byte-identisch (Zeitstempel steht nur im Manifest).

## 3. Optionen

| Option | Default | Bedeutung |
|---|---|---|
| `--out DIR` | (Pflicht) | Zielverzeichnis |
| `--decisions N` | `25` | Anzahl Entscheidungen (`0` = überspringen) |
| `--legislation N` | `5` | Anzahl Gesetze (`0` = überspringen) |
| `--court` | – | Gerichtsfilter, z. B. `BGH`, `BVerfG` |
| `--date-from` | – | Entscheidungsdatum ≥ `YYYY-MM-DD` |
| `--date-to` | – | Entscheidungsdatum ≤ `YYYY-MM-DD`; bei Gesetzen `mostRelevantOn` |
| `--search-term` | – | Stichwortfilter für beide Quellen |
| `--chunk-size` | `1200` | maximale Zeichen pro `completion` |
| `--min-chars` | `160` | kürzere Fragmente werden verworfen |
| `--eval-ratio` | `0.15` | Anteil Eval-Split |
| `--base-url` | Testphase-URL | andere Instanz/Version |
| `--cache-dir` | `.cache/legal` | Cache-Verzeichnis |
| `--no-cache` | aus | Cache deaktivieren |

Exit-Code: `0`, wenn Zeilen geschrieben wurden, sonst `1` (z. B. keine Treffer).

## 4. Ausgabe

```
data/legal/
├── corpus.jsonl     # alle Zeilen (deterministisch nach Text-Hash sortiert)
├── train.jsonl      # (1 - eval_ratio)
├── eval.jsonl       # eval_ratio (mind. 1 Zeile bei > 1 Zeile, sofern eval_ratio > 0)
└── manifest.json    # Filter, Dokumente, Zähler, SHA-256, Lizenzhinweis
```

Eine Zeile (`prompt` endet immer mit Leerzeile, damit `completion` sauber beginnt):

```json
{
  "prompt": "BGH, Urteil vom 2026-12-15 – VIII ZR 152/24\nEntscheidungsgründe\n\n",
  "completion": "April 2020 lagen, dass die Zuteilung …",
  "source": {
    "type": "rechtsprechung",
    "id": "KORE310652026",
    "ecli": "ECLI:DE:BGH:2026:151226UVIIIZR152.24.0",
    "url": "https://testphase.rechtsinformationen.bund.de/v1/rechtsprechung/KORE310652026",
    "section": "Entscheidungsgründe"
  },
  "provenance": {
    "generator": "legal_dataset.py",
    "api": "https://testphase.rechtsinformationen.bund.de/v1"
  }
}
```

`source.type` ist `rechtsprechung` oder `legislation`; bei Gesetzen enthält `id` das ELI und
`section` z. B. `§ 15 Versandhandel`.

`manifest.json` u. a.:

```json
{
  "kind": "legal-language-corpus",
  "created_at": "2026-12-27T14:56:00+00:00",
  "api": "https://testphase.rechtsinformationen.bund.de/v1",
  "format": "completion",
  "filters": {"decisions": 40, "legislation": 8, "court": null, "chunk_size": 1200},
  "counts": {"documents": 48, "rows": 1079, "train": 918, "eval": 161, "dropped": {}},
  "documents": [{"type": "rechtsprechung", "id": "KORE…", "url": "…", "title": "…"}],
  "files": {"corpus.jsonl": {"rows": 1079, "sha256": "…"}},
  "license": "Testphase-API: Nutzungsbedingungen … noch nicht festgelegt …"
}
```

## 5. Regeln

- **Chunking:** satzgrenzenbewusst; Absätze werden gepackt, überlange Absätze an Satz-, dann an
  Wortgrenzen getrennt. Jeder Chunk ≤ `--chunk-size`, keine Überlappung, kein Textverlust.
- **Dedup:** normalisierter Text-Hash (Whitespace + Kleinschreibung); Duplikate werden gezählt,
  nicht geschrieben.
- **Split:** deterministisch per Hash über den Completion-Text. Gleicher Text landet nie in beiden
  Splits; das ist auch die Leakage-Prüfung von `tuner validate`.
- **Verworfene Zeilen** stehen mit Grund im Report/Manifest: `duplicate`, `too_short`,
  `fetch_error`, `no_text`, `no_xml`.

## 6. Nutzung durch `tuner`

```bash
uv run python -m tuner validate --data data/legal/train.jsonl --fmt completion --eval data/legal/eval.jsonl
uv run python -m tuner train --model Qwen/Qwen3-0.6B --data data/legal/train.jsonl --out runs/legal \
  --seq-len 1024
```

`--fmt completion` ist wichtig: Das Werkzeug erzeugt bewusst kein `chat`-Format, weil das ein
modellspezifisches Template voraussetzen würde. `prompt` wird beim Training maskiert, Loss fällt
nur auf `completion`.

## 7. Tests und Mutation

```bash
uv run pytest -q tests/test_legal_dataset_tool.py
uv run coverage run --branch --source=tools -m pytest -q tests/test_legal_dataset_tool.py
uv run coverage report -m --include='tools/legal_dataset.py'
uv run python tools/mutate_legal.py     # 5/5 müssen sterben; Baum muss clean sein
```

Die Tests nutzen Fixtures (JSON/XML) und einen injizierten `api`-Parameter; kein Netzzugriff.
`mutate_legal.py` prüft vor und nach dem Lauf `git status` und stellt jede Datei wieder her.

## 8. Grenzen

- **Lizenz:** Für die Testphase-Daten sind noch keine Nutzungsbedingungen festgelegt (erwartet
  2028). Das Manifest schreibt das fest, statt eine Lizenz zu erfinden.
- **Nur aktuelle Gesetzesfassungen:** historische Versionen sind laut API erst ab 2028 verfügbar.
- **Strukturkorpus, keine Aufgaben:** keine Q&A-/Klassifikationspaare; genau das macht das Werkzeug
  modellunabhängig.
- **Dedup exakt, nicht semantisch:** ähnliche Formulierungen bleiben erhalten.
- **Eval-Split nach Hash, nicht nach Rechtsgebiet:** für Sprachkorpus geeignet, nicht für
  Fähigkeitsmessung.
- **Personenbezug:** Entscheidungen sind öffentlich, enthalten aber Namen und Sachverhalte; vor
  einer Veröffentlichung trainierter Modelle prüfen.
- **Testphase:** Die API kann sich ändern. Der Cache friert den abgerufenen Stand ein; für einen
  neuen Stand `--no-cache` oder ein anderes `--cache-dir` verwenden.
