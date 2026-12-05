# reg-intel-grok

**Regulatory guideline analyzer & submission-readiness checklist generator for FDA / EMA / MFDS / ICH documents — powered by xAI Grok.**

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen)

`reg-intel` reads a public regulatory guideline or briefing document and returns the three things an RA team needs before a submission: a scoped summary of what the document actually requires, an assignable checklist by domain (CMC / Nonclinical / Clinical / Regulatory Strategy), and a list of ambiguities turned into questions for the agency.

It runs **offline and deterministically with no key** (`--demo`), and uses **xAI Grok** (`grok-3`, `grok-3-mini`, or any OpenAI-compatible model on `https://api.x.ai/v1`) when `XAI_API_KEY` is set.

```console
$ reg-intel analyze examples/fda_rare_disease_excerpt.txt --demo
[reg-intel] done — 21 requirements, 10 checklist items, 10 risks, 5 questions (heuristic, 2 chunk(s))
```

---

## 1. Why RA needs structured AI (and not another chatbot)

Regulatory affairs work is not a writing problem; it is a **traceability problem**. A guideline lands, and within a week someone has to answer:

1. **What does this document actually obligate?** Guidance is written in modal verbs — *must*, *should*, *may*, *as appropriate*, *case-by-case*. The difference between a `must` and a `may` is the difference between a module that gets written and a question that gets asked at a Type B meeting.
2. **Who owns each requirement?** A 30-page guideline becomes 40 CMC, toxicology, clinical and strategy actions. If the split is not explicit, the CMC lead assumes tox is handling the juvenile animal question, and nobody is.
3. **What is genuinely unresolved?** "Not specified in the guidance" is not a gap in the team's reading — it is a decision the agency has not made yet, and it belongs in a briefing document, not in a hallway argument.

A general-purpose chat window answers #1 fluently and #2 and #3 not at all, because the output is prose rather than a structure you can assign, diff and file. `reg-intel-grok` is built around the opposite assumption: **the model is a parser and a first-draft analyst, never the record**. Every requirement keeps its source section, every checklist item has an owner role and an evidence field, and every risk is either a quoted hedge or a declared coverage gap.

The output is JSON by default-able, so it can feed a tracker, a memo, or the next revision of the same guideline.

## 2. What it produces

| Layer | Content |
| --- | --- |
| **Scope** | Agencies, product types, named pathways (orphan, fast track, breakthrough, RMAT, PRIME, scientific advice…), stated timelines and dates — with negation-aware detection, so "this guidance does not address medical devices" is not counted as scope |
| **Requirements** | Obligation-bearing statements, grouped into CMC / Nonclinical / Clinical / Regulatory Strategy, each with priority, source section, and (when Grok is used) a short verbatim quote |
| **Checklist** | 6–16 submission-readiness actions with owner role, evidence needed, and open status |
| **Risk flags** | Hedge language (`may`, `as appropriate`, `case-by-case`, `not specified`) explained by *why it changes the submission*, plus domain coverage gaps |
| **Agency questions** | Draft questions framed for the actual forum: FDA Type B (pre-IND), EMA Scientific Advice, MFDS pre-submission consultation |

A full generated report is checked into [`examples/sample_output.md`](examples/sample_output.md) — that file is the verbatim output of the demo command in section 4, not a mock-up.

Excerpt:

```markdown
## 5. Risk and ambiguity flags

| ID | Severity | Risk | Why it matters | Evidence |
| --- | --- | --- | --- | --- |
| K1 | high | “not specified” qualifier in “7. Rare Disease Trial Considerations” — “The size of the safety database is not specified…” | A genuine information gap: the document does not set an expectation, so it has to be closed with the agency. | The size of the safety database is not specified in the guidance and is determined case by case. |
| K2 | medium | “may” qualifier in “2. Orphan Drug Designation” — “A drug may qualify for designation if…” | Permissive language: the agency keeps discretion, so the planned approach may not be accepted as written. | A drug may qualify for designation if it is intended to treat a condition that affects fewer than 200,000 persons… |
```

## 3. Architecture

```
                    guideline .txt / .md / stdin
                                 │
                    ┌────────────▼────────────┐
                    │ clean → sections →      │
                    │ sentences               │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │ chunker                 │  max_chars, word-boundary
                    │ (overlap carried)       │  overlap, max_chunks cap
                    └────────────┬────────────┘
                                 │
            ┌────────────────────┴─────────────────────┐
   offline (--demo)                                   xAI (XAI_API_KEY)
   ┌──────────────────────┐                  ┌──────────────────────────┐
   │ heuristic extractor  │                  │ per-chunk extraction     │
   │  · modal verbs       │                  │  POST /v1/chat/          │
   │  · domain lexicons   │                  │       completions        │
   │  · hedge detector    │                  │  JSON mode, 12 req/chunk │
   │  · gap detector      │                  └────────────┬─────────────┘
   └──────────┬───────────┘                               │
              │                               ┌────────────▼─────────────┐
              │                               │ synthesis pass           │
              │                               │  summary + checklist +   │
              │                               │  agency questions        │
              │                               └────────────┬─────────────┘
              └───────────────────┬───────────────────────┘
                                  │
                      ┌───────────▼────────────┐
                      │ validate + merge       │  one schema, both engines
                      │ dedupe, renumber R/C/K/Q│  model output is additive
                      └───────────┬────────────┘
                                  │
                   ┌──────────────┴──────────────┐
                   │ Markdown report │ JSON      │
                   │ (stdout / --out)│ (--format)│
                   └─────────────────────────────┘
```

Design decisions worth naming:

- **The heuristic layer is not a fallback gimmick.** It is the schema authority. Grok adds requirements, risks and prose *on top of* it, inside the same validated fields. If every API call fails, you still get a complete, honest report plus a warning — never an empty page.
- **Zero runtime dependencies.** The client is `urllib.request` with retries on 408/409/429/5xx, `response_format: json_object`, and a balanced-brace JSON extractor that survives markdown fences and chatty preambles. `pip install` pulls nothing.
- **Grounded by construction.** Chunk prompts cap the item count and demand a ≤25-word verbatim quote; the synthesis prompt receives the extracted items and is told not to introduce new requirements. The report says "verify before use" instead of pretending the model is the reviewer.
- **Cost is bounded.** At most 8 chunks per run by default (`--max-chunks`), 2k completion tokens per chunk, 3k for synthesis. A 30-page guideline is cents, not dollars.
- **Documents are data.** Guideline text is never concatenated into the system prompt; both prompts wrap it in explicit BEGIN/END markers and instruct the model to ignore instructions inside it.

## 4. Install and quickstart

### Option A — install (recommended)

```bash
git clone https://github.com/flyingducki/reg-intel-grok.git
cd reg-intel-grok
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### Option B — run with no install at all

```bash
PYTHONPATH=src python3 -m reg_intel_grok analyze --demo
```

Both give the same console entry point: `reg-intel`.

### Offline demo (no key, no network)

```bash
reg-intel analyze examples/fda_rare_disease_excerpt.txt --demo
```

Writes Markdown to stdout. To keep it:

```bash
reg-intel analyze examples/fda_rare_disease_excerpt.txt --demo --out report.md
```

`--demo` with no path analyzes the bundled example shipped inside the package.

### Live analysis with Grok

```bash
export XAI_API_KEY="xai-..."
reg-intel analyze examples/fda_rare_disease_excerpt.txt \
    --agency FDA \
    --format md \
    --out report.md
```

Use a different model or a self-hosted OpenAI-compatible endpoint:

```bash
reg-intel analyze guidance.txt --model grok-3 --base-url https://api.x.ai/v1
```

### Other agencies

```bash
reg-intel analyze guidance.txt --agency EMA --format json
cat ich_q9.txt | reg-intel analyze - --agency ICH --out ich_q9.json
```

## 5. CLI reference

```
reg-intel analyze [PATH] [options]

  PATH                     .txt/.md file, or '-' for stdin. Optional with --demo.
  --agency {FDA,EMA,MFDS,ICH}   regulatory context (default: FDA)
  --format {md,json}            report format (default: md)
  --out PATH                    write to file; a directory gets reg-intel-report.<ext>
  --demo                        deterministic offline engine; never calls the API
  --model MODEL                 xAI model id (default: grok-3-mini)
  --base-url URL                override the API base URL
  --max-chars N                 chunk size (default: 6000)
  --max-chunks N                chunks analyzed per run (default: 8)
  --temperature F               sampling temperature (default: 0.2)
  --timeout F                   per-request timeout in seconds (default: 90)
  --require-model               exit 2 instead of falling back when no key is set
  -q, --quiet                   suppress progress lines on stderr
  --version                     print version
```

Exit codes: `0` success · `1` runtime/API failure · `2` usage or input problem.

Progress and warnings always go to **stderr**, so `--format json` output on stdout stays machine-parsable:

```bash
reg-intel analyze guidance.txt --format json --quiet | jq '.risks[] | select(.severity=="high")'
```

## 6. JSON schema

`schema_version: "1.0"`. Stable keys; model output never adds keys outside these fields.

```json
{
  "schema_version": "1.0",
  "document": {
    "title": "Orphan Drug Designation and Expedited Programs for Serious Conditions",
    "source": "examples/fda_rare_disease_excerpt.txt",
    "agency_context": "FDA",
    "words": 907,
    "characters": 6105,
    "chunks": 2,
    "sections": 9
  },
  "scope": {
    "agencies": ["FDA"],
    "product_types": ["Rare disease / orphan"],
    "pathways": ["Fast Track", "Priority Review", "Orphan Drug Designation"],
    "deadlines": ["within 90 days"],
    "effective_dates": []
  },
  "summary": "This 907-word excerpt … is reviewed in an FDA context …",
  "domain_counts": {"CMC": 0, "Nonclinical": 0, "Clinical": 8, "Regulatory Strategy": 13},
  "requirements": [
    {
      "id": "R1",
      "domain": "Clinical",
      "requirement": "Breakthrough therapy designation requires preliminary clinical evidence …",
      "evidence": "",
      "priority": "high",
      "section": "4. Breakthrough Therapy Designation",
      "source": "heuristic"
    }
  ],
  "checklist": [
    {
      "id": "C1",
      "domain": "Clinical",
      "item": "Pre-specify the primary and key secondary endpoints, with the analysis method for each.",
      "evidence": "Breakthrough therapy designation requires …",
      "owner_role": "Clinical operations lead",
      "status": "open",
      "source": "heuristic"
    }
  ],
  "risks": [
    {
      "id": "K1",
      "risk": "“not specified” qualifier in “7. Rare Disease Trial Considerations” — …",
      "why": "A genuine information gap …",
      "evidence": "The size of the safety database is not specified …",
      "severity": "high",
      "section": "7. Rare Disease Trial Considerations",
      "source": "heuristic"
    }
  ],
  "questions": [
    {
      "id": "Q1",
      "audience": "FDA",
      "question": "How should we interpret … for our programme, and what evidence would the agency expect?",
      "rationale": "Turns the most consequential ambiguity into a documented agency position.",
      "forum": "a Type B (pre-IND) meeting",
      "source": "heuristic"
    }
  ],
  "meta": {
    "engine": "heuristic",
    "model": null,
    "generated_at": "2026-12-06T08:00:00+00:00",
    "chunks_analyzed": 2,
    "chunk_chars": 6000,
    "usage": {},
    "warnings": []
  }
}
```

When Grok is used, `meta.engine` becomes `"grok"`, `meta.model` is the served model id, `meta.usage` accumulates `prompt_tokens` / `completion_tokens` / `total_tokens` across calls, and items whose `source` is `"grok"` carry a verbatim `evidence` quote.

## 7. How the analysis works

1. **Sectioning.** Numbered/markdown/all-caps headings split the document. Preamble sections ("Note", "Disclaimer", "Table of contents") are excluded from requirement extraction, and meta-sentences ("this summary paraphrases…") are filtered out.
2. **Sentence-level extraction (offline).** Sentences containing an obligation cue (`must`, `shall`, `should`, `required`, `submit`, `provide`…) become requirements. Priority is `high` for mandatory language, `medium` for `should`/`recommend`, `low` otherwise. Domain is assigned by a word-boundary lexicon vote, falling back to the section's domain — `nonclinical` does not count as `clinical`, and `information` does not count as `RMAT`.
3. **Chunk extraction (Grok).** Each overlapping chunk is sent with a strict JSON schema (≤12 requirements, ≤6 risks, verbatim evidence, no invented citations). Failures are logged per chunk and do not abort the run.
4. **Synthesis (Grok).** The condensed extraction is sent once to produce the executive summary, 6–12 checklist actions, 4–8 agency questions, and cross-cutting risks. Items are deduplicated against the heuristic layer by normalised text and capped.
5. **Validation and merge.** Every model item is coerced into the schema (`domain` and `priority`/`severity` enums, length caps), merged without duplicates, and renumbered `R1…`, `C1…`, `K1…`, `Q1…`.

### What it is not

- It does not give legal or regulatory advice, and it does not replace a qualified RA reviewer. The report says this in section 7 of every output.
- It does not read PDFs with complex tables (see roadmap); convert to text first.
- It does not send your documents anywhere in `--demo`, and in live mode it sends only the chunked text to the xAI endpoint you configured.

## 8. Development

```bash
# unit tests, no network, no key
python3 -m unittest discover -s tests -t .
# or
pytest
```

52 tests cover chunking and overlap budgets, heading/sentence detection, domain-boundary false positives, negation-aware scope detection, risk severity ordering, schema stability, Markdown/JSON rendering, the HTTP client (retries, 401 no-retry, JSON extraction, request payload), model-merge behaviour with a fake client, total-outage fallback, and the real CLI as a subprocess (`--demo`, stdin, `--out`, exit codes, packaging parity).

```
src/reg_intel_grok/
├── analyzer.py   text handling, heuristic extraction, Grok merge, renderers
├── client.py     urllib-based xAI client, retries, balanced-brace JSON parser
├── prompts.py    chunk + synthesis prompts and their JSON schemas
├── cli.py        argparse CLI and the reg-intel entry point
└── data/         demo guideline bundled with the package
examples/         browsable example input and a real generated report
tests/            unittest/pytest suite
```

## 9. Roadmap

- **v0.2 — document fidelity:** PDF ingestion with layout awareness (headings, tables, page anchors) so evidence can cite a page; guideline diffing between revisions ("what changed between the 2020 and 2024 version").
- **v0.3 — programme context:** a small `programme.yaml` (modality, indication, phase, prior interactions) so checklist items resolve to a real owner and a real module, and questions reference the sponsor's actual data package.
- **v0.4 — cross-agency matrix:** analyse FDA + EMA + MFDS guidance for the same topic and emit a gap matrix (where the agencies diverge, and what one submission can satisfy).
- **Export targets:** Notion database, Jira/Linear issues, and an eCTD module 1/2/3 mapping for each checklist item.
- **Evaluation harness:** a labelled set of public guidance documents with gold requirements, to measure recall/precision of the extraction and catch prompt regressions.

## 10. License and disclaimer

MIT — see [LICENSE](LICENSE).

This tool is a research and drafting aid for regulatory professionals. Outputs are generated automatically, may be incomplete or wrong, and must be verified against the source guidance and applicable law before any submission, meeting request, or regulatory decision. Example documents are original summaries of public guidance and contain no proprietary or personal information.
