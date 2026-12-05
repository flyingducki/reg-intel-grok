"""Prompt templates for the Grok enrichment pass.

Two calls are made per document:

1. ``chunk_messages`` — one extraction call per chunk. It returns grounded
   requirements and ambiguity/risk flags only, which keeps the answer small and
   easy to validate.
2. ``synthesis_messages`` — one call over the condensed per-chunk results. It
   writes the executive summary, the readiness checklist, and the draft
   questions for the agency.

Both prompts demand strict JSON, prohibit invented citations, and cap list
lengths so a long guideline cannot blow up the output or the bill.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping

SYSTEM_PROMPT = (
    "You are a senior regulatory affairs (RA) analyst who prepares FDA, EMA and MFDS "
    "submissions for biotech and pharmaceutical programmes. You read excerpts of public "
    "regulatory guidance and convert them into grounded, actionable analysis for an RA "
    "team.\n"
    "Hard rules:\n"
    "1. Ground every item in the supplied text. Quote at most 25 words as evidence.\n"
    "2. Never invent article numbers, dates, thresholds, study names or requirements "
    "that the text does not state. If the text is silent, say so.\n"
    "3. Classify every item into exactly one domain: CMC, Nonclinical, Clinical, or "
    "Regulatory Strategy.\n"
    "4. Reply with a single JSON object and nothing else. No markdown fences, no prose.\n"
)

CHUNK_SCHEMA = {
    "requirements": [
        {
            "domain": "CMC | Nonclinical | Clinical | Regulatory Strategy",
            "requirement": "one sentence, imperative or declarative, max 45 words",
            "evidence": "short verbatim quote from the excerpt, max 25 words",
            "priority": "high | medium | low",
            "section": "heading the item came from, or '' if unknown",
        }
    ],
    "risks": [
        {
            "risk": "ambiguity, gap or conditional language worth resolving with the agency",
            "why": "why it matters for a submission, max 30 words",
            "evidence": "short verbatim quote, max 25 words",
            "severity": "high | medium | low",
        }
    ],
}

SYNTHESIS_SCHEMA = {
    "summary": "max 180 words, plain prose, no bullet points",
    "checklist": [
        {
            "domain": "CMC | Nonclinical | Clinical | Regulatory Strategy",
            "item": "concrete, assignable action, max 30 words",
            "evidence_needed": "document or data pack that proves it, max 20 words",
            "owner_role": "e.g. CMC lead, Clinical operations lead, RA lead",
        }
    ],
    "questions": [
        {
            "audience": "FDA | EMA | MFDS | ICH",
            "question": "one question an RA lead could ask the agency, max 40 words",
            "rationale": "what a clear answer would change, max 25 words",
        }
    ],
    "risks": [
        {
            "risk": "cross-cutting ambiguity or submission risk",
            "why": "why it matters, max 30 words",
            "severity": "high | medium | low",
        }
    ],
}


def _dump_schema() -> str:
    return json.dumps({"requirements": CHUNK_SCHEMA["requirements"], "risks": CHUNK_SCHEMA["risks"]}, indent=2)


def chunk_messages(
    chunk: str,
    *,
    agency: str,
    index: int,
    total: int,
    section_hint: str = "",
) -> List[Dict[str, str]]:
    """Build the extraction messages for one chunk."""
    hint = f"\nLikely section heading for this excerpt: {section_hint}" if section_hint else ""
    user = (
        f"Analysis target agency context: {agency}.\n"
        f"Excerpt {index} of {total} from a public regulatory guideline.{hint}\n\n"
        "Extract at most 12 requirements and at most 6 risks. Prefer explicit "
        "obligations (must, shall, required, should) and explicit conditionals "
        "(may, as appropriate, case-by-case, if applicable). Skip table-of-contents "
        "lines, page numbers and boilerplate.\n\n"
        f"Return JSON with exactly this shape:\n{_dump_schema()}\n\n"
        "--- BEGIN EXCERPT ---\n"
        f"{chunk}\n"
        "--- END EXCERPT ---"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def synthesis_messages(
    *,
    agency: str,
    title: str,
    scope: Mapping[str, Any],
    extraction: Mapping[str, Any],
    heuristic_summary: str,
) -> List[Dict[str, str]]:
    """Build the synthesis messages over the condensed extraction results."""
    digest = {
        "title": title,
        "agency_context": agency,
        "detected_scope": scope,
        "requirements": extraction.get("requirements", [])[:60],
        "risks": extraction.get("risks", [])[:30],
    }
    user = (
        "Below is the condensed result of a chunk-by-chunk extraction from one "
        "regulatory document, plus a deterministic summary produced by the tool. "
        "Write the analyst layer on top of it.\n\n"
        "Requirements:\n"
        "- summary: 3-5 sentences for an RA director. State what the document covers, "
        "which obligations matter most, and the biggest open question. No bullet points.\n"
        "- checklist: 6-12 submission-readiness actions an RA team can assign today. "
        "Each must trace to a requirement in the input; do not add new requirements.\n"
        "- questions: 4-8 questions to put to the agency. Phrase them as a sponsor would, "
        "and make each one answerable in a scientific-advice or pre-submission meeting.\n"
        "- risks: 3-8 cross-cutting risks that survive chunking. Do not repeat a risk "
        "verbatim; merge duplicates.\n\n"
        f"Return JSON with exactly this shape:\n{json.dumps(SYNTHESIS_SCHEMA, indent=2)}\n\n"
        "--- BEGIN EXTRACTION DIGEST ---\n"
        f"{json.dumps(digest, ensure_ascii=False, indent=2)}\n"
        "--- END EXTRACTION DIGEST ---\n\n"
        "Deterministic summary for reference (may be terse or wrong; verify against "
        f"the digest):\n{heuristic_summary}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
