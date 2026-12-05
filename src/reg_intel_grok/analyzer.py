"""Analysis engine: text handling, heuristic extraction, Grok enrichment, renderers.

The engine is deliberately split in two layers.

**Heuristic layer (always on).** Pure standard-library text processing that
detects scope, pulls obligation-bearing sentences out of numbered sections,
assigns each one to a domain, flags hedging language, and drafts agency
questions. It never calls the network, so ``--demo`` and the unit tests run in a
bare Python environment and give byte-stable structure.

**Enrichment layer (opt-in).** When an :class:`~reg_intel_grok.client.XaiClient`
is available, each chunk is sent to Grok for grounded extraction and a final
synthesis call writes the executive summary, the checklist, and the questions.
Model output is validated and merged into the same schema, so downstream
consumers do not need to branch on which engine produced the report.

The public shape of an analysis is documented in ``README.md`` ("JSON schema").
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .client import XaiClient, XaiError
from .prompts import chunk_messages, synthesis_messages

DOMAINS: Tuple[str, ...] = ("CMC", "Nonclinical", "Clinical", "Regulatory Strategy")
PRIORITIES: Tuple[str, ...] = ("high", "medium", "low")

DOMAIN_LEXICON: Dict[str, Tuple[str, ...]] = {
    "CMC": (
        "cmc", "manufactur", "drug substance", "drug product", "impurit", "stability",
        "specification", "batch", "process validation", "analytical", "excipient",
        "sterile", "container closure", "characteris", "potency assay", "quality",
    ),
    "Nonclinical": (
        "nonclinical", "toxicolog", "pharmacolog", "animal", "carcinogen", "genotox",
        "repeat-dose", "adme", "safety pharmacology", "noael", "histopatholog",
        "juvenile animal", "tissue cross-reactivity",
    ),
    "Clinical": (
        "clinical", "trial", "endpoint", "efficacy", "patient", "protocol",
        "informed consent", "adverse event", "randomi", "statistic", "biomarker",
        "pediatric", "dose-escalation", "investigator", "efficacy population",
        "clinical hold",
    ),
    "Regulatory Strategy": (
        "meeting", "advice", "designation", "accelerated", "priority review", "orphan",
        "breakthrough", "fast track", "submission", "approval pathway", "labeling",
        "user fee", "rolling review", "conditional marketing", "pre-ind",
        "pre-submission", "regulatory",
    ),
}

AGENCY_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "FDA": ("food and drug administration", "fda", "21 cfr", "code of federal regulations"),
    "EMA": ("european medicines agency", "ema", "eudralex", "european union", "chmp", "cat "),
    "MFDS": ("mfds", "ministry of food and drug safety", "식품의약품안전처"),
    "ICH": ("international council for harmonisation", "ich "),
    "PMDA": ("pmda", "pharmaceuticals and medical devices agency"),
    "Health Canada": ("health canada",),
    "WHO": ("world health organization", "who "),
}

PRODUCT_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "Small molecule": ("small molecule", "new chemical entity", "nme"),
    "Biologic / protein": ("biologic", "monoclonal antibody", "protein", "fusion protein"),
    "Advanced therapy (gene/cell)": ("gene therapy", "cell therapy", "advanced therapy", "car-t"),
    "Vaccine": ("vaccine", "immunization"),
    "Biosimilar": ("biosimilar",),
    "Medical device": ("medical device", "510(k)", "pma"),
    "Rare disease / orphan": ("rare disease", "orphan", "serious condition"),
    "Pediatric": ("pediatric", "paediatric"),
}

PATHWAY_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "Orphan Drug Designation": ("orphan drug designation", "orphan designation"),
    "Fast Track": ("fast track",),
    "Breakthrough Therapy": ("breakthrough therapy",),
    "Priority Review": ("priority review",),
    "Accelerated Approval": ("accelerated approval",),
    "Regenerative Medicine Advanced Therapy (RMAT)": ("rmat", "regenerative medicine advanced"),
    "Conditional Marketing Authorisation": ("conditional marketing authorisation", "conditional marketing authorization"),
    "PRIME (EMA)": ("prime",),
    "Scientific Advice (EMA)": ("scientific advice",),
    "Pre-IND / Type B meeting": ("pre-ind", "type b", "type a", "type c"),
    "Rolling Review": ("rolling review",),
}

MEETING_FORUM = {
    "FDA": "a Type B (pre-IND) meeting",
    "EMA": "the Scientific Advice procedure",
    "MFDS": "a pre-submission consultation",
    "ICH": "a regional implementation discussion",
    "PMDA": "a PMDA consultation",
    "Health Canada": "a pre-submission meeting",
}

OWNER_BY_DOMAIN = {
    "CMC": "CMC lead",
    "Nonclinical": "Nonclinical / tox lead",
    "Clinical": "Clinical operations lead",
    "Regulatory Strategy": "RA lead",
}

ACTION_RULES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("CMC", ("stability",), "Lock the stability protocol (batches, conditions, timepoints) and map each timepoint to the planned submission date."),
    ("CMC", ("impurit",), "Define the impurity control strategy and justify each limit against the applicable ICH quality guideline."),
    ("CMC", ("specification",), "Release the drug substance and drug product specifications with justification for every acceptance criterion."),
    ("CMC", ("process validation", "manufactur"), "Describe process validation and the control strategy, including critical process parameters and in-process controls."),
    ("CMC", ("analytical", "potency"), "Qualify the analytical methods used to support potency and identity, and record method transfer status."),
    ("Nonclinical", ("toxicolog", "repeat-dose"), "Confirm the repeat-dose toxicology package covers the intended clinical duration and route of administration."),
    ("Nonclinical", ("genotox", "carcinogen"), "Confirm genotoxicity and carcinogenicity assessments are complete for the intended patient population and duration."),
    ("Nonclinical", ("juvenile", "pediatric"), "Confirm whether juvenile animal data are required before a pediatric plan is finalised."),
    ("Clinical", ("endpoint",), "Pre-specify the primary and key secondary endpoints, with the analysis method for each."),
    ("Clinical", ("trial", "protocol"), "Align the protocol synopsis, inclusion criteria and safety monitoring plan with the stated objectives."),
    ("Clinical", ("pediatric",), "Document the pediatric study plan or waiver rationale and the timing of its submission."),
    ("Clinical", ("statistic",), "Confirm the statistical analysis plan handles multiplicity, missing data and interim analyses."),
    ("Regulatory Strategy", ("orphan", "designation"), "Prepare the designation rationale, prevalence estimate and serious-condition justification with source references."),
    ("Regulatory Strategy", ("meeting", "advice"), "Draft the briefing document and question list for the agency interaction, and confirm the meeting type and timeline."),
    ("Regulatory Strategy", ("prevalence",), "Prepare the prevalence estimate with cited sources and a documented basis for every assumption."),
    ("Regulatory Strategy", ("exclusivity",), "Record the exclusivity basis and expiry date in the programme plan so launch timing is not blocked."),
    ("Clinical", ("confirmatory",), "Define the confirmatory trial, its milestones and the postmarketing commitment plan."),
    ("Clinical", ("safety database", "safety exposure"), "Agree the safety database size and exposure duration with the review division before the pivotal trial."),
    ("Clinical", ("adaptive", "bayesian", "enrolment"), "Document how the small-trial design controls type I error and supports interpretability."),
    ("Regulatory Strategy", ("accelerated", "breakthrough", "fast track", "priority review"), "Map the programme to each expedited pathway and record the supporting evidence and request timing."),
    ("Regulatory Strategy", ("labeling",), "Draft the target label sections that depend on the evidence being generated, and flag unresolved claims."),
)

_CHECKBOX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\[[ xX]\]\s+")
_NUMBERED_HEADING_RE = re.compile(r"^(?:#{1,6}\s+)?(?:\d{1,2}(?:\.\d{1,2}){0,3}[.)]?|[IVX]{1,4}[.)])\s+\S")
_OBLIGATION_RE = re.compile(
    r"\b(must|shall|should|is required|are required|required to|requires|need to|"
    r"submit|provide|demonstrate|include|ensure|recommend)\b",
    re.IGNORECASE,
)
_STRONG_OBLIGATION_RE = re.compile(
    r"\b(must|shall|is required|are required|required to|required|requires?)\b", re.IGNORECASE
)
_EXCLUSION_RE = re.compile(
    r"\b(does not address|do not address|not addressed|out of scope|outside the scope|not cover|does not cover|does not apply)\b",
    re.IGNORECASE,
)
_PREAMBLE_RE = re.compile(
    r"\b(this document is|this summary is|this guidance is|it paraphrases|written for demonstration|"
    r"demonstration purposes|no proprietary|not regulatory advice|for demonstration)\b",
    re.IGNORECASE,
)
_SKIP_HEADING_RE = re.compile(
    r"^(note|disclaimer|about this|table of contents|contents|revision history|version history)\b",
    re.IGNORECASE,
)
_TERM_CACHE: Dict[str, re.Pattern] = {}
_HEDGE_RE = re.compile(
    r"\b(may|might|as appropriate|as applicable|case[- ]by[- ]case|if applicable|"
    r"consider|consideration|flexib\w*|generally|typically|at the discretion|"
    r"to be determined|not specified|unclear|no guidance|not addressed)\b",
    re.IGNORECASE,
)
_DEADLINE_RE = re.compile(
    r"(within\s+\d{1,3}\s+(?:calendar\s+|business\s+)?(?:days?|weeks?|months?)"
    r"|at least\s+\d{1,3}\s+(?:calendar\s+)?days?\s+before"
    r"|\d{1,3}\s+days?\s+(?:prior to|before))",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
_WS_RE = re.compile(r"[ \t\u00a0]+")


# --------------------------------------------------------------------------- #
# Text utilities
# --------------------------------------------------------------------------- #
def clean_text(text: str) -> str:
    """Normalise line endings and collapse trailing whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS_RE.sub(" ", line).rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'./-]*", text))


def split_sentences(text: str) -> List[str]:
    """Split prose into sentences without a heavy NLP dependency."""
    flat = re.sub(r"\s*\n\s*", " ", _CHECKBOX_RE.sub("", text)).strip()
    if not flat:
        return []
    parts = _SENTENCE_SPLIT_RE.split(flat)
    return [part.strip() for part in parts if len(part.strip()) > 1]


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if stripped.startswith("#"):
        return True
    if _NUMBERED_HEADING_RE.match(stripped) and not stripped.endswith((".", ",", ";")):
        return True
    if stripped.endswith((".", ",", ";", ":")) and not stripped.isupper():
        return False
    words = stripped.split()
    if len(words) > 12:
        return False
    if stripped.isupper() and len(words) >= 1:
        return True
    # Title Case line without a terminal period, e.g. "Expedited Programs for Serious Conditions"
    capitalised = sum(1 for w in words if w[:1].isupper() or w[:1].isdigit())
    return len(words) >= 2 and capitalised >= max(2, int(len(words) * 0.6))


def split_sections(text: str) -> List[Dict[str, str]]:
    """Return ``[{"heading": ..., "text": ...}, ...]`` preserving document order."""
    sections: List[Dict[str, str]] = []
    heading = "Document"
    body: List[str] = []

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if _is_heading(line):
            if body:
                sections.append({"heading": heading, "text": " ".join(body)})
                body = []
            heading = re.sub(r"^#{1,6}\s*", "", line).rstrip(":").strip()
        else:
            body.append(line)
    if body:
        sections.append({"heading": heading, "text": " ".join(body)})
    return sections or [{"heading": "Document", "text": " ".join(text.split())}]


def chunk_text(text: str, max_chars: int = 6000, overlap_chars: int = 400) -> List[str]:
    """Split text into overlapping chunks that fit a prompt budget.

    Overlap is taken from the tail of the previous chunk on a word boundary so a
    requirement that straddles the split is still visible to the model.
    """
    if max_chars < 500:
        raise ValueError("max_chars must be at least 500")
    text = clean_text(text)
    if not text:
        return []

    paragraphs: List[str] = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:#{1,6}\s|\d{1,2}[.)]\s))", text):
        block = " ".join(block.split())
        if not block:
            continue
        while len(block) > max_chars:
            cut = block.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            paragraphs.append(block[:cut].strip())
            block = block[cut:].strip()
        if block:
            paragraphs.append(block)

    chunks: List[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        tail = ""
        if overlap_chars > 0 and current and len(current) > overlap_chars:
            tail = current[-overlap_chars:]
            space = tail.find(" ")
            tail = tail[space + 1 :].strip() if space != -1 else tail.strip()
        current = f"{tail}\n\n{paragraph}".strip() if tail else paragraph
        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            current = current[max_chars:].strip()
    if current:
        chunks.append(current)
    return chunks


def _clip(text: str, limit: int = 240) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return (text[: cut if cut > limit // 2 else limit]).rstrip(" ,;:-") + "…"


def _normalise_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


# --------------------------------------------------------------------------- #
# Heuristic detection
# --------------------------------------------------------------------------- #
def _term_regex(term: str) -> re.Pattern:
    """Compile a word-start pattern for a lexicon term, cached by term."""
    pattern = _TERM_CACHE.get(term)
    if pattern is None:
        pattern = re.compile(r"\b" + re.escape(term.strip()), re.IGNORECASE)
        _TERM_CACHE[term] = pattern
    return pattern


def score_domains(text: str) -> Dict[str, int]:
    """Count lexicon hits per domain.

    Matching is anchored at a word start so that ``clinical`` does not fire on
    ``nonclinical`` and ``rmat`` does not fire on ``information``.
    """
    scores: Dict[str, int] = {}
    for domain, terms in DOMAIN_LEXICON.items():
        scores[domain] = sum(len(_term_regex(term).findall(text)) for term in terms)
    return scores


def primary_domain(text: str, default: str = "Regulatory Strategy") -> str:
    scores = score_domains(text)
    best = max(scores, key=lambda d: scores[d])
    return best if scores.get(best, 0) > 0 else default


def _detect_grouped(text: str, patterns: Mapping[str, Sequence[str]], limit: int = 6) -> List[str]:
    """Rank label hits by frequency, ignoring sentences that exclude the topic.

    A guideline often says what it does *not* cover ("this guidance does not
    address medical devices"); those sentences must not count as scope.
    """
    counts: Dict[str, int] = {label: 0 for label in patterns}
    sentences = split_sentences(text) or ([text] if text.strip() else [])
    for sentence in sentences:
        if _EXCLUSION_RE.search(sentence):
            continue
        for label, terms in patterns.items():
            if any(_term_regex(term).search(sentence) for term in terms):
                counts[label] += 1
    found = [(hits, label) for label, hits in counts.items() if hits]
    found.sort(key=lambda item: (-item[0], item[1]))
    return [label for _, label in found[:limit]]


def _detect_deadlines(text: str, limit: int = 6) -> List[str]:
    seen: List[str] = []
    for match in _DEADLINE_RE.finditer(text):
        value = " ".join(match.group(0).split())
        if value.lower() not in {item.lower() for item in seen}:
            seen.append(value)
        if len(seen) >= limit:
            break
    return seen


def _detect_effective_dates(text: str) -> List[str]:
    dates: List[str] = []
    for match in re.finditer(
        r"(?:effective|issued|published|revised|updated)(?:\s+(?:date|as of))?\s*[:\-]?\s*"
        r"((?:January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})",
        text,
        re.IGNORECASE,
    ):
        value = " ".join(match.group(0).split())
        if value not in dates:
            dates.append(value)
    return dates[:4]


def _title_from(text: str, source: str) -> str:
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and _is_heading(stripped):
            title = re.sub(r"^#{1,6}\s*", "", stripped).rstrip(":").strip()
            if title and title.lower() not in {"document", "contents"}:
                return _clip(title, 90)
    base = source.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return base or "Untitled guideline"


# --------------------------------------------------------------------------- #
# Heuristic analysis
# --------------------------------------------------------------------------- #
def _extract_requirements(sections: Sequence[Mapping[str, str]], limit: int = 40) -> List[Dict[str, Any]]:
    requirements: List[Dict[str, Any]] = []
    seen: set = set()
    for section in sections:
        heading = section["heading"]
        if _SKIP_HEADING_RE.match(heading):
            continue
        heading_domain = primary_domain(heading, default="")
        for sentence in split_sentences(section["text"]):
            if len(sentence) < 30 or not _OBLIGATION_RE.search(sentence):
                continue
            if sentence.startswith(("Table ", "Figure ", "Page ")) or _PREAMBLE_RE.search(sentence):
                continue
            key = _normalise_key(sentence)[:120]
            if key in seen:
                continue
            seen.add(key)
            domain = primary_domain(sentence, default=heading_domain or "Regulatory Strategy")
            if _STRONG_OBLIGATION_RE.search(sentence):
                priority = "high"
            elif re.search(r"\bshould\b|\brecommend", sentence, re.IGNORECASE):
                priority = "medium"
            else:
                priority = "low"
            requirements.append(
                {
                    "id": "",
                    "domain": domain,
                    "requirement": _clip(sentence, 260),
                    # The requirement text *is* the quote here, so evidence stays empty
                    # until a model paraphrase needs support.
                    "evidence": "",
                    "priority": priority,
                    "section": _clip(heading, 80),
                    "source": "heuristic",
                }
            )
            if len(requirements) >= limit:
                return requirements
    return requirements


def _hedge_explanation(hedge: str) -> str:
    """Turn a hedging token into a specific reason why the passage matters."""
    hedge = hedge.lower()
    if hedge in {"may", "might"}:
        return "Permissive language: the agency keeps discretion, so the planned approach may not be accepted as written."
    if hedge in {"generally", "typically"}:
        return "A default rather than a rule; expect case-specific expectations that the document does not fix."
    if hedge in {"not specified", "unclear", "no guidance", "not addressed", "to be determined"}:
        return "A genuine information gap: the document does not set an expectation, so it has to be closed with the agency."
    if hedge in {"consider", "consideration", "recommend"}:
        return "Advisory language: useful signal, but not a binding requirement, so it needs a documented decision."
    return "The trigger conditions are undefined in the text, so the expectation depends on the programme and the reviewer."


def _extract_risks(
    sections: Sequence[Mapping[str, str]],
    requirements: Sequence[Mapping[str, Any]],
    limit: int = 12,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen: set = set()

    for section in sections:
        heading = section["heading"]
        if _SKIP_HEADING_RE.match(heading):
            continue
        for sentence in split_sentences(section["text"]):
            if len(sentence) < 30:
                continue
            hedges = _HEDGE_RE.findall(sentence)
            if not hedges:
                continue
            key = _normalise_key(sentence)[:120]
            if key in seen:
                continue
            seen.add(key)
            hard_gap = re.search(
                r"not specified|unclear|no guidance|not addressed|to be determined", sentence, re.IGNORECASE
            )
            severity = "high" if hard_gap or len(hedges) >= 3 else "medium"
            hedge = hedges[0].lower()
            candidates.append(
                {
                    "id": "",
                    "risk": _clip(f"“{hedge}” qualifier in “{heading}” — “{_clip(sentence, 90)}”", 220),
                    "why": _hedge_explanation(hedge),
                    "evidence": _clip(sentence, 200),
                    "severity": severity,
                    "section": _clip(heading, 80),
                    "source": "heuristic",
                }
            )

    candidates.sort(key=lambda item: PRIORITIES.index(item["severity"]))
    risks = candidates[: max(0, limit - len(DOMAINS))]

    covered = {item["domain"] for item in requirements}
    for domain in DOMAINS:
        if domain not in covered:
            risks.append(
                {
                    "id": "",
                    "risk": f"No explicit {domain} obligations surfaced in this excerpt",
                    "why": (
                        "Either the excerpt is scoped away from this area or the requirement is "
                        "implicit; confirm coverage before planning the module."
                    ),
                    "evidence": "",
                    "severity": "medium",
                    "source": "heuristic",
                }
            )
    return risks[:limit]


def _checklist_from_requirements(requirements: Sequence[Mapping[str, Any]], limit: int = 15) -> List[Dict[str, Any]]:
    """Turn requirements into assignable actions.

    Requirements that hit a domain-specific action rule produce a concrete task;
    the rest fall back to a generic "confirm and file the evidence" item. Generic
    items are capped so a report is not filled with placeholders.
    """
    matched: List[Dict[str, Any]] = []
    generic: List[Dict[str, Any]] = []
    seen: set = set()

    def add(bucket: List[Dict[str, Any]], domain: str, action: str, requirement: Mapping[str, Any]) -> None:
        key = _normalise_key(action)
        if key in seen:
            return
        seen.add(key)
        bucket.append(
            {
                "id": "",
                "domain": domain,
                "item": action,
                "evidence": _clip(requirement.get("evidence") or requirement.get("requirement", ""), 160),
                "owner_role": OWNER_BY_DOMAIN[domain],
                "status": "open",
                "source": "heuristic",
            }
        )

    for requirement in requirements:
        domain = requirement["domain"]
        text = requirement["requirement"]
        lowered = text.lower()
        for rule_domain, keywords, template in ACTION_RULES:
            if rule_domain == domain and any(keyword in lowered for keyword in keywords):
                add(matched, domain, template, requirement)
                break
        else:
            add(
                generic,
                domain,
                f"Confirm compliance and file the evidence: {_clip(text, 140)}",
                requirement,
            )

    max_generic = max(0, min(4, limit - len(matched)))
    return (matched + generic[:max_generic])[:limit]


def _questions_from(risks: Sequence[Mapping[str, Any]], requirements: Sequence[Mapping[str, Any]], agency: str) -> List[Dict[str, Any]]:
    forum = MEETING_FORUM.get(agency, "a pre-submission meeting")
    questions: List[Dict[str, Any]] = []
    seen: set = set()

    def add(question: str, rationale: str) -> None:
        key = _normalise_key(question)
        if key in seen:
            return
        seen.add(key)
        questions.append(
            {
                "id": "",
                "audience": agency,
                "question": question,
                "rationale": rationale,
                "forum": forum,
                "source": "heuristic",
            }
        )

    high_risks = [risk for risk in risks if risk["severity"] == "high"]
    for risk in high_risks[:3]:
        snippet = _clip(risk.get("evidence") or risk["risk"], 150)
        add(
            f"How should we interpret “{snippet}” for our programme, and what evidence "
            f"would the agency expect to see in the submission?",
            "Turns the most consequential ambiguity into a documented agency position.",
        )

    covered = {item["domain"] for item in requirements}
    for domain in DOMAINS:
        if domain not in covered:
            add(
                f"This document does not state {domain} expectations explicitly. Does the "
                f"agency expect a {domain} package at this stage, and in what format?",
                "Closes a coverage gap before module authoring starts.",
            )

    if requirements:
        top = sorted(requirements, key=lambda item: PRIORITIES.index(item["priority"]))[0]
        add(
            f"Does the agency agree that the following obligation is satisfied by our planned "
            f"approach: “{_clip(top['requirement'], 140)}”?",
            "Confirms the highest-priority requirement before the team invests in the package.",
        )

    add(
        "What are the agency's expectations for the briefing package and the timeline for "
        f"{forum}?",
        "Secures the interaction slot and avoids a rejected briefing document.",
    )
    return questions[:8]


def analyze_heuristic(
    text: str,
    *,
    agency: str = "FDA",
    source: str = "<text>",
    max_chars: int = 6000,
    max_chunks: int = 8,
) -> Dict[str, Any]:
    """Build the full analysis structure without any network call."""
    cleaned = clean_text(text)
    sections = split_sections(cleaned)
    chunks = chunk_text(cleaned, max_chars=max_chars)[:max_chunks]
    requirements = _extract_requirements(sections)
    # Group by domain for stable, readable IDs (R1..Rn run in domain order).
    requirements.sort(key=lambda item: DOMAINS.index(item["domain"]))
    risks = _extract_risks(sections, requirements)
    checklist = _checklist_from_requirements(requirements)
    questions = _questions_from(risks, requirements, agency)

    agencies = _detect_grouped(cleaned, AGENCY_PATTERNS)
    if agency and agency not in agencies:
        agencies = [agency] + agencies

    domain_counts: Dict[str, int] = {domain: 0 for domain in DOMAINS}
    for item in requirements:
        domain_counts[item["domain"]] += 1

    high_risks = sum(1 for risk in risks if risk["severity"] == "high")

    covered = [domain for domain in DOMAINS if domain_counts[domain]]
    scope_line = ", ".join(covered) if covered else "no single domain"
    pathways = _detect_grouped(cleaned, PATHWAY_PATTERNS, limit=5)
    summary = (
        f"This {word_count(cleaned)}-word excerpt of a public regulatory document is reviewed in "
        f"an {agency} context. It names {', '.join(agencies[:3]) or 'no agency explicitly'} and "
        f"states {len(requirements)} obligation-bearing statements, concentrated in {scope_line}. "
        f"Named pathways or procedures: {', '.join(pathways) or 'none explicitly'}. "
        f"{len(risks)} risk or ambiguity flags were raised, of which "
        f"{high_risks} {'is' if high_risks == 1 else 'are'} high severity."
    )

    _renumber(requirements, "R")
    _renumber(checklist, "C")
    _renumber(risks, "K")
    _renumber(questions, "Q")

    return {
        "schema_version": "1.0",
        "document": {
            "title": _title_from(cleaned, source),
            "source": source,
            "agency_context": agency,
            "words": word_count(cleaned),
            "characters": len(cleaned),
            "chunks": len(chunks),
            "sections": len(sections),
        },
        "scope": {
            "agencies": agencies,
            "product_types": _detect_grouped(cleaned, PRODUCT_PATTERNS, limit=6),
            "pathways": pathways,
            "deadlines": _detect_deadlines(cleaned),
            "effective_dates": _detect_effective_dates(cleaned),
        },
        "summary": summary,
        "domain_counts": domain_counts,
        "requirements": requirements,
        "checklist": checklist,
        "risks": risks,
        "questions": questions,
        "meta": {
            "engine": "heuristic",
            "model": None,
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "chunks_analyzed": len(chunks),
            "chunk_chars": max_chars,
            "usage": {},
            "warnings": [],
        },
    }


# --------------------------------------------------------------------------- #
# Model enrichment
# --------------------------------------------------------------------------- #
def _pick_domain(value: Any, fallback: str = "Regulatory Strategy") -> str:
    text = str(value or "").strip()
    for domain in DOMAINS:
        if text.lower() == domain.lower():
            return domain
    if text:
        guess = primary_domain(text, default="")
        if guess:
            return guess
    return fallback


def _pick_priority(value: Any, default: str = "medium") -> str:
    text = str(value or "").strip().lower()
    return text if text in PRIORITIES else default


def _next_id(prefix: str, index: int) -> str:
    return f"{prefix}{index}"


def _renumber(items: List[Dict[str, Any]], prefix: str) -> None:
    for index, item in enumerate(items, start=1):
        item["id"] = _next_id(prefix, index)


def _merge_items(
    base: List[Dict[str, Any]],
    extra: Iterable[Mapping[str, Any]],
    *,
    text_field: str,
    limit: int,
) -> List[Dict[str, Any]]:
    """Append model items that duplicate neither an existing item nor each other."""
    seen = {_normalise_key(item.get(text_field, ""))[:120] for item in base}
    merged = list(base)
    for item in extra:
        if len(merged) >= limit:
            break
        key = _normalise_key(item.get(text_field, ""))[:120]
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(dict(item))
    return merged


def _coerce_requirements(raw: Any, source: str = "grok") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return items
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        requirement = _clip(entry.get("requirement") or entry.get("item") or "", 260)
        if len(requirement) < 12:
            continue
        items.append(
            {
                "id": "",
                "domain": _pick_domain(entry.get("domain")),
                "requirement": requirement,
                "evidence": _clip(entry.get("evidence") or "", 200),
                "priority": _pick_priority(entry.get("priority")),
                "section": _clip(entry.get("section") or "", 80),
                "source": source,
            }
        )
    return items


def _coerce_risks(raw: Any, source: str = "grok") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return items
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        risk = _clip(entry.get("risk") or "", 220)
        if len(risk) < 10:
            continue
        items.append(
            {
                "id": "",
                "risk": risk,
                "why": _clip(entry.get("why") or "", 200),
                "evidence": _clip(entry.get("evidence") or "", 200),
                "severity": _pick_priority(entry.get("severity")),
                "source": source,
            }
        )
    return items


def _coerce_checklist(raw: Any, source: str = "grok") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return items
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        item = _clip(entry.get("item") or entry.get("action") or "", 240)
        if len(item) < 10:
            continue
        domain = _pick_domain(entry.get("domain"))
        items.append(
            {
                "id": "",
                "domain": domain,
                "item": item,
                "evidence": _clip(entry.get("evidence_needed") or entry.get("evidence") or "", 200),
                "owner_role": _clip(entry.get("owner_role") or OWNER_BY_DOMAIN[domain], 60),
                "status": "open",
                "source": source,
            }
        )
    return items


def _coerce_questions(raw: Any, agency: str, source: str = "grok") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return items
    forum = MEETING_FORUM.get(agency, "a pre-submission meeting")
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        question = _clip(entry.get("question") or "", 320)
        if len(question) < 15:
            continue
        items.append(
            {
                "id": "",
                "audience": _clip(entry.get("audience") or agency, 40),
                "question": question,
                "rationale": _clip(entry.get("rationale") or "", 220),
                "forum": forum,
                "source": source,
            }
        )
    return items


@dataclass
class Analyzer:
    """Runs heuristic analysis and, when available, Grok enrichment."""

    agency: str = "FDA"
    client: Optional[XaiClient] = None
    max_chars: int = 6000
    max_chunks: int = 8
    temperature: float = 0.2
    use_model: bool = True
    on_event: Optional[Any] = field(default=None, repr=False)

    def _emit(self, message: str) -> None:
        if callable(self.on_event):
            self.on_event(message)

    @property
    def model_available(self) -> bool:
        return bool(self.use_model and self.client is not None and self.client.available)

    def analyze(self, text: str, *, source: str = "<text>") -> Dict[str, Any]:
        analysis = analyze_heuristic(
            text,
            agency=self.agency,
            source=source,
            max_chars=self.max_chars,
            max_chunks=self.max_chunks,
        )
        if not self.model_available:
            if self.use_model and self.client is None:
                analysis["meta"]["warnings"].append(
                    "Offline heuristic engine used: no XAI_API_KEY / client configured."
                )
            return analysis

        assert self.client is not None
        warnings: List[str] = analysis["meta"]["warnings"]
        chunks = chunk_text(text, max_chars=self.max_chars)[: self.max_chunks]
        model_name = self.client.model
        total_usage: Dict[str, int] = {}

        def add_usage(usage: Mapping[str, Any]) -> None:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, (int, float)):
                    total_usage[key] = int(total_usage.get(key, 0)) + int(value)

        extracted_requirements: List[Dict[str, Any]] = []
        extracted_risks: List[Dict[str, Any]] = []
        succeeded = 0

        for index, chunk in enumerate(chunks, start=1):
            self._emit(f"Grok extraction: chunk {index}/{len(chunks)}")
            messages = chunk_messages(
                chunk,
                agency=self.agency,
                index=index,
                total=len(chunks),
                section_hint=_first_heading(chunk),
            )
            try:
                payload, usage = self.client.chat_json(messages, temperature=self.temperature, max_tokens=2000)
            except XaiError as exc:
                warnings.append(f"Chunk {index}/{len(chunks)} failed: {exc}")
                continue
            succeeded += 1
            add_usage(usage)
            extracted_requirements.extend(_coerce_requirements(payload.get("requirements")))
            extracted_risks.extend(_coerce_risks(payload.get("risks")))

        if not succeeded:
            warnings.append("All Grok extraction calls failed; report is heuristic-only.")
            return analysis

        requirements = _merge_items(
            analysis["requirements"], extracted_requirements, text_field="requirement", limit=60
        )
        risks = _merge_items(analysis["risks"], extracted_risks, text_field="risk", limit=20)

        heuristic_summary = analysis["summary"]
        self._emit("Grok synthesis: summary, checklist, questions")
        try:
            payload, usage = self.client.chat_json(
                synthesis_messages(
                    agency=self.agency,
                    title=analysis["document"]["title"],
                    scope=analysis["scope"],
                    extraction={"requirements": requirements, "risks": risks},
                    heuristic_summary=heuristic_summary,
                ),
                temperature=self.temperature,
                max_tokens=3000,
            )
            add_usage(usage)
            summary = str(payload.get("summary") or "").strip()
            if len(summary) >= 60:
                analysis["summary"] = summary
            checklist = _coerce_checklist(payload.get("checklist"))
            questions = _coerce_questions(payload.get("questions"), self.agency)
            risks = _merge_items(risks, _coerce_risks(payload.get("risks")), text_field="risk", limit=20)
            if checklist:
                analysis["checklist"] = _merge_items(
                    checklist,
                    analysis["checklist"],
                    text_field="item",
                    limit=16,
                )
            if questions:
                analysis["questions"] = _merge_items(
                    questions,
                    analysis["questions"],
                    text_field="question",
                    limit=10,
                )
        except XaiError as exc:
            warnings.append(f"Synthesis call failed: {exc}")

        analysis["requirements"] = requirements
        analysis["risks"] = risks
        analysis["requirements"].sort(key=lambda item: DOMAINS.index(item["domain"]))
        for domain in DOMAINS:
            analysis["domain_counts"][domain] = sum(1 for item in requirements if item["domain"] == domain)

        _renumber(analysis["requirements"], "R")
        _renumber(analysis["checklist"], "C")
        _renumber(analysis["risks"], "K")
        _renumber(analysis["questions"], "Q")

        analysis["meta"].update(
            {
                "engine": "grok",
                "model": model_name,
                "chunks_analyzed": succeeded,
                "usage": total_usage,
            }
        )
        return analysis


def _first_heading(chunk: str) -> str:
    for line in chunk.split("\n"):
        if line.strip() and _is_heading(line.strip()):
            return _clip(re.sub(r"^#{1,6}\s*", "", line.strip()).rstrip(":"), 80)
    return ""


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(analysis: Mapping[str, Any]) -> str:
    """Render an analysis as a human-readable Markdown report."""
    document = analysis.get("document", {})
    scope = analysis.get("scope", {})
    meta = analysis.get("meta", {})
    engine = meta.get("engine", "heuristic")
    engine_label = f"Grok `{meta.get('model')}`" if engine == "grok" and meta.get("model") else "heuristic (offline)"

    lines: List[str] = []
    lines.append(f"# Regulatory analysis — {document.get('title', 'Untitled')}")
    lines.append("")
    lines.append(
        f"**Agency context:** {document.get('agency_context', 'FDA')}  |  "
        f"**Engine:** {engine_label}  |  **Words:** {document.get('words', 0)}  |  "
        f"**Chunks:** {meta.get('chunks_analyzed', document.get('chunks', 0))}"
    )
    lines.append("")
    lines.append(f"**Source:** `{document.get('source', '<text>')}`  ")
    lines.append(f"**Generated:** {meta.get('generated_at', '')}")
    lines.append("")

    lines.append("## 1. Executive summary")
    lines.append("")
    lines.append(analysis.get("summary", "").strip() or "_No summary produced._")
    lines.append("")

    lines.append("## 2. Scope detected in the document")
    lines.append("")
    lines.append("| Dimension | Values |")
    lines.append("| --- | --- |")
    for key, label in (
        ("agencies", "Agencies"),
        ("product_types", "Product types"),
        ("pathways", "Pathways / procedures"),
        ("deadlines", "Stated timelines"),
        ("effective_dates", "Dates"),
    ):
        values = scope.get(key) or []
        rendered = ", ".join(_md_cell(value) for value in values) if values else "— none detected —"
        lines.append(f"| {label} | {rendered} |")
    lines.append("")

    lines.append("## 3. Requirements by domain")
    lines.append("")
    requirements = analysis.get("requirements", [])
    if not requirements:
        lines.append("_No obligation-bearing statements were detected._")
        lines.append("")
    else:
        for domain in DOMAINS:
            domain_items = [item for item in requirements if item.get("domain") == domain]
            if not domain_items:
                continue
            lines.append(f"### {domain}")
            lines.append("")
            for item in domain_items:
                evidence = f" — _“{_clip(item['evidence'], 160)}”_" if item.get("evidence") else ""
                section = f" _§ {item['section']}_" if item.get("section") else ""
                lines.append(
                    f"- **{item.get('id', '')}** `{item.get('priority', 'medium')}` "
                    f"{item.get('requirement', '')}{section}{evidence}"
                )
            lines.append("")

    lines.append("## 4. Submission-readiness checklist")
    lines.append("")
    checklist = analysis.get("checklist", [])
    if not checklist:
        lines.append("_No checklist items generated._")
    else:
        for item in checklist:
            lines.append(
                f"- [ ] **{item.get('id', '')}** `{item.get('domain', '')}` {item.get('item', '')} "
                f"— owner: {item.get('owner_role', 'RA lead')}, evidence: "
                f"{item.get('evidence') or 'to be identified'}"
            )
    lines.append("")

    lines.append("## 5. Risk and ambiguity flags")
    lines.append("")
    risks = analysis.get("risks", [])
    if not risks:
        lines.append("_No ambiguity flags raised._")
    else:
        lines.append("| ID | Severity | Risk | Why it matters | Evidence |")
        lines.append("| --- | --- | --- | --- | --- |")
        for risk in risks:
            lines.append(
                f"| {risk.get('id', '')} | {risk.get('severity', 'medium')} | "
                f"{_md_cell(risk.get('risk', ''))} | {_md_cell(risk.get('why', ''))} | "
                f"{_md_cell(_clip(risk.get('evidence', ''), 120))} |"
            )
    lines.append("")

    lines.append("## 6. Draft questions for the agency")
    lines.append("")
    questions = analysis.get("questions", [])
    if not questions:
        lines.append("_No questions drafted._")
    else:
        for question in questions:
            rationale = f" — {question['rationale']}" if question.get("rationale") else ""
            lines.append(
                f"- **{question.get('id', '')}** ({question.get('audience', '')}) "
                f"{question.get('question', '')}{rationale}"
            )
    lines.append("")

    lines.append("## 7. Method and limits")
    lines.append("")
    lines.append(
        "This report was generated by `reg-intel-grok`. The heuristic layer detects obligations "
        "from modal verbs and numbered sections; it is fast and reproducible but does not "
        "understand regulatory intent. Model enrichment quotes the source and is instructed not "
        "to invent citations, but every item must still be verified by a qualified RA "
        "professional before it is used in a submission or an agency interaction."
    )
    warnings = meta.get("warnings") or []
    if warnings:
        lines.append("")
        lines.append("**Run warnings**")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)


def render_json(analysis: Mapping[str, Any]) -> str:
    """Render an analysis as stable, indented JSON."""
    return json.dumps(analysis, ensure_ascii=False, indent=2)


def render(analysis: Mapping[str, Any], fmt: str = "md") -> str:
    if fmt == "json":
        return render_json(analysis)
    if fmt in ("md", "markdown"):
        return render_markdown(analysis)
    raise ValueError(f"unsupported format: {fmt}")
