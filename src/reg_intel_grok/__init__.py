"""reg-intel-grok — regulatory guideline analyzer for FDA / EMA / MFDS / ICH.

The package turns a public regulatory guideline or briefing document into a
structured, schema-stable analysis:

* what the document covers (agency, product types, pathways, deadlines),
* the obligations it states, grouped into CMC / Nonclinical / Clinical /
  Regulatory Strategy,
* a submission-readiness checklist,
* risk and ambiguity flags, and
* draft questions for a scientific-advice or pre-submission meeting.

Analysis is deterministic by default (no network, no key). With
``XAI_API_KEY`` set, xAI Grok models enrich the same structure.
"""

from .analyzer import DOMAINS, Analyzer, analyze_heuristic, render_json, render_markdown
from .client import XaiClient, XaiError, extract_json

__version__ = "0.1.0"

__all__ = [
    "DOMAINS",
    "Analyzer",
    "analyze_heuristic",
    "render_json",
    "render_markdown",
    "XaiClient",
    "XaiError",
    "extract_json",
    "__version__",
]
