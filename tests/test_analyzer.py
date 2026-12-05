"""Unit tests for the analysis engine and renderers (no network)."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reg_intel_grok.analyzer import (  # noqa: E402
    DOMAINS,
    Analyzer,
    analyze_heuristic,
    chunk_text,
    primary_domain,
    render_json,
    render_markdown,
    score_domains,
    split_sections,
    split_sentences,
)
from reg_intel_grok.client import XaiError  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = REPO_ROOT / "examples" / "fda_rare_disease_excerpt.txt"

SHORT_TEXT = """1. Scope

This guidance applies to sponsors of investigational products for serious conditions.

2. Quality Expectations

The sponsor must provide a stability protocol that covers the proposed shelf life, and should justify each acceptance criterion.
The impurity control strategy should follow the applicable ICH quality guideline.
The size of the safety database is not specified and is determined case by case.
"""


class ChunkingTests(unittest.TestCase):
    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text(""), [])

    def test_chunks_respect_size_limit(self):
        text = "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(20))
        chunks = chunk_text(text, max_chars=1200, overlap_chars=100)
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 1200)

    def test_overlap_carries_context(self):
        first = "alpha " * 100
        second = "beta " * 100
        chunks = chunk_text(first + "\n\n" + second, max_chars=700, overlap_chars=120)
        self.assertEqual(len(chunks), 2)
        self.assertIn("alpha", chunks[1])

    def test_long_paragraph_is_split(self):
        text = "word " * 3000
        chunks = chunk_text(text, max_chars=1000)
        self.assertTrue(all(len(chunk) <= 1000 for chunk in chunks))

    def test_rejects_tiny_budget(self):
        with self.assertRaises(ValueError):
            chunk_text("text", max_chars=100)


class TextTests(unittest.TestCase):
    def test_sentence_split_keeps_abbreviations_neutral(self):
        sentences = split_sentences("The sponsor must file. The agency may respond within 90 days.")
        self.assertEqual(len(sentences), 2)

    def test_sections_detected_from_numbered_headings(self):
        sections = split_sections(SHORT_TEXT)
        headings = [section["heading"] for section in sections]
        self.assertTrue(any("Quality Expectations" in heading for heading in headings))
        self.assertTrue(any("Scope" in heading for heading in headings))

    def test_word_boundaries_prevent_false_domain_hits(self):
        scores = score_domains("This section is full of information about formatting.")
        self.assertEqual(scores["Nonclinical"] + scores["Clinical"] + scores["CMC"], 0)

    def test_nonclinical_is_not_counted_as_clinical(self):
        scores = score_domains("Nonclinical toxicology studies are required.")
        self.assertGreater(scores["Nonclinical"], 0)
        self.assertEqual(scores["Clinical"], 0)

    def test_primary_domain_uses_lexicon(self):
        self.assertEqual(primary_domain("The stability protocol and batch records must be retained."), "CMC")


class HeuristicAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analysis = analyze_heuristic(SHORT_TEXT, agency="FDA", source="sample.txt")

    def test_schema_keys_present(self):
        for key in (
            "schema_version",
            "document",
            "scope",
            "summary",
            "requirements",
            "checklist",
            "risks",
            "questions",
            "meta",
        ):
            self.assertIn(key, self.analysis)

    def test_requirements_are_detected_and_labelled(self):
        requirements = self.analysis["requirements"]
        self.assertGreaterEqual(len(requirements), 2)
        for item in requirements:
            self.assertIn(item["domain"], DOMAINS)
            self.assertTrue(item["id"].startswith("R"))
            self.assertIn(item["priority"], ("high", "medium", "low"))

    def test_ids_are_unique(self):
        ids = [item["id"] for item in self.analysis["requirements"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_high_priority_for_must(self):
        text = "1. Scope\n\nThe sponsor must submit a stability protocol with the application.\n"
        analysis = analyze_heuristic(text)
        self.assertTrue(any(item["priority"] == "high" for item in analysis["requirements"]))

    def test_risk_flags_capture_information_gap(self):
        risks = self.analysis["risks"]
        self.assertTrue(any(risk["severity"] == "high" for risk in risks))
        self.assertTrue(any("not specified" in (risk.get("evidence") or "").lower() for risk in risks))

    def test_questions_use_agency_context(self):
        analysis = analyze_heuristic(SHORT_TEXT, agency="EMA")
        self.assertTrue(analysis["questions"])
        self.assertEqual(analysis["questions"][0]["audience"], "EMA")
        self.assertIn("Scientific Advice", analysis["questions"][0]["forum"])

    def test_preamble_sentences_are_not_requirements(self):
        text = (
            "1. Note\n\nThis document is an original summary written for demonstration purposes "
            "and paraphrases public material, which the sponsor must not rely on.\n"
        )
        analysis = analyze_heuristic(text)
        self.assertEqual(analysis["requirements"], [])

    def test_offline_meta_has_warning(self):
        self.assertEqual(self.analysis["meta"]["engine"], "heuristic")
        # analyze_heuristic is explicitly offline; Analyzer records why it stayed offline.
        offline = Analyzer(agency="FDA").analyze(SHORT_TEXT, source="sample.txt")
        self.assertTrue(any("XAI_API_KEY" in warning for warning in offline["meta"]["warnings"]))

    def test_scope_ignores_excluded_topics(self):
        text = (
            "1. Scope\n\nThis guidance does not address medical devices or veterinary products.\n\n"
            "2. Content\n\nThe product is an orphan drug for a rare disease.\n"
        )
        analysis = analyze_heuristic(text, agency="FDA")
        self.assertNotIn("Medical device", analysis["scope"]["product_types"])
        self.assertIn("Rare disease / orphan", analysis["scope"]["product_types"])

    def test_example_file_analyzes_cleanly(self):
        analysis = analyze_heuristic(SAMPLE.read_text(encoding="utf-8"), agency="FDA", source=str(SAMPLE))
        self.assertGreater(len(analysis["requirements"]), 10)
        self.assertIn("FDA", analysis["scope"]["agencies"])
        self.assertGreater(len(analysis["checklist"]), 5)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analysis = analyze_heuristic(SHORT_TEXT, agency="FDA", source="sample.txt")

    def test_json_round_trip(self):
        payload = json.loads(render_json(self.analysis))
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertIsInstance(payload["requirements"], list)

    def test_markdown_has_expected_sections(self):
        markdown = render_markdown(self.analysis)
        for heading in (
            "# Regulatory analysis",
            "## 1. Executive summary",
            "## 2. Scope",
            "## 3. Requirements",
            "## 4. Submission-readiness checklist",
            "## 5. Risk and ambiguity flags",
            "## 6. Draft questions",
            "## 7. Method and limits",
        ):
            self.assertIn(heading, markdown)
        self.assertIn("- [ ]", markdown)


class FakeClient:
    """Stands in for XaiClient without touching the network."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []
        self.model = "grok-3-mini"
        self.available = True

    def chat_json(self, messages, temperature=0.2, max_tokens=None):
        self.calls.append(messages)
        index = min(len(self.calls) - 1, len(self.payloads) - 1)
        return self.payloads[index], {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "model": self.model,
        }


class FailingClient:
    model = "grok-3-mini"
    available = True

    def chat_json(self, messages, temperature=0.2, max_tokens=None):
        raise XaiError("simulated outage")


class ModelEnrichmentTests(unittest.TestCase):
    def test_model_output_is_merged_into_schema(self):
        extraction = {
            "requirements": [
                {
                    "domain": "CMC",
                    "requirement": "Provide an extractables and leachables risk assessment for the container closure system.",
                    "evidence": "container closure system",
                    "priority": "high",
                    "section": "Quality Expectations",
                }
            ],
            "risks": [
                {
                    "risk": "Container closure compatibility is not addressed for the proposed presentation.",
                    "why": "A late change would require rework of the CMC module.",
                    "evidence": "container closure",
                    "severity": "high",
                }
            ],
        }
        synthesis = {
            "summary": (
                "The document sets quality expectations for an investigational product and leaves "
                "the safety database size open. Sponsors should prepare a stability protocol and "
                "confirm the container closure package. The main open question is the exposure "
                "needed to support the proposed duration."
            ),
            "checklist": [
                {
                    "domain": "CMC",
                    "item": "Complete the container closure compatibility study for the clinical presentation.",
                    "evidence_needed": "Compatibility report",
                    "owner_role": "CMC lead",
                }
            ],
            "questions": [
                {
                    "audience": "FDA",
                    "question": "Does the agency accept a bracketed stability design for the proposed shelf life?",
                    "rationale": "Avoids a repeat stability study before the IND.",
                }
            ],
            "risks": [],
        }
        client = FakeClient([extraction, synthesis])
        analyzer = Analyzer(agency="FDA", client=client, use_model=True)
        analysis = analyzer.analyze(SHORT_TEXT, source="sample.txt")

        self.assertEqual(analysis["meta"]["engine"], "grok")
        self.assertEqual(analysis["meta"]["model"], "grok-3-mini")
        self.assertEqual(analysis["meta"]["usage"]["total_tokens"], 30)
        self.assertIn("container closure", analysis["summary"].lower())
        self.assertTrue(any("extractables" in item["requirement"] for item in analysis["requirements"]))
        self.assertTrue(any("container closure compatibility" in item["item"] for item in analysis["checklist"]))
        self.assertTrue(any("bracketed stability" in item["question"] for item in analysis["questions"]))
        self.assertEqual(len(client.calls), 2)  # one chunk + one synthesis

    def test_total_outage_falls_back_to_heuristic(self):
        analyzer = Analyzer(agency="FDA", client=FailingClient(), use_model=True)
        analysis = analyzer.analyze(SHORT_TEXT, source="sample.txt")
        self.assertEqual(analysis["meta"]["engine"], "heuristic")
        self.assertTrue(any("failed" in warning.lower() for warning in analysis["meta"]["warnings"]))


if __name__ == "__main__":
    unittest.main()
