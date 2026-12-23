"""Tests for the rule engine, input hardening and Gemini output validation
(offline, deterministic — no network, no API key needed).
Run: python3 -m unittest discover tests
"""
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent import triage_rules, triage, _validate_gemini, load_enquiries  # noqa: E402


class TestTriageRules(unittest.TestCase):
    def test_visa_refusal_is_high_urgency(self):
        card = triage_rules("My Canada student visa was refused. Please help urgently.")
        self.assertEqual(card.category, "visa")
        self.assertEqual(card.urgency, "high")
        self.assertEqual(card.route_to, "Visa team")

    def test_admission_extracts_country_course_intake(self):
        card = triage_rules(
            "I want to apply for MS in Computer Science in the UK "
            "for the September 2027 intake.")
        self.assertEqual(card.category, "admission")
        self.assertEqual(card.extracted.get("country"), "UK")
        self.assertEqual(card.extracted.get("intake"), "September 2027")

    def test_fees_category_and_routing(self):
        card = triage_rules("What are the tuition fees and scholarship options?")
        self.assertEqual(card.category, "fees")
        self.assertEqual(card.route_to, "Finance desk")

    def test_deadline_is_at_least_medium(self):
        card = triage_rules("What is the application deadline for the intake?")
        self.assertEqual(card.category, "deadline")
        self.assertIn(card.urgency, ("medium", "high"))

    def test_draft_reply_always_present(self):
        card = triage_rules("Hello, I have a question.")
        self.assertTrue(card.draft_reply.strip())
        self.assertEqual(card.category, "other")

    def test_no_api_key_uses_rules(self):
        os.environ.pop("GEMINI_API_KEY", None)
        card = triage("I want to study in Canada.")
        self.assertEqual(card.engine, "rules")


class TestHardening(unittest.TestCase):
    def test_deadline_is_tomorrow_natural_phrasing(self):
        card = triage_rules(
            "The application deadline is tomorrow for University of Toronto. "
            "Can I still apply for admission?")
        self.assertEqual(card.urgency, "high")

    def test_long_unbroken_string_does_not_hang(self):
        start = time.time()
        triage_rules("a" * 200_000)
        self.assertLess(time.time() - start, 2.0)

    def test_substring_false_positives(self):
        # "cas" in casual, "fee" in feedback, "pay" in display
        card = triage_rules(
            "In case of casual dress code, please give feedback. "
            "I will pay attention and display my certificates.")
        self.assertNotIn(card.category, ("visa", "fees"))

    def test_spam_gets_no_student_draft(self):
        card = triage_rules("You won a free iPhone! Pay only shipping fee.")
        self.assertEqual(card.category, "other")
        self.assertIn("spam", card.draft_reply.lower())

    def test_ms_title_is_not_a_degree(self):
        card = triage_rules("Ms. Sharma recommended you for MBA admission.")
        self.assertEqual(card.extracted.get("course_interest"), "mba")

    def test_name_extracted_and_used_in_draft(self):
        card = triage_rules(
            "Hello, I am Priya Sharma. I want admission in Canada.")
        self.assertEqual(card.extracted.get("name"), "Priya Sharma")
        self.assertIn("Dear Priya,", card.draft_reply)

    def test_summary_skips_greeting(self):
        card = triage_rules(
            "Hello, I am Priya Sharma. I want to apply for MS in Canada "
            "for September 2027 intake.")
        self.assertIn("apply for MS", card.summary)

    def test_bad_input_file_errors_cleanly(self):
        with self.assertRaises(SystemExit):
            load_enquiries("/nonexistent/enquiries.json")


class TestGeminiValidation(unittest.TestCase):
    def test_valid_output_accepted_case_insensitive(self):
        card = _validate_gemini({
            "category": "VISA", "urgency": "HIGH", "summary": "s",
            "extracted": {"country": "Canada"}, "draft_reply": "d",
            "reasons": ["r"]})
        self.assertEqual((card.category, card.urgency), ("visa", "high"))

    def test_type_confusion_rejected(self):
        for bad in ({"category": "visa", "urgency": ["high"],
                     "summary": "s", "draft_reply": "d"},
                    {"category": "visa", "urgency": "high",
                     "summary": {"x": 1}, "draft_reply": "d"},
                    {"category": "hacked", "urgency": "high",
                     "summary": "s", "draft_reply": "d"}):
            with self.assertRaises(ValueError):
                _validate_gemini(bad)


if __name__ == "__main__":
    unittest.main()
