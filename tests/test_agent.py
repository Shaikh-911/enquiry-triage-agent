"""Tests for the rule-based engine (offline, deterministic).
Run: python3 -m unittest discover tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent import triage_rules, triage  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
