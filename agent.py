#!/usr/bin/env python3
"""
Enquiry Triage Agent — built for the GEMINI Education AI Agent Development
internship assignment (Internshala).

Problem: education consultancies receive many student enquiry emails every day
(admissions, visa, fees, deadlines...). Staff read each one, figure out what
the student wants, how urgent it is, and draft a reply. That is slow and
repetitive.

This agent automates the first pass:
  1. CLASSIFY  — what is the enquiry about? (admission / visa / fees /
                 deadline / documents / other)
  2. EXTRACT   — pull out structured details (name, course, country, intake,
                 deadline mentioned, contact preference)
  3. PRIORITISE— score urgency (deadline soon / visa refusal / fee payment
                 pending => high)
  4. DRAFT     — write a polite first reply a counsellor can review and send
  5. ROUTE     — suggest which team should handle it

Design choices:
- Human-in-the-loop: the agent never sends anything. It prepares a triage
  card + draft reply for a counsellor to approve. Sending wrong advice about
  visas/fees would be worse than being slow.
- Works with the Google Gemini API when GEMINI_API_KEY is set (classification
  + extraction + drafting done by the LLM, returned as strict JSON).
- Falls back to a transparent rule-based engine when no key is available, so
  the demo always runs offline and every decision can be explained.
- No third-party dependencies: Python standard library only.

Usage:
  python3 agent.py samples/enquiries.json          # triage a file of enquiries
  python3 agent.py --text "Hi, I want to apply..." # triage one enquiry
  GEMINI_API_KEY=... python3 agent.py samples/enquiries.json   # use Gemini
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass, field, asdict

CATEGORIES = ["admission", "visa", "fees", "deadline", "documents", "other"]

TEAM_ROUTING = {
    "admission": "Admissions counselling",
    "visa": "Visa team",
    "fees": "Finance desk",
    "deadline": "Admissions counselling",
    "documents": "Documentation desk",
    "other": "Front desk",
}

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class TriageCard:
    category: str
    urgency: str               # high | medium | low
    summary: str
    extracted: dict = field(default_factory=dict)
    draft_reply: str = ""
    route_to: str = ""
    engine: str = "rules"      # rules | gemini
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Rule-based engine (offline fallback, fully explainable)
# ---------------------------------------------------------------------------

KEYWORDS = {
    "visa": ["visa", "refusal", "refused", "embassy", "interview", "cas",
             "biometric", "immigration", "permit"],
    "fees": ["fee", "fees", "tuition", "payment", "pay", "scholarship",
             "discount", "loan", "deposit", "refund"],
    "deadline": ["deadline", "last date", "intake", "closing", "apply by",
                 "when should i apply", "application window"],
    "documents": ["document", "transcript", "ielts", "toefl", "passport",
                  "marksheet", "certificate", "sop", "lor", "recommendation"],
    "admission": ["admission", "apply", "course", "university", "college",
                  "masters", "bachelors", "ms ", "mba", "study in", "program"],
}

URGENT_SIGNALS = [
    ("refusal", "visa refusal mentioned"),
    ("refused", "visa refusal mentioned"),
    ("deadline tomorrow", "deadline is tomorrow"),
    ("last date tomorrow", "deadline is tomorrow"),
    ("closing tomorrow", "application closing tomorrow"),
    ("urgent", "sender marked it urgent"),
    ("asap", "sender asked for ASAP reply"),
    ("payment pending", "fee payment pending"),
    ("offer expires", "offer expiry mentioned"),
]

COUNTRIES = ["uk", "united kingdom", "usa", "united states", "canada",
             "australia", "germany", "ireland", "new zealand", "france",
             "netherlands", "singapore", "dubai", "uae"]

COURSES = ["ms", "mba", "bachelors", "masters", "phd", "diploma",
           "computer science", "data science", "business", "engineering",
           "nursing", "medicine"]


def _extract_rules(text: str) -> dict:
    low = text.lower()
    found = {}
    for country in COUNTRIES:
        if re.search(rf"\b{re.escape(country)}\b", low):
            found["country"] = country.upper() if len(country) <= 3 else country.title()
            break
    for course in COURSES:
        if re.search(rf"\b{re.escape(course)}\b", low):
            found["course_interest"] = course
            break
    intake = re.search(r"\b(january|february|march|april|may|june|july|august|"
                       r"september|october|november|december|jan|feb|mar|apr|"
                       r"jun|jul|aug|sep|sept|oct|nov|dec)\s*(20\d{2})\b", low)
    if intake:
        found["intake"] = f"{intake.group(1).title()} {intake.group(2)}"
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
    if email:
        found["email"] = email.group(0)
    phone = re.search(r"(\+?\d[\d\s-]{8,}\d)", text)
    if phone:
        found["phone"] = phone.group(1).strip()
    return found


def triage_rules(text: str) -> TriageCard:
    low = text.lower()
    scores = {cat: sum(low.count(kw) for kw in kws)
              for cat, kws in KEYWORDS.items()}
    category = max(scores, key=scores.get) if max(scores.values()) > 0 else "other"

    reasons = [f"category '{category}' scored {scores.get(category, 0)} keyword hits"]
    urgency = "low"
    for signal, why in URGENT_SIGNALS:
        if signal in low:
            urgency = "high"
            reasons.append(why) if why not in reasons else None
    if urgency == "low" and category in ("visa", "deadline"):
        urgency = "medium"
        reasons.append(f"{category} enquiries are time-sensitive by default")

    extracted = _extract_rules(text)
    first_sentence = re.split(r"(?<=[.!?])\s+", text.strip())[0][:140]
    summary = f"{category.title()} enquiry: {first_sentence}"

    draft = _draft_reply(category, extracted)
    return TriageCard(category=category, urgency=urgency, summary=summary,
                      extracted=extracted, draft_reply=draft,
                      route_to=TEAM_ROUTING[category], engine="rules",
                      reasons=reasons)


def _draft_reply(category: str, extracted: dict) -> str:
    country = extracted.get("country", "your preferred country")
    course = extracted.get("course_interest", "your chosen course")
    course = {"ms": "an MS", "mba": "an MBA", "phd": "a PhD"}.get(course, course)
    intake = extracted.get("intake", "the upcoming intake")
    openers = {
        "admission": (f"Thank you for your interest in studying {course} in "
                      f"{country} for {intake}. A counsellor will review your "
                      f"profile and share suitable universities and entry "
                      f"requirements."),
        "visa": ("Thank you for reaching out about your visa query. Our visa "
                 "team will review your case and guide you on the next steps "
                 "and documents required."),
        "fees": ("Thank you for your question about fees. Our finance desk "
                 "will share the exact fee structure, scholarship options and "
                 "payment schedule for your course."),
        "deadline": (f"Thank you for asking about deadlines for {intake}. We "
                     f"will confirm the application closing dates and help you "
                     f"plan your timeline."),
        "documents": ("Thank you for your question about documents. Our "
                      "documentation desk will share the checklist for your "
                      "application."),
        "other": ("Thank you for contacting us. We have received your enquiry "
                  "and a counsellor will get back to you shortly."),
    }
    return ("Dear Student,\n\n" + openers[category] +
            "\n\nCould you please share your latest academic scores and "
            "preferred intake so we can assist you better?\n\n"
            "Warm regards,\nGEMINI Education Team")


# ---------------------------------------------------------------------------
# Gemini engine (used when GEMINI_API_KEY is set)
# ---------------------------------------------------------------------------

GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
              "gemini-2.0-flash:generateContent")

PROMPT = """You are an enquiry triage agent for an education consultancy.
Read the student enquiry below and respond with ONLY a JSON object, no markdown:
{{
  "category": one of {categories},
  "urgency": "high" | "medium" | "low",
  "summary": one sentence summary,
  "extracted": {{"country": ..., "course_interest": ..., "intake": ...}} (omit unknown fields),
  "draft_reply": a polite first reply a counsellor can review before sending,
  "reasons": [short reasons for category and urgency]
}}

Enquiry:
\"\"\"{text}\"\"\""""


def triage_gemini(text: str, api_key: str) -> TriageCard:
    payload = json.dumps({
        "contents": [{"parts": [{"text": PROMPT.format(
            categories=CATEGORIES, text=text)}]}],
        "generationConfig": {"responseMimeType": "application/json",
                             "temperature": 0.2},
    }).encode()
    req = urllib.request.Request(
        f"{GEMINI_URL}?key={api_key}", data=payload,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    raw = data["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw)
    category = parsed.get("category", "other")
    if category not in CATEGORIES:
        category = "other"
    return TriageCard(
        category=category,
        urgency=parsed.get("urgency", "medium"),
        summary=parsed.get("summary", ""),
        extracted=parsed.get("extracted", {}),
        draft_reply=parsed.get("draft_reply", ""),
        route_to=TEAM_ROUTING[category],
        engine="gemini",
        reasons=parsed.get("reasons", []),
    )


def triage(text: str) -> TriageCard:
    """Triage one enquiry. Gemini if a key is configured, else rule engine.
    Any Gemini failure falls back to rules so the agent never hard-fails."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            return triage_gemini(text, api_key)
        except Exception as exc:  # network, quota, bad JSON...
            card = triage_rules(text)
            card.reasons.append(f"Gemini call failed ({exc}); used rule engine")
            return card
    return triage_rules(text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_card(index: int, enquiry: dict, card: TriageCard) -> None:
    print(f"\n{'=' * 68}")
    print(f"ENQUIRY {index}: {enquiry.get('subject', '(no subject)')}")
    print(f"From: {enquiry.get('from', 'unknown')}")
    print(f"{'-' * 68}")
    print(f"Category : {card.category}")
    print(f"Urgency  : {card.urgency.upper()}")
    print(f"Route to : {card.route_to}")
    print(f"Engine   : {card.engine}")
    print(f"Summary  : {card.summary}")
    if card.extracted:
        print(f"Extracted: {json.dumps(card.extracted)}")
    print(f"Why      : {'; '.join(card.reasons)}")
    print(f"\nDraft reply (counsellor to review before sending):\n{card.draft_reply}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Enquiry Triage Agent")
    parser.add_argument("file", nargs="?", help="JSON file with enquiries")
    parser.add_argument("--text", help="triage a single enquiry text")
    parser.add_argument("--json", action="store_true",
                        help="output triage cards as JSON")
    args = parser.parse_args(argv)

    if args.text:
        enquiries = [{"subject": "(direct input)", "from": "-", "body": args.text}]
    elif args.file:
        with open(args.file, encoding="utf-8") as fh:
            enquiries = json.load(fh)
    else:
        parser.error("give a JSON file or --text")

    cards = [triage(e["body"]) for e in enquiries]
    if args.json:
        print(json.dumps([c.to_dict() for c in cards], indent=2))
    else:
        for i, (enquiry, card) in enumerate(zip(enquiries, cards), 1):
            print_card(i, enquiry, card)
        high = sum(1 for c in cards if c.urgency == "high")
        print(f"\n{'=' * 68}")
        print(f"Triaged {len(cards)} enquiries | {high} high-urgency | "
              f"drafts ready for counsellor review (nothing auto-sent)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
