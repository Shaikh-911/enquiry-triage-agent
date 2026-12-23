# Enquiry Triage Agent

> **Assignment submission** for the **AI Agent Development Internship at
> GEMINI Education** (via Internshala). Built by **Sulaimaan Shaikh**,
> final-year B.Sc. Computer Science, Rizvi College, Mumbai.
> AI tool used as instructed: **Google Gemini** (the agent calls the Gemini
> API when a key is configured; see Setup).

An AI agent that automates the first pass over student enquiry emails for an
education consultancy: it **classifies** each enquiry, **extracts** the key
details, **scores urgency**, **routes** it to the right team, and **drafts a
first reply** for a counsellor to review. Nothing is ever auto-sent — a human
approves every reply.

![Demo output](docs/demo-screenshot.png)

Full sample run (rule engine): [`docs/demo-output.txt`](docs/demo-output.txt)
Full sample run (live Gemini, `Engine: gemini` on every card, Hinglish
sample included): [`docs/demo-output-gemini.txt`](docs/demo-output-gemini.txt)

## Problem statement

Education consultancies receive many student enquiries every day — admissions,
visas, fees, deadlines, documents. Staff manually read each email, work out
what the student wants and how urgent it is, forward it to the right team, and
type a similar first reply again and again. Urgent cases (a visa refusal, a
deadline tomorrow) can sit unread in the same queue as routine questions.

This agent automates that first pass so counsellors start from a ready triage
card instead of a raw inbox, and urgent enquiries surface immediately.

## Architecture / flow

```
Enquiry email(s) (JSON / CLI text)
        |
        v
+-------------------+     GEMINI_API_KEY set? ----yes----> Gemini API
|  triage()         |                                        (classify +
|  agent.py         |<---- strict JSON triage card --------  extract +
+-------------------+                                        draft)
        | no key / API failure
        v
  Rule-based engine (keyword scoring + regex extraction,
  fully explainable, works offline)
        |
        v
  Triage card: category | urgency | summary | extracted details
               | route-to team | reasons | draft reply
        |
        v
  Counsellor reviews and sends (human-in-the-loop, by design)
```

Agent workflow steps: **Classify → Extract → Prioritise → Route → Draft.**
Each step's decision is recorded in the card's `reasons` field, so a
counsellor can see *why* the agent labelled something urgent.

Two engines, one interface:

- **Gemini engine** — sends the enquiry to Google Gemini
  (`gemini-2.5-flash-lite`) with a prompt that demands strict JSON matching the
  triage-card schema. Temperature 0.2 for consistent classification.
- **Rule engine** — deterministic keyword scoring + regex extraction. It is
  the offline fallback and the safety net: if the API call fails for any
  reason (network, quota, malformed JSON), the agent still produces a card
  instead of crashing.

## Tools & APIs used

- **Python 3** (standard library only — zero third-party dependencies)
- **Google Gemini API** (`generativelanguage.googleapis.com`, model
  `gemini-2.5-flash-lite`) for classification, extraction and reply drafting
- `unittest` for tests (16 tests: rule engine, input hardening,
  Gemini output validation)

## Setup instructions

Requires Python 3.10+. No packages to install.

```bash
git clone https://github.com/Shaikh-911/enquiry-triage-agent.git
cd enquiry-triage-agent

# 1) Run the demo on the sample enquiries (offline rule engine)
python3 agent.py samples/enquiries.json

# 2) Triage a single enquiry
python3 agent.py --text "My Canada visa was refused, please help urgently"

# 3) Machine-readable output
python3 agent.py samples/enquiries.json --json

# 4) Use the Gemini engine (get a free key from Google AI Studio)
export GEMINI_API_KEY="your-key-here"
python3 agent.py samples/enquiries.json

# 5) Run the tests
python3 -m unittest discover tests -v
```

## Demo

- Screenshot above; full text output in
  [`docs/demo-output.txt`](docs/demo-output.txt).
- Sample input: [`samples/enquiries.json`](samples/enquiries.json) — seven
  realistic enquiries (admission, visa refusal, fees, deadline, documents,
  a mixed visa-rejection + refund case, and a Hinglish enquiry). Output is
  sorted urgent-first: both visa cases flag **HIGH** and route to the Visa
  team, ahead of routine questions.

## Challenges faced

- **Trust / safety:** an agent that auto-sends visa or fee advice could give
  wrong guidance. Solved by design — the agent only *prepares* a draft; a
  counsellor reviews and sends. The `reasons` field keeps every automated
  decision auditable.
- **LLM output reliability:** free-text LLM replies are hard to parse.
  Solved by demanding strict JSON (`responseMimeType: application/json`,
  low temperature) and validating the category against an allowed list,
  with automatic fallback to the rule engine on any failure.
- **No-key demo problem:** reviewers may not have an API key. The rule
  engine makes the prototype runnable and testable offline with zero setup,
  while the Gemini path shows the real LLM workflow.
- **Category overlap:** real enquiries mix topics ("visa rejected, fees
  refund?"). Word-boundary keyword scoring (capped per keyword, so stuffing
  or substrings like "fee" in "feedback" can't dominate) picks the dominant
  intent; a refusal/rejection strongly weights visa; ties break by which
  intent the sender mentioned first. Urgency is scored independently of
  category, with regex patterns so natural phrasing ("deadline *is*
  tomorrow") matches.
- **Prompt injection:** enquiry text is untrusted. Instructions live in
  Gemini's `systemInstruction`, the enquiry is wrapped in delimiters that
  are stripped from the input, and every field of the model's JSON is
  schema-validated before use — anything off-spec falls back to the rule
  engine. Human review of drafts bounds the impact further.
- **Hostile input:** a 200 KB unbroken string originally stalled the email
  regex for over two minutes (quadratic backtracking, found by testing).
  Input is now size-capped, regex quantifiers are bounded, and a regression
  test guards it.

## Future improvements

- Connect to a real inbox (Gmail API / IMAP) and triage new mail as it lands.
- Deployed demo UI with Streamlit or Gradio for counsellors.
- Retrieval over a knowledge base (university deadlines, fee tables) so
  drafts can include exact figures — RAG with source citations.
- Feedback loop: counsellor corrections retrain/re-prompt the classifier.
- Multi-language enquiries (Hindi/Hinglish) and WhatsApp enquiry intake.
- Duplicate/returning-student detection using extracted email/phone.

## Project structure

```
agent.py                  # the agent (Gemini engine + rule engine + CLI)
samples/enquiries.json    # seven sample student enquiries
tests/test_agent.py       # unit tests (rules, hardening, validation)
docs/demo-output.txt      # full sample run output (rule engine)
docs/demo-output-gemini.txt # full sample run output (live Gemini)
docs/demo-screenshot.png  # demo screenshot
README.md                 # this file
```

*All code in this repository was written for this assignment; no code was
copied from other GitHub repositories.*
