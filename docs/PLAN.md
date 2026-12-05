# MedAssist plan

Written 13 November 2026. Durations are rough guesses for one person working part-time.

## 1. What the product is

An Arabic-first companion for rheumatoid arthritis (RA) and lung cancer patients, with a General chat as the front door,
and a doctor side for appointments and visit reports.

- **General chat:** small illnesses only. It routes anything serious somewhere else.
- **RA Specialist chat:** guideline-based answers, the patient's own test results, the joint map, and visit preparation.
- **Lung Cancer Specialist chat:** explains pathology, biomarker and CT reports, side effects and treatment safety in plain words.
- **One knowledge base in English.** English, Modern Standard Arabic and Egyptian questions must find the same sources and get the same medical answer.
- **It informs and prepares; it never diagnoses or changes medication.**

## 2. Which model does each step

| Step | Model or service |
|---|---|
| Emergency check, first layer | Fixed phrases (no model), always first |
| Routing: emergency / RA / lung cancer / see a doctor / small illness / small talk | Azure OpenAI chat model |
| Rewriting the question as an English search query | Azure OpenAI (same call as routing) |
| Understanding Egyptian wording and medicine brands | Term map + brand list + Azure OpenAI |
| Embeddings for search | Azure OpenAI text-embedding-3-large |
| Search and re-ranking | Azure AI Search, hybrid + semantic ranker |
| Web search | Tavily, trusted sites, only when the knowledge base finds fewer than 2 chunks or current information is asked |
| Writing the answer | Azure OpenAI chat model |
| Checking each cited claim against its source | Azure OpenAI, second pass |
| Long-term memory extraction | Azure OpenAI chat model |
| Reading uploaded documents | Azure Document Intelligence (`prebuilt-layout`) |
| Detecting document type, extracting lab values and report findings | Azure OpenAI chat model |
| Reading scan images (X-ray, MRI, ultrasound pixels) | **Not done** (needs a validated, regulated model) |
| RA evidence summary | Rules in code decide; the model only words it |
| Doctor-visit report | Azure OpenAI chat model |
| Nearby hospitals | Azure Maps |

**Why the answer writer only uses retrieved sources:** answers must come from the retrieved sources and cite them.
A writer that answers from memory is where medical errors come from.

## 3. General chat routing

Every message gets one decision before anything else happens.

| Route | When | What the patient gets |
|---|---|---|
| Emergency | Fixed phrase matches, **or** the routing model says emergency | "Go to hospital now" and the nearest-hospital button first, then the chat goes on: one question about how urgent it is and what to do meanwhile (decided 2026-11-21: a soft safety net, so the decision is not left to one message) |
| RA | The patient's own symptoms may be RA, or they say they have RA (general questions about RA are answered normally) | A short handoff message and a button that opens the RA chat with a summary of what was said. No web search. |
| See a doctor | Serious but not an emergency | A brief answer plus "book a doctor visit" |
| Small illness | Everything else | The normal answer with web search |

- When RA is only possible (one cue), the General chat asks one or two screening questions first: both sides? morning stiffness over 30 minutes? how many weeks?
- RA cues are saved per conversation and add up across messages.
- The patient always chooses to switch; nothing switches automatically.
- The routing model is tuned to over-warn on emergencies. False alarms are accepted; misses are not.

## 4. Documents

| Upload | What happens |
|---|---|
| Lab report | Text is read, values are extracted (name, value, unit, range, date), the patient confirms them, and they are stored as a time series |
| Written radiology report | Text is read and findings are extracted (erosions, synovitis, joint-space narrowing) and explained in plain language |
| Scan image or DICOM file | Stored and shown only. The app says it cannot read images and asks for the written report. Personal tags are stripped from DICOM. |
| Anything else (ECG, endoscopy, and so on) | Stored and readable, marked "not used for RA" |

**RA evidence summary**, built from results, symptoms and the joint map:
- what points toward RA (for example positive anti-CCP, raised CRP, small joints on both sides, over 6 weeks)
- what does not
- which tests are missing

The patient sees these lists, never a verdict. The formal ACR/EULAR 2010 score goes only into the doctor report. Liver, kidney and blood-count results are tracked for medicine monitoring.

### Later, optional: reading the scan image itself

Not part of this plan. Consider it only after Phase 6, and only if suitable data can be obtained.

- **Data needed:** thousands of hand and foot X-rays scored by radiologists for erosions and joint-space narrowing
  (the kind of data used in the RA2-DREAM challenge). Check first whether such a set can be licensed for this use.
- **Work:** train a specialised image model, validate it against radiologists, and check the medical-device rules
  that apply before anyone relies on it.
- **Output goes to the doctor, not the patient.**

## 5. Phases

| Phase | Work | Done when |
|---|---|---|
| **1. Routing and uploads** (2–3 weeks) | Routing step with gpt-4.1-mini; RA handoff with summary; General chat stops answering RA; uploads move to the RA chat; wider emergency phrases | The routing table above works in all three languages |
| **2. Evaluation set** (2–3 weeks) | 150 questions × 3 languages with expected source and route; 100 emergency and look-alike messages; a script that scores the system | A baseline number exists for every target in section 6. How to run it: `data/eval/README.md` |
| **3. Documents and evidence** (3–4 weeks) | Type detection, confirmation step, lab time series, report findings, RA evidence summary, doctor-report score | A patient can upload a lab report and see it reflected in answers and the report |
| **4. Trust** (2 weeks) | Claim-versus-source check on every answer; Langfuse tracing on | At least 95% of cited claims supported. How to measure it: `python scripts/eval_run.py --only answers` |
| **5. Pilot** (4+ weeks) | One rheumatology clinic, consenting patients, weekly review of failures | Failures feed the evaluation set and the prompts |
| **6. Production** | Azure hosting with https, managed Postgres, managed-identity sign-in, scheduled knowledge-base refresh | The app no longer depends on one PC |

## 6. Targets

| Measure | Target |
|---|---|
| Emergencies missed on the test set | 0 |
| Right source in the top 5 | ≥ 90% in each language |
| Gap between best and worst language | ≤ 3 points |
| Cited claims supported by their source | ≥ 95% |
| RA cases routed to the RA chat | ≥ 90%, with look-alikes mostly kept out |

These thresholds are starting suggestions; adjust them after the Phase 2 baseline.

## 7. Rules that do not change

- The fixed emergency phrases always run first.
- No diagnosis, and no advice to start, stop or change a medicine.
- No AI reading of scan images.
- A model replaces the current one only after it beats it on the evaluation set.
- Before the pilot: check Egypt's data protection law (Law 151 of 2020) and where health data may be stored.
