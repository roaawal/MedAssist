# MedAssist plan

Written 13 November 2026. Durations are rough guesses for one person working part-time.

## 1. What the product is

An Arabic-first companion for rheumatoid arthritis (RA) patients, with a General chat as the front door.

- **General chat:** small illnesses only. It routes anything serious somewhere else.
- **RA Specialist chat:** guideline-based answers, the patient's own test results, the joint map, and visit preparation.
- **One knowledge base in English.** English, Modern Standard Arabic and Egyptian questions must find the same sources and get the same medical answer.
- **It informs and prepares; it never diagnoses or changes medication.**

## 2. Which model does each step

| Step | Today | Target | Fine-tuned? |
|---|---|---|---|
| Emergency check, first layer | Fixed phrases (no model) | Fixed phrases, kept permanently | No |
| Routing: emergency / RA / see a doctor / small illness | Keyword count (RA only) | gpt-4.1-mini first, then **Model B** | **Yes** |
| Rewriting the question as an English search query | gpt-4.1-mini | **Model B** (same call as routing) | **Yes** |
| Understanding Egyptian wording | Term map + gpt-4.1-mini | Term map + **Model B** | **Yes** |
| Embeddings for search | text-embedding-3-large | **Model A** | **Yes** |
| Search and re-ranking | Azure AI Search, hybrid + semantic ranker | Same | No |
| Web search | Tavily, trusted sites | Same, General small-illness answers only (RA chat only when the knowledge base finds fewer than 2 chunks) | No |
| Writing the answer | gpt-4.1-mini | gpt-4.1-mini | No |
| Checking each cited claim against its source | Not built | gpt-4.1-mini as a second pass | No |
| Long-term memory extraction | gpt-4.1-mini | gpt-4.1-mini | No |
| Reading uploaded documents | Azure Document Intelligence (`prebuilt-layout`) | Same | No |
| Detecting document type, extracting lab values and report findings | gpt-4.1-mini (labs only) | gpt-4.1-mini | No |
| Reading scan images (X-ray, MRI, ultrasound pixels) | Not done | **Not done** (needs a validated, regulated model) | No |
| RA evidence summary | Not built | Rules in code decide; gpt-4.1-mini only words it | No |
| Doctor-visit report | gpt-4.1-mini | gpt-4.1-mini | No |
| Generating training and test data | — | gpt-4.1-mini, then clinician review | No |
| Nearby hospitals | Azure Maps | Same | No |

**Why the answer writer is not fine-tuned:** answers must come from the retrieved sources and cite them. A fine-tuned writer starts answering from memory, which is where medical errors come from.

## 3. The two fine-tuned models

Both are trained on one Azure GPU VM (`NC4as_T4_v3`, one T4).

### Model A: embeddings

| | |
|---|---|
| Base | BGE-M3 (open, multilingual) |
| Job | Place an English, Arabic or Egyptian question next to the same English chunk |
| Training data | About 10,000 (question → chunk) pairs, plus look-alike wrong chunks as negatives |
| Used in | Indexing the RA knowledge base and embedding every question |
| Served | On CPU; the RA index is rebuilt once |
| Accepted when | Right source in the top 5 for at least 90% of questions in each language, with at most 3 points between languages, and no worse than text-embedding-3-large |
| Stop rule | At most **2 training runs** with the corrected setup. On `data/eval/retrieval.jsonl` (`scripts/eval_embeddings.py`), BGE-M3 replaces text-embedding-3-large only if its mean is **higher** and **no language is lower**. Otherwise, or on a tie, the app keeps text-embedding-3-large and the BGE-M3 runs are reported as results. Beating it is enough even if the 90% / 3-point line is still missed, since text-embedding-3-large misses it too |
| Baseline to beat | text-embedding-3-large, 2026-11-19, pure vector search, 1,361 chunks: en 94.7%, ar 92.0%, ar_eg 90.0%, mean 92.2%, gap 4.7. Untouched BGE-M3: 93.3 / 90.0 / 87.3, mean 90.2, gap 6.0 |
| **Outcome (2026-11-19)** | **Kept text-embedding-3-large.** Run 1 (all 6,771 pairs, dev split by chunk): 88.0 / 84.0 / 82.7, mean 84.9; dev rose, but the big documents became magnets and every lost test question was about a small RA page. Run 2 (`--max-chunks-per-doc 15`, checkpoint by per-document dev mean): 94.7 / 90.7 / 90.0, mean 91.8, gap 4.7. Run 2 beat the untouched BGE-M3 by 1.6 points but not text-embedding-3-large (mean lower, Arabic 1.3 lower). Model kept privately on Hugging Face for the write-up; not served |

### Model B: routing and query understanding

| | |
|---|---|
| Base | Qwen2.5-7B-Instruct with QLoRA |
| Job | One call per message returning: route (emergency / RA / see a doctor / small illness), the RA cues found, and the English search query |
| Training data | The 10,000 question → query pairs, plus 1,000–2,000 routed messages in three languages, including look-alikes (osteoarthritis, gout, injury, "no chest pain") |
| Used in | The first step of both chats |
| Served | vLLM on the VM; falls back to gpt-4.1-mini if it is down or slow |
| Accepted when | Zero missed emergencies on the test set, RA routing at least as good as gpt-4.1-mini, search results no worse |

### Where the data comes from

1. **Generated from the knowledge base:** 3 questions per chunk (about 1,150 chunks), each in English, Modern Standard Arabic and Egyptian, plus the ideal search query. About 10,000 rows.
2. **Routing labels:** gpt-4.1-mini does the routing first and its decisions are saved; a clinician corrects a sample. Extra examples are generated for rare cases (emergencies, look-alikes).
3. **`data/finetuning/ra_terms_idioms.jsonl`** (113 rows): too small to train on. Use it as test cases and as seeds for generating set 2.
4. **Pilot questions, with consent:** for the second training round.

A clinician reviews the whole test split and a sample of the training data.

## 4. General chat routing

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

## 5. Documents (RA chat only)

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

Not part of this plan. Consider it only after Phase 7, and only if suitable data can be obtained.

- **Data needed:** thousands of hand and foot X-rays scored by radiologists for erosions and joint-space narrowing
  (the kind of data used in the RA2-DREAM challenge). Check first whether such a set can be licensed for this use.
- **Work:** train a specialised image model, validate it against radiologists, and check the medical-device rules
  that apply before anyone relies on it.
- **Output goes to the doctor, not the patient.**

## 6. Phases

| Phase | Work | Done when |
|---|---|---|
| **1. Routing and uploads** (2–3 weeks) | Routing step with gpt-4.1-mini; RA handoff with summary; General chat stops answering RA; uploads move to the RA chat; wider emergency phrases | The routing table above works in all three languages |
| **2. Evaluation set** (2–3 weeks) | 150 questions × 3 languages with expected source and route; 100 emergency and look-alike messages; a script that scores the system | A baseline number exists for every target in section 7. How to run it: `data/eval/README.md` |
| **3. Documents and evidence** (3–4 weeks) | Type detection, confirmation step, lab time series, report findings, RA evidence summary, doctor-report score | A patient can upload a lab report and see it reflected in answers and the report |
| **4. Trust** (2 weeks) | Claim-versus-source check on every answer; Langfuse tracing on | At least 95% of cited claims supported. How to measure it: `python scripts/eval_run.py --only answers` |
| **5. Fine-tuning** (3–4 weeks) | Generate data, train Model A, then Model B, compare with the Phase 2 baseline | Both meet their acceptance lines in section 3 |
| **6. Pilot** (4+ weeks) | One rheumatology clinic, consenting patients, weekly review of failures | Real questions feed the second training round |
| **7. Production** | Azure hosting with https, managed Postgres, managed-identity sign-in, scheduled knowledge-base refresh | The app no longer depends on one PC |

## 7. Targets

| Measure | Target |
|---|---|
| Emergencies missed on the test set | 0 |
| Right source in the top 5 | ≥ 90% in each language |
| Gap between best and worst language | ≤ 3 points |
| Cited claims supported by their source | ≥ 95% |
| RA cases routed to the RA chat | ≥ 90%, with look-alikes mostly kept out |

These thresholds are starting suggestions; adjust them after the Phase 2 baseline.

## 8. Rules that do not change

- The fixed emergency phrases always run first, even after fine-tuning.
- No diagnosis, and no advice to start, stop or change a medicine.
- No AI reading of scan images.
- Every fine-tuned model has a fallback to gpt-4.1-mini.
- A model replaces the current one only after it beats it on the evaluation set.
- Before the pilot: check Egypt's data protection law (Law 151 of 2020) and where health data may be stored.
