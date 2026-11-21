# MedAssist — bilingual AI healthcare assistant (prototype)

Streamlit + LangGraph prototype for patients and doctors. It speaks English, Modern Standard Arabic and
Egyptian Arabic, and is built to move to Microsoft Azure later.

> ⚠️ Prototype for research and education. It does not diagnose or prescribe. Before it handles real
> patient data it needs a clinical-safety review, a privacy/regulatory review, and evaluated knowledge sources.

## Features

| Area | Status | Where |
|---|---|---|
| Patient accounts, unique IDs (`PT-XXXXXXXX`), profiles, medical history | ✅ | `db/models.py`, `pages/3_Profile.py` |
| General Medical Chat: follow-up questions, KB + trusted-web RAG, citations, specialist suggestion | ✅ | `graphs/chat.py` (`mode="general"`) |
| RA Specialist Chat: RA knowledge base, labs-aware, guideline-first, patient-reported joint symptom map | ✅ | `graphs/chat.py` (`mode="ra"`), `ui.py` |
| Session memory (per conversation) and long-term patient memory (distilled facts) | ✅ | `memory.py`, `persist` node |
| Emergency escalation (fixed phrases EN/AR/Egyptian + the routing model; warning first, then the chat goes on) | ✅ | `safety.py` |
| Patient document uploads (RA chat only, linked to the signed-in patient) → local disk or Azure Blob | ✅ | `ui.py`, `documents/storage.py` |
| Automatic type detection: lab report, written radiology report, scan image, other | ✅ | `documents/processing.py` |
| Lab values matched to standard tests, checked and confirmed by the patient, kept as a time series | ✅ | `labs.py`, `pages/4_My_Results.py` |
| Radiology report findings (erosions, synovitis, joint-space narrowing…) explained in plain words | ✅ | `documents/processing.py` |
| DICOM uploads: personal tags removed before storage | ✅ | `documents/processing.py` |
| RA evidence summary for the patient (toward / against / missing, never a verdict) | ✅ | `evidence.py` |
| ACR/EULAR 2010 score, computed by code, in the doctor report only | ✅ | `evidence.py`, `reports/doctor_prep.py` |
| OCR + layout with Azure AI Document Intelligence (Tesseract/pypdf fallback) | ✅ | `documents/docintel.py` |
| Medical image analysis | ⛔ not planned | scan images are stored and shown only (see `docs/PLAN.md` section 5) |
| Medical glossary (curated bilingual), used inside chat answers to explain terms | ✅ | `tools/glossary.py`, `data/glossary.json` |
| Nearby hospitals (Azure Maps geocoding + POI search) | ✅ | `tools/hospitals.py`, `pages/7_Hospitals.py` |
| Doctor-visit preparation report | ✅ | `reports/doctor_prep.py` |
| Doctor portal | ❌ removed from the UI | access rules remain in `auth.can_access_patient` |
| Claim check: every cited sentence checked against its source; doubtful ones shown under the answer | ✅ | `verify.py` |
| Langfuse tracing (one trace per turn, `claims_supported` score; prompts and answers redacted unless `LANGFUSE_CAPTURE_CONTENT=true`) | ✅ | `observability.py` |
| Azure AI Search: hybrid + semantic ranker, filterable provenance fields | ✅ | `rag/azure_search.py` |
| Azure Application Insights (no message text or identifiers) | ✅ | `observability.py` |
| Entra ID / managed identity for all Azure services (keys optional) | ✅ | `azure_auth.py` |

## Chat graph

```
START → screen → load_context → triage ─┬─(emergency)→ emergency ─┬─→ retrieve → generate → verify ──┐
                                        │                          ├─(self-harm)→ generate → verify ──┤
                                        │                          └─(blocked by Azure)────────────────┤
                                        ├─(RA, General chat)→ handoff ─────────────────────────────────┤
                                        ├─(RA possible, General)→ generate → verify ───────────────────┤
                                        └─→ retrieve → generate → verify ──────────────────────────────┴→ persist → END
```

- **screen**: detects the language/dialect and matches fixed emergency phrases, with no network calls.
- **load_context**: loads the profile, history, long-term memories, recent messages and the RA cues saved earlier in the conversation. Uploaded documents are loaded in the RA chat only.
- **triage**: one model call returning the route (`emergency`, `ra`, `ra_possible`, `see_doctor`, `self_care`), the RA cues seen so far and a standalone English search query. If the model gives no usable answer, fixed RA phrases decide.
- **emergency**: reached when a fixed phrase matched (the model cannot overrule it) or triage said emergency. The emergency message and the nearest-hospital link come first; then the chat carries on below it: one question about how urgent it is and what to do while getting help, using the search results (for self-harm: a supportive reply, no search). If that follow-up fails, or Azure's filter blocked the message, the warning stands alone.
- **handoff** (General chat): when the patient's own symptoms may be RA, or they say they have RA, the General chat stops explaining and offers a button that opens an RA conversation starting with a summary of what they said. General questions about RA, its tests or medicines are still answered in the General chat.
- **verify**: checks each sentence that cites a source ([1], [2, 3]) against that source's text, in one extra model call. If some are doubtful, the answer is corrected once and checked again (kept only if it is better). Sentences still doubtful are listed under the answer; the counts are saved with the message, sent as the `claims_supported` Langfuse score, and tracked in `chat_turn`. A failed check never blocks the answer. Off with `CLAIM_CHECK_ENABLED=false`.
- **retrieve**: searches the knowledge base. General chat also searches trusted websites; RA chat only does when its knowledge base returns little.
- **generate**: applies the safety prompt, mode prompt, language instruction and cited context. For `ra_possible` it asks screening questions only; for `see_doctor` it advises booking a visit.
- **persist**: saves both messages with their citations and flags, then extracts long-term memory facts (best-effort).

The roadmap is in [docs/PLAN.md](docs/PLAN.md).

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env                                 # fill in LLM keys
docker compose up -d db                                # optional: Postgres (otherwise SQLite)
python scripts/init_db.py
python scripts/seed_demo.py                            # demo patient, doctor, admin → .demo_credentials
python scripts/kb_refresh.py --all                     # fetch + index the RA knowledge base (a few minutes)
python scripts/kb_review.py list                       # then approve 'verify' sources (or use the admin page)
python scripts/ingest.py ra general                    # optional: manually downloaded files in data/knowledge/
streamlit run app.py
```

`streamlit run app.py` does **not** run ingestion. Run `kb_refresh.py` on a daily schedule, or use
**Knowledge Base (Admin)** in the app (sign in as `admin@demo.test`).

Tests (no API keys or network needed: the LLM, the websites and the vector store are faked): `pytest`

## RA knowledge base (curated sources)

The registry is [data/sources/ra_sources.csv](data/sources/ra_sources.csv), generated from the team's `RA.xlsx`.
Its `reuse_initial_guess` column decides how each source is handled:

| Sheet value | Policy | What happens |
|---|---|---|
| `likely-yes` (US government: NIAMS, MedlinePlus, CDC, DailyMed) | `ingest` | Fetched, versioned, indexed automatically |
| `verify` (NHS, WHO, NICE) | `ingest_after_review` | Fetched and stored as *pending*; indexed only after a reviewer approves |
| `link-out` (Mayo, ACR patient page, Arthritis Foundation, Versus Arthritis) | `link_only` | Text is never stored; the link is checked and shown under "Further reading" |

```
registry CSV → fetch (robots.txt, 2 s/host, ETag/If-Modified-Since)
             → extract (trafilatura → Markdown with headings | PDF | DailyMed SPL XML via REST API)
             → change detection (SHA-256 of text) → new version, raw original preserved, old version kept
             → review gate → chunk per section + topic tag → vector store (Chroma | Azure AI Search)
```

- **Chunk metadata**: specialty, topic (symptoms, lab_tests, medications, medication_safety…), section,
  source code, publisher, title, URL, doc type, audience, language, publication date, last crawl date, version.
- **Retrieval**: vector search, then a small boost for guidelines and labels and a limit of 2 chunks per URL
  (on Azure, swap in the AI Search semantic ranker). Glossary definitions for terms in the question are added to the prompt.
- **Refresh intervals** (`refresh_days`): 7 days for guidelines and drug labels, 30 for patient pages and lab tests.
  Unchanged pages cost one conditional request.
- **DailyMed**: the brand in the sheet title wins (e.g. "(Humira)"), otherwise tablets. Set `pinned_setid` to pin
  a specific label. When the label changes, the previous one is retired and un-indexed.
- **Sub-pages**: `follow_pattern` + `max_pages` (used for the NHS sub-pages and the MedlinePlus lab-test index).

Results of the live run on 2026-11-08: 20 pages live, 10 pending review, 5 link-only sources OK.
Not crawlable automatically (disabled in the CSV; add them manually if the licence allows):
S013 ACR 2021 guideline and S014 EULAR 2022 (the publishers block bots), and S015 StatPearls (NCBI serves a CAPTCHA).
Download the PDFs into `data/knowledge/ra/`, describe them in `sources.json`, then run `python scripts/ingest.py ra`.

## Project layout

```
app.py                     Streamlit login / home
pages/                     General chat, RA chat, profile, report, hospitals, doctor portal, knowledge base
src/medassist/
  config.py                Settings (.env)
  db/                      SQLAlchemy models, session, repository
  auth.py                  Password hashing, roles, can_access_patient()
  i18n.py                  EN / AR / Egyptian detection, UI strings
  safety.py                Emergency screen, RA cues, safety system prompt
  llm.py                   Azure OpenAI / OpenAI / Anthropic factories
  rag/                     Vector store (Chroma | Azure AI Search), ingestion, retrieval
  tools/                   Web search, glossary, hospitals
  graphs/                  LangGraph consultation graph + prompts
  documents/               Storage + staged processing
  reports/                 Doctor-preparation report
  observability.py         Langfuse
data/knowledge/{general,ra}/   Curated sources + sources.json citation metadata
```

## Azure services

| Service | Used for | Settings | Local fallback |
|---|---|---|---|
| **Azure OpenAI** | Chat model + embeddings | `AZURE_OPENAI_*` | OpenAI / Anthropic |
| **Azure AI Search** | Knowledge-base retrieval | `VECTOR_BACKEND=azure_search`, `AZURE_SEARCH_*` | Chroma |
| **Azure Maps** | Hospital location search and geocoding | `AZURE_MAPS_SUBSCRIPTION_KEY` | Not configured |
| **Azure Blob Storage** | Patient uploads (`patient-documents`) and preserved source originals (`knowledge-sources`) | `STORAGE_BACKEND=azure_blob`, `AZURE_STORAGE_*` | `.uploads/` folder |
| **Azure AI Document Intelligence** | OCR + layout for uploads (scanned labs, photos, Arabic) and guideline PDFs | `AZURE_DOCINTEL_*` | pypdf + Tesseract |
| **Application Insights** | Requests, dependencies, exceptions, custom events | `APPLICATIONINSIGHTS_CONNECTION_STRING` | off |

**Authentication.** Each service uses its key when set. With `AZURE_USE_ENTRA_ID=true` and the key left empty, the app signs in with
Microsoft Entra ID (`DefaultAzureCredential`): a managed identity in Azure, `az login` on your machine. Roles the identity needs:

Nearby-hospital search requires an Azure Maps account key in `AZURE_MAPS_SUBSCRIPTION_KEY`. The key is used only by server-side
requests for geocoding and hospital search; it is not included in the browser UI.

| Resource | Role |
|---|---|
| Azure OpenAI | Cognitive Services OpenAI User |
| AI Search | Search Index Data Contributor + Search Service Contributor (to create the index) |
| Storage account | Storage Blob Data Contributor |
| Document Intelligence | Cognitive Services User |

**AI Search index** (`medassist-ra-kb`, `medassist-general-kb`) is created automatically on the first indexed refresh. Its size
comes from your embeddings deployment. Chunks are found by combined keyword and vector search, then reordered by the semantic ranker
(`AZURE_SEARCH_SEMANTIC_RANKER=true`; the ranker needs the Basic tier or higher, so set false on the Free tier). `topic`, `specialty`,
`source_code`, `doc_type`, `audience` and `language` are filterable fields, e.g. `topic eq 'medication_safety'`.
If you change the embeddings deployment, delete the index and run `python scripts/kb_refresh.py --all` again.

**Document Intelligence** (`prebuilt-layout`, Markdown output) keeps headings and tables, which helps lab-value extraction and chunking.
If the service fails, local extraction is used instead, so an upload is never lost. Unchanged guideline PDFs are recognised by their file
hash and not re-analysed, so the weekly refresh doesn't pay to re-read the same PDF.

`DOCINTEL_KEY_VALUE_PAIRS=true` turns on the layout model's `keyValuePairs` add-on. This replaces the retired General Document
model. It adds label → value fields such as "Collection date: 2026-10-02" or "Requested by: Dr …". The fields are:

- shown as a table on the patient's Documents page and in the Doctor Portal;
- passed to lab extraction so results get the right date;
- saved only in that patient's document record.

They often hold names and dates, so they never go into telemetry: `document_processed` only reports the engine and page count.
The add-on is billed per page on top of layout, so it is off by default and only applies to patient uploads, not to knowledge-base PDFs.

**Application Insights.** Role names `medassist-web` (Streamlit) and `medassist-kb-job` (ingestion). Custom events, all in `customEvents`:

| Event | Dimensions |
|---|---|
| `chat_turn` / `chat_turn_failed` | mode, language, emergency, emergency_categories, specialist_suggested, sources_kb, sources_web, sources_corroborating, latency_ms |
| `document_processed` | kind, content_type, status, engine, pages |
| `kb_refresh` / `kb_source_error` | counts per outcome, duration, source code |
| `semantic_ranker_fallback` | reason (`rejected` = request refused, e.g. monthly free quota used up; `partial` = ranking skipped), status, index |

**Semantic ranker fallback.** The ranker never takes retrieval down. Requests use `semantic_error_mode=partial`, so a ranker
timeout or overload still returns the hybrid results. If Azure refuses the request (for example after the Free plan's
1,000 requests/month), the search is repeated once without the ranker. Watch for it with:
```kusto
customEvents | where name == "semantic_ranker_fallback"
| summarize count() by tostring(customDimensions.reason), bin(timestamp, 1d)
```
If `rejected` shows up regularly, switch the semantic ranker to the Standard plan (portal → Search service → Semantic ranker).

**Arabic questions against an English knowledge base.** The knowledge base is in English. For each Arabic or Egyptian
question, the chat:

1. Rewrites it as an English search query.
2. Searches the knowledge base in English, so keyword, vector and semantic ranking all work.
3. Answers in the patient's Arabic variant, with the English term in parentheses.

Everyday words are where translation goes wrong, so `data/colloquial_terms.json` maps them to the medical term. For example:

- خشونة → osteoarthritis, *not* RA
- ورم → swelling, *not* a tumour
- عندي غضروف → slipped disc
- عندي ضغط → hypertension

Matched entries are given to the query rewrite as hints. They are also given to the answer step, so it reads the patient's
words the same way. If the rewrite fails, the search falls back to the question plus the recognised English terms.

Matching ignores diacritics, hamza forms (أ/إ/آ), ة/ه and attached ال/و/ب/ف/ك/ل. Clinicians can add entries to the JSON;
no code change is needed. Each entry has `ar` (wordings), `en` (medical term) and an optional `note` the model sees.

**Same knowledge from several sources.** Each source is stored and versioned on its own, so provenance and licensing stay
clear. Overlap is handled only when an answer is built:

1. The retriever fetches 15 candidates.
2. It embeds them with the same embeddings model. Chunk vectors are cached, so a repeated chunk isn't embedded twice.
3. When chunks from *different* pages are nearly the same (cosine ≥ `RETRIEVAL_DEDUP_THRESHOLD`, default 0.90), only the
   higher-ranked one keeps its slot. Guidelines and drug labels rank higher, so they usually win. The other source is attached
   as `also_cited`.
4. The model is told that several publishers agree. The Sources list shows "Also stated by: …" with links.
5. The freed slot goes to the next distinct chunk.

Two sections of the same page are never merged. If the embeddings call fails, the check falls back to word overlap.
`chat_turn` reports how many sources were folded in as `sources_corroborating`.

Privacy rule: telemetry never contains message text, document contents, names, emails or patient codes. Blob names are random IDs, and
the hospital-search calls (which carry the place a patient typed) are excluded from dependency tracking. LLM content can only reach
Langfuse, and only when `LANGFUSE_CAPTURE_CONTENT=true`; otherwise every prompt and answer is replaced by `[redacted]` before it is sent.
`chat_turn` also reports `claims_total` and `claims_supported`.

Example query (Logs):
```kusto
customEvents | where name == "chat_turn"
| summarize turns=count(), emergencies=countif(tobool(customDimensions.emergency)),
            p95_ms=percentile(toint(customDimensions.latency_ms), 95) by tostring(customDimensions.mode), bin(timestamp, 1d)
```

### Still to move to Azure

| Prototype | Azure |
|---|---|
| Streamlit on localhost | Azure Container Apps / App Service (+ a Container Apps Job for `kb_refresh.py`) |
| Local auth (PBKDF2) | Microsoft Entra ID (patients: Entra External ID) |
| Postgres in Docker / SQLite | Azure Database for PostgreSQL Flexible Server |
| `.env` secrets | Azure Key Vault + managed identity |
| Langfuse Cloud | Self-hosted Langfuse on Azure (data residency) |

## Next steps

1. Fill `data/knowledge/ra` with licensed guidelines and drug and lab references, then ingest them.
2. Build an evaluation set (EN/AR/Egyptian questions, emergencies, out-of-scope) and score it in Langfuse.
3. Encrypt PHI columns at rest, add a consent flow, and add a data-retention policy.
4. A validated imaging model (stage 3).
