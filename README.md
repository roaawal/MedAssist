# MedAssist — bilingual AI healthcare assistant (prototype)

Streamlit + LangGraph app for patients and doctors. It speaks English, Modern Standard Arabic and Egyptian Arabic,
answers from curated medical sources with citations, and runs on Microsoft Azure services.

> ⚠️ Prototype for research and education. It does not diagnose or prescribe. Before it handles real
> patient data it needs a clinical-safety review, a privacy/regulatory review, and evaluated knowledge sources.

**Contents:** [Architecture](#architecture) · [Features](#features) · [Navigation and roles](#navigation-and-roles) ·
[Chat flow](#chat-flow) · [Specialist chats](#specialist-chats) · [Documents and lab results](#documents-and-lab-results) ·
[Appointments and doctor access](#appointments-and-doctor-access) · [Knowledge base](#knowledge-base) ·
[Quick start](#quick-start) · [Run in Docker](#run-in-docker) · [Azure SQL Database](#azure-sql-database) ·
[Azure services](#azure-services) · [Project layout](#project-layout) · [Future work](#future-work)

## Architecture

```mermaid
flowchart TB
    subgraph Users
        direction LR
        P["Patient"]
        D["Doctor"]
        A["Admin"]
    end

    subgraph App["Streamlit app"]
        direction LR
        NAV["app.py<br/>sidebar by role"] --> PAGES["pages/<br/>chats, profile, results, reports,<br/>appointments, hospitals, knowledge base"]
        PAGES --> GRAPH["LangGraph chat graph<br/>graphs/chat.py"]
        PAGES --> DOCS["Document pipeline<br/>documents/"]
    end

    subgraph AIS["AI and search"]
        direction LR
        AOAI["Azure OpenAI<br/>chat + embeddings"]
        SEARCH["Azure AI Search<br/>general / RA / lung indexes"]
        WEB["Trusted websites<br/>Tavily"]
    end

    subgraph DATA["Data"]
        direction LR
        DB[("Database<br/>Azure SQL · Postgres · SQLite")]
        BLOB["Azure Blob Storage<br/>uploads + source originals"]
    end

    subgraph SVC["Other Azure services"]
        direction LR
        DI["Document Intelligence<br/>OCR + layout"]
        MAPS["Azure Maps<br/>nearby hospitals"]
    end

    subgraph OBS["Monitoring"]
        direction LR
        AI["Application Insights"]
        LF["Langfuse"]
    end

    subgraph KB["Knowledge-base refresh, scheduled"]
        direction LR
        SRC["Curated sources<br/>NIAMS, NCI, MedlinePlus,<br/>CDC, NHS, DailyMed…"] --> JOB["kb_refresh.py"]
    end

    Users --> App
    App --> AIS
    App --> DATA
    App --> SVC
    App -.-> OBS
    KB --> AIS
    KB --> DATA
```

Every Azure service has a local stand-in, so the app also runs on a laptop: Chroma instead of AI Search, the
`.uploads/` folder instead of Blob Storage, pypdf + Tesseract instead of Document Intelligence, and Postgres in
Docker or SQLite instead of Azure SQL. Only Azure OpenAI is required.

## Features

**Patients**

| Feature | Where |
|---|---|
| Accounts with a unique patient ID (`PT-XXXXXXXX`), profile, medical history, current medicines | `pages/3_Profile.py` |
| **General Medical Chat**: follow-up questions, answers from the knowledge base (and trusted websites when needed), citations | `pages/1_General_Chat.py` |
| **RA Specialist Chat**: RA knowledge base, labs-aware, guideline-first, clickable joint map for painful / swollen joints | `pages/2_RA_Specialist.py`, `joint_map.py` |
| **Lung Cancer Specialist Chat**: lung knowledge base, explains pathology / biomarker / CT reports, symptom screening | `pages/6_Lung_Cancer.py` |
| Handoff from General chat to the right specialist chat, with a summary of what the patient said | `graphs/chat.py` |
| Emergency escalation in English, Arabic and Egyptian Arabic: warning and nearest hospital first, then the chat goes on | `safety.py` |
| Document uploads in the specialist chats: lab reports, radiology reports, scan images, DICOM (personal tags removed) | `documents/` |
| **My Results**: lab values matched to standard tests, confirmed by the patient, shown over time | `pages/4_My_Results.py`, `labs.py` |
| **Doctor Report**: AI visit-preparation report (EN / AR), plus **Reports from My Doctor** written after visits | `pages/5_Doctor_Report.py` |
| **Appointments**: pick a doctor, a day and a free 30-minute slot; cancel your own request | `pages/6_Appointments.py` |
| **Hospitals**: nearby hospitals by typed place or browser location (not stored) | `pages/7_Hospitals.py` |
| Session memory, long-term memory (distilled facts) and recurring observations across conversations | `memory.py`, `patient_intelligence.py` |
| Egyptian medicine brand names (Cataflam, كتافلام, Tagrisso…) mapped to the generic name | `brands.py` |
| Everyday Egyptian words mapped to the medical term (خشونة → osteoarthritis, ورم → swelling) | `colloquial.py` |
| Medical terms in answers shown in bold with a plain meaning on hover / tap | `glossary_markup.py` |
| Claim check: every cited sentence checked against its source; doubtful ones listed under the answer | `verify.py` |
| Sources list shows only the sources the answer cites; the same fact from two sites shows once, "Also stated by" | `ui.py`, `rag/retriever.py` |
| Language switch (English / العربية) with right-to-left layout | `ui.py`, `i18n.py` |

**Doctors**

| Feature | Where |
|---|---|
| Doctor sign-up (specialty, licence) and Doctor Login | `pages/0_Home.py` |
| **My Availability**: weekly hours per weekday and days off | `pages/11_My_Availability.py` |
| **My Appointments**: confirm or cancel requests, write the post-visit report, mark the visit completed | `pages/10_My_Appointments.py` |
| **Clinical AI Chat**: ask about your own patients' records, documents and reports, plus the knowledge base | `pages/8_Clinical_AI_Chat.py` |
| **Knowledge Base**: read-only search (General / RA / Lung) and the approved source library | `pages/9_Knowledge_Base.py` |

**Admins**: the full **Knowledge Base** page — refresh sources, review and approve pending ones (`pages/9_Knowledge_Base.py`).

## Navigation and roles

```mermaid
flowchart TD
    HOME["Home / sign-in<br/>pages/0_Home.py"]
    HOME -->|Patient Login| PM
    HOME -->|Doctor Login| DM
    HOME -->|Doctor Login, admin account| AM
    HOME -->|Create an account| HOME

    subgraph PM["Patient sidebar"]
        direction TB
        G["General Chat"]
        subgraph SPEC["Specialist chats"]
            RA["RA Specialist"]
            LUNG["Lung Cancer"]
        end
        subgraph MH["My health"]
            PR["Profile"] --- RES["My Results"] --- REP["Doctor Report"] --- APP["Appointments"] --- HOS["Hospitals"]
        end
    end

    subgraph DM["Doctor sidebar"]
        CC["Clinical AI Chat"] --- MA["My Appointments"] --- AV["My Availability"] --- KBD["Knowledge Base, read-only"]
    end

    subgraph AM["Admin sidebar"]
        KBA["Knowledge Base, full"]
    end
```

`app.py` only builds the sidebar (`st.navigation`); each section folds open or closed when its header is clicked.
Pages outside the signed-in role's menu are registered but hidden, so an old bookmark opens the page and its own role
check (`require_role`) explains why it is refused. The sidebar labels follow the language switch on the same click.

## Chat flow

Each message goes through one LangGraph graph (`graphs/chat.py`). The same graph serves the General, RA and Lung
Cancer chats; `mode` decides the prompts and the knowledge base.

```mermaid
flowchart TD
    S([Patient message]) --> SCREEN["screen<br/>language + fixed emergency phrases"]
    SCREEN --> LOAD["load_context<br/>profile, history, memories,<br/>documents in specialist chats"]
    LOAD --> TRIAGE{"triage<br/>route + English search query"}

    TRIAGE -->|"see_doctor, self_care,<br/>everything else"| RET
    TRIAGE -->|small_talk| GEN
    TRIAGE -->|"ra_possible / lung_possible<br/>in General chat"| SCRN["screening questions only"]
    TRIAGE -->|"ra / lung<br/>in General chat"| HAND["handoff<br/>button to the specialist chat"]

    TRIAGE -->|emergency| EM["emergency<br/>warning + nearest hospital first"]
    EM -->|usual case| RET
    EM -->|self-harm| GEN
    EM -->|blocked by Azure filter| ALONE["warning shown alone"]

    RET["retrieve<br/>knowledge base; trusted websites<br/>if results are thin or news is asked"] --> GEN["generate<br/>safety + mode prompt, cited context,<br/>patient's language"]
    SCRN --> GEN
    GEN --> VER["verify<br/>check each cited sentence<br/>against its source"]
    VER --> PERSIST["persist<br/>save messages, citations, flags;<br/>long-term memory in the background"]
    HAND --> PERSIST
    ALONE --> PERSIST
    PERSIST --> E([Answer shown])
```

- **screen**: detects English / Modern Standard Arabic / Egyptian Arabic and matches fixed emergency phrases, with no
  network calls. A matched phrase cannot be overruled by the model.
- **load_context**: profile, medical history, long-term memories, recurring observations, recent messages and the RA
  cues noted earlier. Uploaded documents are loaded in the RA and lung cancer chats.
- **triage**: one model call returning the route (`emergency`, `ra`, `ra_possible`, `lung`, `lung_possible`,
  `see_doctor`, `self_care`, `small_talk`), the RA cues seen so far and a standalone English search query. Egyptian
  brand names and everyday words are passed in as hints, so the search uses the medical terms.
- **emergency**: the warning and the nearest-hospital link come first; then one follow-up on how urgent it is and
  what to do while getting help (for self-harm: a supportive reply, no search).
- **handoff**: when the patient's own symptoms may be RA or lung cancer, or they say they have it, General chat offers
  a button that opens the specialist chat, starting with a summary. Offered once per conversation and specialty.
  General questions about these illnesses are still answered in General chat.
- **screening** (`ra_possible`, `lung_possible`): General chat asks a few screening questions and advises seeing a
  doctor; it never says "cancer" first.
- **small_talk**: a greeting or thanks gets a short reply, with no search, no sources and no memory call.
- **retrieve**: searches the chat's knowledge base (`RETRIEVAL_K` chunks). Trusted websites are searched too when the
  knowledge base returns fewer than 2 results or the patient asks for current information.
- **generate**: safety prompt, mode prompt, language instruction and numbered sources; answers in the patient's
  Arabic variant with the English term in parentheses.
- **verify**: one extra model call checks each cited sentence ([1], [2, 3]) against its source. Doubtful sentences
  are corrected once (`CLAIM_REVISE_ENABLED`) and those still doubtful are listed under the answer. A failed check
  never blocks the answer.
- **persist**: saves both messages with citations and flags, then extracts long-term memory facts in the background.

### Arabic questions against an English knowledge base

```mermaid
flowchart LR
    Q["عندي خشونة في ركبتي<br/>Egyptian Arabic"] --> H["colloquial_terms.json<br/>خشونة → osteoarthritis"]
    H --> R["triage rewrites it<br/>osteoarthritis knee pain"]
    R --> KB["English knowledge base<br/>keyword + vector + semantic"]
    KB --> A["Answer in Egyptian Arabic<br/>with English terms in parentheses"]
```

Everyday words are where translation goes wrong (خشونة is osteoarthritis, *not* RA; ورم is swelling, *not* a
tumour), so `data/colloquial_terms.json` maps them to the medical term. Matching ignores diacritics, hamza forms,
ة/ه and attached ال/و/ب/ف/ك/ل. Clinicians can add entries without code changes.

## Specialist chats

### Rheumatoid arthritis (RA)

- Answers from the RA knowledge base, guidelines and drug labels first.
- **Joint map**: the patient clicks painful and swollen joints; they are sent with the next message.
- **Evidence summary** for the patient: what points toward RA, what points against, and what is missing — never a
  verdict. The ACR/EULAR 2010 score is computed by code and appears only in the visit-preparation report the
  patient takes to the doctor, never in the chat.
- Uses the patient's confirmed lab values (RF, anti-CCP, CRP, ESR…) and radiology findings.

### Lung cancer

- **Who reaches it.** Triage has two lung routes:
  - `lung`: the patient has lung cancer, is being investigated for it (nodule, mass, biopsy, PET), is in treatment,
    or shares their own report → General chat shows a handoff card.
  - `lung_possible`: their own suspicious chest symptoms (cough of 3+ weeks especially in smokers, blood-streaked
    sputum, hoarseness, recurring chest infections, weight loss with chest symptoms) → General chat asks up to two
    screening questions and advises seeing a doctor soon.
- **Reports.** Files sent with the + button are saved to the patient's records. Their text (pathology, biomarkers
  such as EGFR / ALK / PD-L1, CT reports) is explained in plain words; the chat does not stage the cancer, estimate
  prognosis, or read scan images.
- **Safety.** Fever or shivering during chemotherapy is a fixed emergency phrase (`cancer_treatment` in `safety.py`,
  English and Arabic). Triage also treats large haemoptysis, face/neck swelling with breathlessness, spinal cord
  compression signs and severe immunotherapy side effects as emergencies.
- **Knowledge base**: [data/sources/lung_cancer_sources.csv](data/sources/lung_cancer_sources.csv) — NCI PDQ patient
  pages, MedlinePlus, CDC, NCI side-effect pages and DailyMed labels; NHS after review; American Cancer Society,
  Cancer Research UK and NCCN patient guidelines as links only.

### Egyptian medicine brand names

Patients name the box ("كتافلام", "Brufen", "تاجريسو"). [data/egypt_brands.json](data/egypt_brands.json) maps each
brand (Latin and Arabic spellings) to its generic name. `brands.py` finds them in the message (whole words; the
longest name wins, so "Depo-Medrol" is not also "Medrol") and:

- adds the generic name to the triage hints, so the search uses it;
- tells the answer to name both, say the generic is what the brand *usually* contains, and suggest confirming with
  the pharmacist;
- annotates the profile's current medicines ("Humira 40 mg (usually adalimumab)").

Every entry is marked `"verified": false` until a pharmacist checks it. Brands are added by editing the JSON.

## Documents and lab results

```mermaid
flowchart TD
    U["Patient uploads a file<br/>in the RA or lung chat"] --> DICOM{"DICOM?"}
    DICOM -->|yes| STRIP["remove personal tags"]
    DICOM -->|no| STORE
    STRIP --> STORE["store<br/>Blob Storage or .uploads/"]
    STORE --> TEXT["read the text<br/>Document Intelligence,<br/>else pypdf / Tesseract"]
    TEXT --> TYPE{"detect type"}
    TYPE -->|lab report| LAB["extract values, match<br/>to standard tests"]
    TYPE -->|radiology report| RAD["extract findings,<br/>plain explanation"]
    TYPE -->|scan image| IMG["stored and shown only"]
    TYPE -->|other| OTH["stored, readable"]
    LAB --> CONF["patient confirms<br/>the values"] --> TS["My Results:<br/>time series"]
    LAB & RAD & OTH --> CHAT["text available<br/>to the specialist chat"]
```

If Document Intelligence fails, local extraction is used instead, so an upload is never lost. Lab values count only
after the patient confirms them.

## Appointments and doctor access

A doctor sees a patient's records only after confirming an appointment with them.

```mermaid
sequenceDiagram
    actor Doc as Doctor
    participant App as MedAssist
    actor Pat as Patient

    Doc->>App: My Availability: weekly hours, days off
    Pat->>App: Appointments: choose doctor, day, free 30-min slot, reason
    App-->>Doc: My Appointments: pending request<br/>(name, patient ID, time, reason only)
    Doc->>App: Confirm
    App->>App: status = confirmed, doctor assigned to patient
    Note over Doc,App: Records, documents and Clinical AI Chat<br/>are now open for this patient
    Doc->>App: Post-visit report (diagnosis, findings, plan, follow-up)
    App-->>Pat: Doctor Report page: Reports from My Doctor (view, download)
```

- A slot taken by another booking is not offered again; time off removes the whole day.
- Only the booked doctor can confirm, cancel or complete an appointment.
- Notes and prescriptions are per doctor: another doctor does not see them.
- Known gap: cancelling a confirmed appointment does not remove the access again, because an access granted by an
  appointment can't yet be told apart from one granted by an admin.

## Knowledge base

Three knowledge bases, each in its own index: RA and Lung Cancer are built from curated source registries
(`data/sources/ra_sources.csv`, `data/sources/lung_cancer_sources.csv`); General is built from files in
`data/knowledge/general/` with `python scripts/ingest.py general`.

```mermaid
flowchart TD
    CSV["registry CSV<br/>data/sources/"] --> FETCH["fetch<br/>robots.txt, 2 s per host,<br/>ETag / If-Modified-Since"]
    FETCH --> EXT["extract<br/>web page → Markdown, PDF,<br/>DailyMed label XML"]
    EXT --> CHG{"text changed?"}
    CHG -->|no| SKIP["keep the current version"]
    CHG -->|yes| VER["new version<br/>original kept in Blob"]
    VER --> GATE{"reuse policy"}
    GATE -->|ingest| IDX["chunk per section + topic tag<br/>→ Azure AI Search / Chroma"]
    GATE -->|ingest_after_review| REV["pending until<br/>an admin approves"]
    REV --> IDX
    GATE -->|link_only| LINK["text never stored;<br/>link shown as Further reading"]
```

| Registry value | Policy | What happens |
|---|---|---|
| `likely-yes` (US government: NIAMS, NCI, MedlinePlus, CDC, DailyMed) | `ingest` | Fetched, versioned, indexed automatically |
| `verify` (NHS, WHO, NICE) | `ingest_after_review` | Stored as *pending*; indexed only after a reviewer approves |
| `link-out` (Mayo, ACR patient page, Arthritis Foundation, ACS, CRUK, NCCN) | `link_only` | Text is never stored; the link is checked and shown |

- **Chunk metadata**: specialty, topic (symptoms, lab_tests, medications, medication_safety…), section, source code,
  publisher, title, URL, doc type, audience, language, publication date, last crawl date, version.
- **Retrieval**: hybrid keyword + vector search, reordered by the semantic ranker on Azure; a small boost for
  guidelines and labels; at most 2 chunks per URL. Chunks from different sites that say the same thing are folded
  into one, with the other publisher shown as "Also stated by".
- **Refresh**: `kb_refresh.py` reads every registry (`--registry` limits it to one). Guidelines and drug labels are
  rechecked every 7 days, patient pages every 30; an unchanged page costs one conditional request. When a DailyMed
  label changes, the old one is retired and removed from the index.
- **Manual files**: sources that block bots (ACR 2021, EULAR 2022 guidelines, StatPearls) can be downloaded into
  `data/knowledge/<kb>/`, described in `sources.json`, and loaded with `python scripts/ingest.py ra`.
- Source codes are unique across registries: RA uses `S…`, lung cancer `L…`.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env                                 # fill in the Azure OpenAI settings
python scripts/check_env.py --ping                     # which services are set and whether each answers (no keys printed)
docker compose up -d db                                # Postgres on port 55432 (Docker Desktop must be running)
python scripts/init_db.py                              # creates missing tables; run again after pulling new tables
python scripts/seed_demo.py                            # demo patient, doctor, admin → .demo_credentials
python scripts/create_doctor.py                        # optional: one more doctor account (asks for the details)
python scripts/kb_refresh.py --all                     # fetch + index the knowledge bases
python scripts/kb_review.py list                       # then approve 'verify' sources (or use the Knowledge Base page)
python scripts/ingest.py general                       # the General knowledge base from data/knowledge/general/
streamlit run app.py
```

- **Sign in**: patients on the **Patient Login** tab; doctors and admins (`admin@demo.test`) on the **Doctor Login** tab.
- **Database**: Azure SQL when `AZURE_SQL_SERVER` is set, otherwise `DATABASE_URL` (Postgres in Docker), otherwise a
  local SQLite file. Tests always use SQLite.
- `streamlit run app.py` does **not** refresh the knowledge base: run `kb_refresh.py` on a schedule, or use the
  Knowledge Base page as admin.
- **Tests**: `pytest` (no keys or network needed: the model, the websites and the vector store are faked).
- **Evaluation** (real model calls): `python scripts/eval_run.py` scores routing, search and cited claims;
  `python scripts/eval_versus.py` compares MedAssist with plain GPT on the same questions. See
  [data/eval/README.md](data/eval/README.md).

**Useful settings** (all in `.env.example`, all optional):

| Setting | In `.env.example` (if unset) | Effect |
|---|---|---|
| `CLAIM_CHECK_ENABLED` / `CLAIM_REVISE_ENABLED` | true / true (true / false) | Check cited sentences against their sources; correct doubtful ones once |
| `RETRIEVAL_K` | 5 | Chunks sent to the model per answer |
| `RETRIEVAL_DEDUP` | true (false) | Fold the same fact from two sites into one source |
| `TERM_EXPLAIN_ENABLED` | true | The model explains the medical terms it used (false: glossary terms only) |
| `TAVILY_API_KEY` | empty | Trusted-website search; without it the chat uses the knowledge base only |
| `APPLICATIONINSIGHTS_CONNECTION_STRING`, `LANGFUSE_*` | empty | Telemetry and tracing, off when empty |

## Run in Docker

One image runs both the app and the knowledge-base refresh job. No secrets are baked in: `.env` is shared
read-only, and inside the container the database is reached through `host.docker.internal`.

```powershell
docker compose up -d db
docker build -t medassist .
docker run --rm -v "${PWD}\.env:/app/.env:ro" -e DATABASE_URL=postgresql+psycopg://medassist:medassist@host.docker.internal:55432/medassist -p 8501:8501 --name medassist medassist
```

The app is then at http://localhost:8501. With Azure SQL, leave out `-e DATABASE_URL=...`. The refresh job is the
same `docker run` with `python scripts/kb_refresh.py` added at the end (and no `-p`). The image includes Tesseract
(English + Arabic) and the ODBC driver for Azure SQL.

## Azure SQL Database

**1. Create the database** (Azure portal → *SQL databases* → *Create*):

- Server: *Create new*, a unique name (→ `<name>.database.windows.net`), the same region as the other services.
  Authentication method: **Use SQL authentication**, with a server admin login and a strong password.
- Database name: `medassist`. Compute: *General Purpose – Serverless* is the cheapest to start with (it pauses when
  idle; the first page load after a pause can take up to a minute while it resumes).
- Networking: *Public endpoint*. Turn on **Allow Azure services and resources to access this server** (for the app
  on Azure) and **Add current client IP address** (for your machine).

**2. Create a login for the app** instead of using the server admin. In the portal open the database →
*Query editor*, sign in as the admin, and run (choose your own password):

```sql
CREATE USER medassist_app WITH PASSWORD = '<strong password>';
ALTER ROLE db_ddladmin ADD MEMBER medassist_app;   -- lets init_db.py create and update the tables
ALTER ROLE db_datareader ADD MEMBER medassist_app;
ALTER ROLE db_datawriter ADD MEMBER medassist_app;
```

**3. Install the ODBC driver** on your machine: *Microsoft ODBC Driver 18 for SQL Server* (17 also works). The Docker
image already has it.

**4. Fill in `.env`** (`AZURE_SQL_SERVER`, `AZURE_SQL_DATABASE`, `AZURE_SQL_USER`, `AZURE_SQL_PASSWORD`; see
`.env.example`), then:

```bash
python scripts/check_env.py --ping   # "Database  Azure SQL (...)" and "connected"
python scripts/init_db.py            # creates the tables
python scripts/seed_demo.py          # optional demo accounts
python scripts/kb_refresh.py --all   # the knowledge-base registry lives in the database too
```

Text columns are `NVARCHAR` on SQL Server, so Arabic is stored as written.

## Azure services

| Service | Used for | Settings | Local fallback |
|---|---|---|---|
| **Azure OpenAI** | Chat model + embeddings | `AZURE_OPENAI_*` | None (required) |
| **Azure AI Search** | Knowledge-base retrieval | `VECTOR_BACKEND=azure_search`, `AZURE_SEARCH_*` | Chroma |
| **Azure Maps** | Hospital search and geocoding | `AZURE_MAPS_SUBSCRIPTION_KEY` | Not configured |
| **Azure Blob Storage** | Patient uploads (`patient-documents`) and source originals (`knowledge-sources`) | `STORAGE_BACKEND=azure_blob`, `AZURE_STORAGE_*` | `.uploads/` folder |
| **Azure AI Document Intelligence** | OCR + layout for uploads (scanned labs, photos, Arabic) and guideline PDFs | `AZURE_DOCINTEL_*` | pypdf + Tesseract |
| **Azure SQL Database** | Accounts, conversations, documents, appointments, KB registry | `AZURE_SQL_*` | Postgres / SQLite |
| **Application Insights** | Requests, dependencies, exceptions, custom events | `APPLICATIONINSIGHTS_CONNECTION_STRING` | off |

**Authentication.** Each service uses its key when set. With `AZURE_USE_ENTRA_ID=true` and the key left empty, the
app signs in with Microsoft Entra ID (`DefaultAzureCredential`): a managed identity in Azure, `az login` on your
machine. Roles the identity needs:

| Resource | Role |
|---|---|
| Azure OpenAI | Cognitive Services OpenAI User |
| AI Search | Search Index Data Contributor + Search Service Contributor (to create the index) |
| Storage account | Storage Blob Data Contributor |
| Document Intelligence | Cognitive Services User |

The Azure Maps key is used only by server-side requests; it never reaches the browser.

**AI Search indexes** (`medassist-general-kb`, `medassist-ra-kb`, `medassist-lung-kb`) are created on the first
refresh. Chunks are found by combined keyword and vector search, then reordered by the semantic ranker
(`AZURE_SEARCH_SEMANTIC_RANKER=true`; needs the Basic tier or higher). `topic`, `specialty`, `source_code`,
`doc_type`, `audience` and `language` are filterable. If you change the embeddings deployment, delete the indexes and
run `python scripts/kb_refresh.py --all` again. The ranker never takes search down: on a timeout the hybrid results
are kept, and if Azure refuses the request (e.g. the Free plan's monthly quota) the search runs once without it
(`semantic_ranker_fallback` event).

**Document Intelligence** (`prebuilt-layout`, Markdown output) keeps headings and tables, which helps lab-value
extraction and chunking. Unchanged guideline PDFs are recognised by their hash and not analysed again.

**Application Insights.** Role names `medassist-web` (Streamlit) and `medassist-kb-job` (refresh). Custom events:

| Event | Dimensions |
|---|---|
| `chat_turn` / `chat_turn_failed` | mode, language, emergency, emergency_categories, specialist_suggested, sources_kb, sources_web, sources_corroborating, claims_total, claims_supported, latency_ms |
| `document_processed` | kind, content_type, status, engine, pages |
| `kb_refresh` / `kb_source_error` | counts per outcome, duration, source code |
| `semantic_ranker_fallback` | reason, status, index |

```kusto
customEvents | where name == "chat_turn"
| summarize turns=count(), emergencies=countif(tobool(customDimensions.emergency)),
            p95_ms=percentile(toint(customDimensions.latency_ms), 95) by tostring(customDimensions.mode), bin(timestamp, 1d)
```

**Privacy.** Telemetry never contains message text, document contents, names, emails or patient codes. Blob names are
random IDs, and hospital-search calls (which carry the place a patient typed) are left out of dependency tracking.
Prompts and answers reach Langfuse only when `LANGFUSE_CAPTURE_CONTENT=true`; otherwise they are sent as `[redacted]`.

## Project layout

```
app.py                     Sidebar navigation by role (st.navigation)
pages/
  0_Home.py                Sign-in (Patient / Doctor / Create an account) and home
  1_General_Chat.py        General Medical Chat
  2_RA_Specialist.py       RA Specialist Chat
  6_Lung_Cancer.py         Lung Cancer Specialist Chat
  3_Profile.py, 4_My_Results.py, 5_Doctor_Report.py, 6_Appointments.py, 7_Hospitals.py   Patient pages
  8_Clinical_AI_Chat.py, 10_My_Appointments.py, 11_My_Availability.py                      Doctor pages
  9_Knowledge_Base.py      Admin (full) and doctors (read-only)
scripts/                   init_db, seed_demo, create_doctor, check_env, kb_refresh, kb_review, ingest, eval_run, eval_versus
src/medassist/
  config.py                Settings (.env)
  db/                      SQLAlchemy models, session, repository
  auth.py                  Password hashing, roles, can_access_patient()
  ui.py, i18n.py           Shared page parts, chat UI, language switch, EN / AR strings
  graphs/                  LangGraph chat graph + prompts
  safety.py                Emergency phrases and safety prompt
  llm.py, azure_auth.py    Azure OpenAI chat and embeddings, Entra ID
  rag/                     Vector store (Chroma | Azure AI Search), retrieval
  kb/                      Knowledge-base pipeline: registry → fetch → extract → version → review → index
  tools/                   Web search, glossary, hospitals
  documents/               Upload storage and processing, Document Intelligence
  reports/                 Visit-preparation report
  memory.py, patient_intelligence.py   Long-term memory and recurring observations
  verify.py                Claim check
  brands.py, colloquial.py, glossary_markup.py   Egyptian brands, everyday words, term hovers
  labs.py, evidence.py, joint_map.py   Lab values, RA evidence summary, joint map
  geolocation.py           Browser location for the hospital search
  observability.py         Langfuse + Application Insights
  evals/                   Evaluation set and scoring
data/
  sources/                 Knowledge-base registries (RA, lung cancer)
  knowledge/               General KB files and manually added RA files + sources.json
  egypt_brands.json, colloquial_terms.json, glossary.json
  eval/                    Evaluation questions and results
Dockerfile, docker-compose.yml   App / refresh-job image; Postgres for local use
```

## Future work

**Voice.** Many patients would rather send a voice note than type.

- **Voice input in Egyptian Arabic.** The patient records a question and Azure AI Speech turns it into text; it
  supports Egyptian Arabic (`ar-EG`), Modern Standard Arabic and English. The text goes through the same chat flow,
  so the emergency check, routing and citations stay the same. The patient sees the transcript and can correct it
  before sending, because a misheard medicine name or dose matters.
- **Spoken replies.** The answer is read aloud with Azure neural text-to-speech in an Egyptian Arabic voice, or in
  Modern Standard Arabic or English to match the conversation. The text, sources and any emergency warning still
  show on screen; an emergency warning is spoken first.
- **Voice commands.** Short spoken commands ("افتح نتايج التحاليل", "open my appointments", "احجز ميعاد") open the
  matching page, only among the pages the signed-in role can already see.
- Recordings are not stored by default, and audio never goes into telemetry.

**Egyptian brand names.** A pharmacist checks every entry against the Egyptian Drug Authority register; the list grows
to more brands and spellings; once voice input exists, brand names go into the speech recogniser's phrase list.

**Platform.**

| Today | Next |
|---|---|
| Streamlit on localhost / Docker | Azure Container Apps (+ a Container Apps Job for `kb_refresh.py`) |
| Local sign-in (PBKDF2) | Microsoft Entra ID (patients: Entra External ID) |
| `.env` secrets | Azure Key Vault + managed identity |
| Langfuse Cloud | Self-hosted Langfuse on Azure (data residency) |

**Data protection.** Encrypt patient columns at rest, add a consent flow and a data-retention policy, and remove a
doctor's access when the confirmed appointment that granted it is cancelled.
