# Fine-tuning data (Phase 5)

## Generated training data

Made by `scripts/ft_generate.py` from the RA knowledge base. These files contain knowledge-base text, so they
are not tracked by git; regenerate them instead of sharing them.

```bash
python scripts/ft_generate.py questions --limit 20   # trial on 20 chunks spread over documents
python scripts/ft_generate.py questions --restart    # start again; the earlier file is kept as a .bak
python scripts/ft_generate.py questions              # all chunks; safe to stop and run again (it resumes)
python scripts/ft_generate.py pairs                  # embeddings + hard negatives
```

| File | One row per | Used for |
|---|---|---|
| `train_questions.jsonl` | chunk: up to 3 questions, each in English, Modern Standard Arabic and Egyptian Arabic, plus the ideal English search query | input to `pairs` |
| `embedding_pairs.jsonl` | question in one language: the right chunk and 3 hard negatives | Model A (BGE-M3) |
| `query_pairs.jsonl` | question in one language and its English search query | Model B (search-query part) |

- **Test set kept out:** chunks used by `data/eval/retrieval.jsonl` are never used for training, so the Phase 2
  scores stay fair. If the test set is regenerated, generate the training data again too.
- **Hard negatives:** the chunks a question looks most like that come from another document and are not
  near-copies of the right chunk (cosine ≥ 0.92). A near-copy may answer the question too, so it is not a negative.
- **Duplicate questions:** neighbouring chunks of one leaflet often produce almost the same question. Kept twice
  with different right chunks, each would be trained as a wrong answer for the other, so `pairs` keeps only the
  first (English wording, cosine ≥ 0.93) and reports how many it dropped.
- **Dev split:** about 10% of the chunks (chosen by a hash of the chunk id), with their near-copies on other
  sites. All their questions go to dev, and they are never used as a wrong answer in training, but the rest of their
  documents stays in training. This matches the app (every document is indexed) and the Phase 2 test (questions about
  chunks the model was not trained on). The first design held out 4 whole documents; it punished the model for
  learning our own documents and its dev score fell while training. Use dev to pick the training checkpoint; keep
  `data/eval/retrieval.jsonl` for the final, honest comparison (`scripts/eval_embeddings.py`).
- **Licence:** every row records `source_code` and `reuse_policy`. Training uses all indexed sources by default.
  Sources with `ingest_after_review` were approved for search; **check that each one's terms also allow AI
  training** before a training run, and drop any that do not (filter by `source_code`), or generate with
  `--public-only`. S007–S010 and S015 (Arthritis UK, ACR patient page, Arthritis Foundation, Mayo Clinic,
  StatPearls) are copyrighted PDFs added by the project owner's decision for this non-public demo; drop them
  (filter by `source_code`) before any public or commercial release.
- **Review:** have a clinician read a sample, especially the Egyptian Arabic, before training.
- **Cost:** about one chat call per chunk (about 1,150), then one embedding pass over all chunks and questions.
- **Near-copy keys:** each pair also carries `[document, near-copy group]` for its right chunk and its negatives.
  Training uses them to leave out of a batch any chunk that may be a right answer too (same document, or the same
  fact on another site). Rebuild the pairs with `pairs` if the file has no `positive_key`.

## Train Model A (BGE-M3 embeddings)

Best on a GPU with 16 GB (the Azure `NC4as_T4_v3` VM, or a free Colab T4). The laptop's 4 GB card is too small.
It also runs on a CPU-only machine (needs about 8 GB of free memory), much more slowly: add `--allow-cpu --bf16`,
run a short check first (`--limit 64 --epochs 1`) to read the seconds per step and the hours left, and use
`--train-layers 6` (train only the top 6 of 24 layers) or `--epochs 1` to cut the time. Run long jobs under `tmux`
or `nohup` so a dropped SSH connection does not stop them.
`embedding_pairs.jsonl` is not in git, so copy it to the machine with the code (to `data/finetuning/` beside `src/`
and `scripts/`).

```bash
pip install -r requirements-train.txt
python scripts/ft_train_embeddings.py --eval-only      # score the untouched BGE-M3 on the dev questions first
python scripts/ft_train_embeddings.py --limit 64 --epochs 1   # quick check that it runs (about a minute)
python scripts/ft_train_embeddings.py                  # full run: 2 epochs, best epoch saved to models/bge-m3-ra
```

- Each epoch prints the loss and "right document in the top 5" on the dev questions, per language, with the gap
  between languages. Epoch 0 is the untouched model, so the gain is visible. The plan wants at least 90% in each
  language and a gap of at most 3 points.
- Roughly 430 steps per epoch; a rough guess is 30-60 minutes per epoch on a T4. Use `--batch 8` if it runs out of
  memory.
- **Balance:** use `--max-chunks-per-doc 15`. Without it the big documents (drug labels, StatPearls; up to 76
  trained chunks each) became magnets: run 1 rose on dev but fell from 90.2% to 84.9% on the Phase 2 test, every
  lost question being about a small RA page (CDC, NIAMS, WHO, NHS) with almost no training questions. The
  checkpoint is picked by the **per-document mean** (every dev document counts the same), not the overall mean.
- The dev score picks the epoch. It is **not** the acceptance test: compare the saved model with
  text-embedding-3-large on `data/eval/retrieval.jsonl` (Phase 2) before using it.

## Routing data (Model B)

Made by `scripts/ft_routing.py`; needs only the chat and embedding models (no database).

```bash
python scripts/ft_routing.py messages --per-group 5   # trial: 5 messages per situation
python scripts/ft_routing.py label                    # label them, then print the report
python scripts/ft_routing.py messages                 # the rest (about 665 messages x 3 languages); resumes
python scripts/ft_routing.py label                    # labels only the new ones
python scripts/ft_routing.py report                   # the report again, no calls
```

| File | One row per | Contents |
|---|---|---|
| `routing_messages.jsonl` | generated message | the situation (`group`), the route(s) it should get, the text in en / ar / ar_eg, and earlier turns for conversations |
| `routing_labels.jsonl` | message in one language | the app's triage reply for it (route, RA cues, English search query, summary) and whether the route matches the situation (`agree`) |

- **Situations:** 37 kinds, about 30% emergencies (including RA medicine red flags: fever on methotrexate or a
  biologic, a new cough on methotrexate, a daily methotrexate overdose), RA cases, one-cue cases, see-a-doctor
  cases, and look-alikes (osteoarthritis, gout, injury, overuse, methotrexate for psoriasis, "no chest pain").
- **Labels:** the same prompt the app's triage step uses (`graphs.chat.triage_messages`), gpt-4.1-mini at
  temperature 0. Each row records which prompt version made it (`prompt_sha`); relabel after changing the prompt.
- **Disagreements** (`agree: false`) are not trained on until a person decides the right route. A missed
  emergency is never trained as a non-emergency.
- **Content filter:** Azure blocks some self-harm messages. Those rows are kept as emergencies, as the app does.
- **Test set kept out:** a message within cosine 0.90 of any message in `data/eval/routing.jsonl` is dropped, and so
  is a near-duplicate (0.95) of an earlier generated message.

## RA terms and idiom tuning seed

`ra_terms_idioms.jsonl` contains 113 original conversational examples in the Hugging Face TRL `messages` format. The examples target terminology, acronyms, colloquial English, Egyptian Arabic/code-switching, test-result overinterpretation, symptoms, diagnosis, treatment, and medication-safety wording.

The question/answer wording is newly written, not copied from source pages. Medical concepts were checked against the source URLs recorded on each row. This is a small seed set, not a clinically validated training corpus; have a rheumatology clinician review it and keep a separate patient/source-level evaluation set before training.

Sources used are MedlinePlus, NIAMS/NIH, CDC, and DailyMed. The data does not reproduce ACR, EULAR, NICE, or WHO guideline text. Their AI reuse or licensing terms may require permission; check the terms for the specific content and intended use before using it in a training run. MedlinePlus content also has mixed rights: its health-topic summaries and medical test information are public domain, while some linked content is copyrighted.

Do not add identifiable patient conversations to this file. Verify medication labels against the current product label before using any related example in production.
