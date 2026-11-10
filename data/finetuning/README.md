# RA terms and idiom tuning seed

`ra_terms_idioms.jsonl` contains 113 original conversational examples in the Hugging Face TRL `messages` format. The examples target terminology, acronyms, colloquial English, Egyptian Arabic/code-switching, test-result overinterpretation, symptoms, diagnosis, treatment, and medication-safety wording.

The question/answer wording is newly written, not copied from source pages. Medical concepts were checked against the source URLs recorded on each row. This is a small seed set, not a clinically validated training corpus; have a rheumatology clinician review it and keep a separate patient/source-level evaluation set before training.

Sources used are MedlinePlus, NIAMS/NIH, CDC, and DailyMed. The data does not reproduce ACR, EULAR, NICE, or WHO guideline text. Their AI reuse or licensing terms may require permission; check the terms for the specific content and intended use before using it in a training run. MedlinePlus content also has mixed rights: its health-topic summaries and medical test information are public domain, while some linked content is copyrighted.

Do not add identifiable patient conversations to this file. Verify medication labels against the current product label before using any related example in production.
