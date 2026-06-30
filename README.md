# LitEvidence Atlas

LitEvidence Atlas is a domain-neutral workflow for turning papers and local PDFs into a reviewable evidence base. It keeps the pipeline reusable: you choose the field, define the vocabulary, fill in model/API settings, ingest documents, review extracted claims, and browse the resulting evidence graph.

![Demo cover showing the literature shelf concept](docs/images/cover-demo.png)

The screenshots below come from an example demo deck. Treat the field-specific wording inside the images as replaceable sample material; the project files themselves are set up as a domain-neutral template.

## What this package does

![Relationships can be inferred between papers](docs/images/relations-between-papers.png)

1. Collect papers or PDFs for a focused research question.
2. Parse documents into text and structured chunks.
3. Clean, score, and normalize candidate evidence.
4. Extract claims with source spans and confidence labels.
5. Review uncertain terms and claims before reuse.
6. Browse, search, and inspect relations in the local web app.

![A catalog of evidence records rather than a plain file folder](docs/images/catalog-not-folder.png)

![Ten-stage pipeline overview](docs/images/workflow.png)

![Five model-assisted stages and five deterministic stages](docs/images/five-model-stages.png)

## Start locally

Windows:

```powershell
.\Start-LitKb-Local.cmd
```

macOS/Linux:

```bash
./start.sh
```

Then open <http://127.0.0.1:8000>. For a no-API smoke test, keep `LITKB_853_MOCK=1` in `LibKb-main/.env`. For real parsing and extraction, fill the API fields below and restart the app.

![Local start, upload, review, and export flow](docs/images/click-to-start.png)

## Choose your domain first

Before ingesting papers, make the project specific enough to review consistently:

1. Write one research question, for example: "Which methods support outcome X in population Y?"
2. Define inclusion and exclusion rules for papers.
3. List the core entities, methods, outcomes, populations, datasets, and metrics.
4. Decide which relation types matter: affects, measures, supports, contradicts, compares, or associated with.
5. Decide how evidence confidence should be graded in this field.

Edit these files to encode that domain:

- `LibKb-main/domains/local-pdf-run/domain.yaml`
- `LibKb-main/domains/local-pdf-run/glossary.yaml`
- `LibKb-main/domains/local-pdf-run/scoring.yaml`
- `LibKb-main/domains/local-pdf-run/evidence_tiers.yaml`
- `LibKb-main/domains/local-pdf-run/prompts/*.j2`
- `853-main/prompts/evidence_extraction.txt`
- `853-main/contracts/dictionaries.yaml`

## API values to fill

Sensitive values have been replaced with `待补充`. Fill only the services you plan to use in `LibKb-main/.env`:

- `LITKB_LLM_API_KEY`: API key for the OpenAI-compatible chat/model service.
- `LITKB_LLM_BASE_URL`: base URL for that model service.
- `LITKB_LLM_MODEL`: model name used for extraction and analysis.
- `LITKB_EMBEDDING_API_KEY`: API key for the embedding service.
- `LITKB_EMBEDDING_BASE_URL`: embedding endpoint base URL.
- `LITKB_EMBEDDING_MODEL`: embedding model name.
- `LITKB_853_MINERU_API_KEY`: MinerU or PDF parsing API key, if external parsing is enabled.
- `LITKB_853_MINERU_BASE_URL`: MinerU service base URL.
- `OPENAI_API_KEY`: optional fallback if you route directly through OpenAI-compatible tooling.
- `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`: only needed for a Supabase/cloud deployment.
- `JWT_SECRET` or similar secret fields: required only when deploying with authenticated multi-user access.

Do not commit real keys. Keep public templates at `待补充` and use a private local `.env` for operational secrets.

## Recommended workflow

1. Start with mock mode and confirm the web app opens.
2. Replace the generic glossary and dictionaries with your field vocabulary.
3. Add a small pilot batch of 5-10 papers.
4. Review extracted claims and unknown terms.
5. Adjust prompts, scoring, and evidence tiers.
6. Re-run the batch, then scale to the full corpus.
7. Use the Relations view to inspect links between claims, entities, methods, and outcomes.

![Evidence records, supporting claims, reading assistant, and hidden relation analysis](docs/images/hidden-beneath.png)

## Repository layout

- `LibKb-main/`: local web app, domain pack, API configuration, and review interface.
- `853-main/`: evidence extraction, relation building, and backend analysis utilities.
- `docs/images/`: README images and workflow screenshots.
- `Start-LitKb-Local.cmd`, `start.sh`, `stop.sh`: local launch helpers.
