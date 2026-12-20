# User Story Refinement and Acceptance Criteria Generator

> A microservice of **Synapse**, an AI-assisted agile project platform built by research group **J26-SE-309**.

![Status](https://img.shields.io/badge/status-initial%20setup-orange)

## Overview

This service helps refine user stories and generates acceptance criteria for them, so backlog items are clear, complete and testable before they enter a sprint.

Scope, methodology, datasets and models will be documented here as the research progresses.

## Repository Layout

```
User-Story-Refinement-Acceptance-Criteria-Generator/
├── backend/             # FastAPI service the platform calls (port 8002)
│   ├── app/
│   │   ├── main.py      # app setup and /health
│   │   ├── config.py    # settings from environment variables or backend/.env
│   │   ├── db.py        # this component's own PostgreSQL database
│   │   ├── schemas.py   # request and response models (the API contract)
│   │   └── api/v1/      # endpoints
│   ├── tests/
│   └── Dockerfile
├── ml-engine/           # research code: datasets, training, evaluation (package `story_ml`)
│   ├── config/           # safe-to-commit training configuration examples
│   └── src/story_ml/     # inference, retrieval, evaluation and optional LoRA training
├── scripts/              # dataset, training and evaluation command-line tools
└── docker-compose.yml   # this service and its database
```

## Getting Started

Requires Python 3.12, Docker Desktop and Git. Run these in PowerShell from the repository root after cloning.

1. Create a virtual environment and install the backend and ML engine with their test tools:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -e "backend[dev]" -e "ml-engine[dev]"
   ```

2. Start this component's database, then run the API with auto-reload:

   ```powershell
   docker compose up -d postgres
   cd backend
   ..\.venv\Scripts\uvicorn app.main:app --reload --port 8002
   ```

   Open http://localhost:8002/docs for the interactive API documentation.

3. Run the tests and the linter (from `backend/`):

   ```powershell
   ..\.venv\Scripts\python -m pytest
   ..\.venv\Scripts\ruff check .
   ```

This Compose configuration starts PostgreSQL; run the API from `backend/` as shown above.

### Database

This component has its own PostgreSQL database and account. No other component connects to it.

| Setting | Local value |
|---|---|
| Host and port | `localhost:5432` |
| Database | `synapse_db` |
| User / password | `postgres` / `synapse-local` |

The backend uses the existing `synapse_db` schema. Requirements are stored in the existing
`requirements` table (UUID `requirement_id` and `project_id`, title, description, priority,
and `validation_status`); drafts can be edited and then validated or rejected. `validated`
is the approved state. The historical Alembic chain detects this schema and skips its old
parallel refinement-table migrations; it does not create, drop, or replace requirements or
other existing tables.

```powershell
cd backend
..\.venv\Scripts\alembic upgrade head
```

The database settings are read from `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and
`DB_PASSWORD`; direct backend runs load the repository-root `.env` or `backend/.env`
(`backend/.env` takes precedence). Copy `backend/.env.example` to `backend/.env` when
you need a separate backend configuration.
The default local Compose service uses `synapse_db` on `localhost:5442` and the API listens
on `localhost:8002`. PostgreSQL data is persisted in the named `synapse-db-data` volume.
Docker Desktop stores the database files in that named volume, mounted inside the
`synapse-postgres` container at `/var/lib/postgresql/data`; the database is not stored in
the application source folders. To insert a linked demo workflow covering every existing
database table, run this from `backend/`:

```powershell
..\.venv\Scripts\python -m scripts.seed_demo_data --dry-run
..\.venv\Scripts\python -m scripts.seed_demo_data
```

The seed inserts a demo reviewer, project, requirement, context, refinement, generated
story, criteria, quality score, warning, review, revision, and approved-story records. It
uses fixed IDs and `ON CONFLICT DO NOTHING`, so it is safe to rerun and does not update or
delete existing records. The demo reviewer has no password hash and cannot be used to log
in. Add `--dry-run` to verify the inserts and roll them back.
Requirements reference the existing `projects` and `app_users` rows. The refinement API
returns the existing records and leaves their related refinement sessions, story candidates,
acceptance criteria, and approved stories intact. Dataset imports are never automatically
validated:

```powershell
cd backend
..\.venv\Scripts\python scripts\import_requirements.py `
  --input ..\..\Datasets\story-refinement\raw\Story_Refinement_Local_Optimization_500_Records.xlsx `
  --dry-run
..\.venv\Scripts\python scripts\import_requirements.py `
  --input ..\..\Datasets\story-refinement\raw\Story_Refinement_Local_Optimization_500_Records.xlsx
```

The default input is the workbook path shown above when run from `backend/`; use
`--input` for another `.xlsx` or `.csv` file. The importer reads the
`Requirements_500` worksheet and uses `requirement_id`, `project_id`, `title`, and
`validated_requirement`. Project IDs must be UUIDs for existing database projects.
Non-UUID source requirement IDs are mapped deterministically to UUIDs because the existing
table has no external-ID column. Synthetic reference stories and acceptance criteria are
not used as requirement text. `--dry-run` validates without writing. A normal run inserts
new draft rows, skips existing IDs, reports duplicates and invalid rows, and never
downgrades or overwrites existing records.

The API creates requirements as drafts. Use the validation endpoint after review to move
a draft to `validated` (approved) or `rejected`. The database enforces those status values:

```sql
UPDATE requirements
SET validation_status = 'validated', updated_at = NOW()
WHERE requirement_id = '<requirement-uuid>' AND validation_status = 'draft';
```

`GET /api/v1/requirements` returns existing records and accepts optional `project_id` and
`validation_status` filters. `GET /api/v1/projects/{project_id}/requirements` returns a
project's records. The requirements-selection page uses these APIs through the gateway;
it lists database projects for new requirements and displays the actual requirement
statuses, titles, descriptions, and priorities. This schema does not store Component 1
quality scores. Verify records in PostgreSQL with:

```sql
SELECT requirement_id, project_id, title, priority, validation_status
FROM requirements
ORDER BY created_at DESC;
```

Create a draft with `POST /api/v1/requirements`, update draft fields with `PATCH
/api/v1/requirements/{requirement_id}`, and validate/reject it with `PATCH
/api/v1/requirements/{requirement_id}/validation`. The refinement endpoint accepts a UUID
`requirement_id` and returns `404` for missing or unvalidated records.
For example:

```powershell
curl http://localhost:8002/api/v1/requirements
curl -X POST http://localhost:8002/api/v1/refine `
  -H "Content-Type: application/json" `
  -d '{"requirement_id":"<validated-requirement-uuid>"}'
```

### API contract

The baseline endpoints are available under `/api/v1/requirements/generate` and
`/api/v1/requirements/validate`. The baseline is deterministic and marked
`model_version: "deterministic-baseline"`; it always requires human review.
`/api/v1/story-refinement/generate` runs the optional Ollama-backed local model
and persists ranked candidates. Model failures are returned as explicit API
errors rather than silently falling back to a fabricated result.

The shared JSON Schemas live in
[`Synapse-Web/contracts/story-refinement`](https://github.com/J26-SE-309/Synapse-Web/tree/main/contracts/story-refinement);
keep them in sync with `backend/app/schemas.py`.

Additional backend endpoints include:

- `GET /api/v1/stories/{story_id}` and `PUT /api/v1/stories/{story_id}` for retrieval and editing.
- `POST /api/v1/story-refinement/{generation_id}/review` for approval, rejection, or change requests.
- `GET /api/v1/datasets/status` and `GET /api/v1/models/status` for operational status.
- `GET /api/v1/requirements` and `GET /api/v1/requirements/{requirement_id}` for validated
  requirement selection. `GET /` is a simple service liveness response; `/health`,
  `/docs`, and `/openapi.json` are also available at the server root. Refinement run IDs
  are UUIDs.

### Configuration and integration

Copy `backend/.env.example` to `backend/.env`. Set `CORS_ORIGINS` to the
Synapse-Web origin(s), `STORY_LLM_BASE_URL` and `STORY_LLM_MODEL` for Ollama,
`STORY_MODEL_PATH` to the local fine-tuned T5 artifact (by default
`models/story-refinement-model`), and `STORY_DATA_DIR` to the external
`AgilePlatform/Datasets/story-refinement/` folder. The model endpoint loads the
configured artifact once on first use, uses CPU when CUDA is unavailable, and
returns an explicit 503 when the artifact is missing or cannot be loaded.
No API keys are required by this service. The frontend should send the
validated requirement from Component 1, its `requirement_id`, `project_id`,
optional role, and context to `/api/v1/requirements/generate`.

#### Three-model SER workflow

The independent local model API is in `ml-engine/app` and runs on port 8005. Set
`AI_ENGINE_URL=http://localhost:8005` in `backend/.env`; start that API before using the
SER workflow. The authenticated Synapse gateway exposes the component endpoints at
`/api/v1/story-refinement/ai/...`. In the web app, use **Story refinement → Requirements**,
select a validated requirement, then choose **Generate User Stories** to open the
multi-stage workflow.

The workflow generates project context, lets the user edit and confirm a new context
version, generates exactly three candidates, and generates Given/When/Then criteria for
the selected candidate. Story regeneration does not call context generation. Criteria
regeneration retains the selected story. Runs and versions append to the existing
`refinement_sessions`, `generation_runs`, `project_context_documents`, `story_candidates`,
`acceptance_criteria`, `context_retrievals`, and `assumption_warnings` tables; the
integration adds no database migrations. Routes and model-availability caveats are
documented in [`ml-engine/README.md`](ml-engine/README.md).

Through the authenticated gateway, the workflow exposes:

| Method and path | Purpose |
|---|---|
| `GET /api/v1/story-refinement/ai/model-status` | Check whether the inference API is reachable and which generation models are loaded. This check does not download model weights. |
| `GET /api/v1/story-refinement/ai/requirements/{requirement_id}/history?project_id=...` | Return saved sessions, context versions, model runs, candidate versions, criteria, and assumption warnings for a validated requirement. |
| `GET /api/v1/story-refinement/projects/{project_id}/ai/context-documents` | List this project's source documents (SER-generated context versions are excluded). |
| `POST /api/v1/story-refinement/ai/generate-context` | Body: `requirement_id`, `project_id`, the stored `requirement`, and `project_documents`. Returns a new `session_id` and generated `context_id`. |
| `POST /api/v1/story-refinement/ai/confirm-context` | Body: `requirement_id`, `project_id`, `session_id`, source `context_id`, and edited `confirmed_context`. Saves another context version. |
| `POST /api/v1/story-refinement/ai/generate-user-stories` | Body: requirement/project/session/context IDs, requirement, confirmed context, and optional `previous_candidates`. Returns three distinct candidates. |
| `POST /api/v1/story-refinement/ai/select-story` | Save the selected candidate and any edit as a separate version before criteria generation. |
| `POST /api/v1/story-refinement/ai/generate-acceptance-criteria` | Body: requirement/project/session/context IDs, selected `candidate_id`, requirement, confirmed context, and `selected_user_story`. |
| `POST /api/v1/story-refinement/ai/save-acceptance-criteria-edits` | Same selection/context fields plus edited `acceptance_criteria`; stores a new manual version without overwriting model output. |

Use the gateway paths above from the browser so sign-in and project-membership checks
continue to apply. Model timeouts return 504, unavailable model service returns 503, and
malformed model JSON returns 502. The component API has matching OpenAPI definitions at
`http://localhost:8002/docs`.

The workflow displays inference readiness before generation. If the model API cannot be
reached, check `AI_ENGINE_URL` in `backend/.env`, start the FastAPI model service from
`ml-engine` with `python -m uvicorn app.main:app --host 127.0.0.1 --port 8005`, and verify
`http://localhost:8005/health`. Start it only after the configured model files and base
checkpoints are available locally if downloads are not wanted. A reachable service can
still be degraded when model files or their base checkpoints are unavailable; the status
endpoint reports each model independently and never substitutes mock output.

The model service must be able to load both adapters' configured base checkpoints; keep
those base weights available locally or permit Hugging Face downloads. The T5 user-story
checkpoint did load in local inference validation, but its observed output did not satisfy
the strict JSON contract. The API correctly rejects that response with HTTP 502; do not
interpret a loaded model or healthy backend as proof of successful story generation.

### Dataset preparation

The dataset schema is: `record_id`, `requirement_text`, `project_context`,
`role`, `target_user_story`, `acceptance_criteria` (a list of `{id, given,
when, then}` objects), `assumptions`, `source_metadata`, and optional
`annotation_status`. Use JSONL or CSV input:

```powershell
..\.venv\Scripts\python scripts/prepare_dataset.py `
  --input ..\Datasets\story-refinement\raw\Story_Refinement_Local_Optimization_500_Records.xlsx `
  --output-dir ..\Datasets\story-refinement\processed
```

The script writes `quality_report.json`, `provenance.json`, and
reviewed-only `train.jsonl`, `validation.jsonl`, and `test.jsonl`. The included
500-record workbook is synthetic and marked “Needs human review”; it is
processed for pipeline testing but excluded from training splits. It is not
research evidence or a sufficient training dataset. Add only legally usable
public or human-reviewed examples with source and consent/licensing metadata.

The complete external layout is:

```text
Datasets/story-refinement/
├── raw/          # supplied workbooks, CSV and JSONL; never committed
├── processed/    # normalized records and quality reports
├── splits/       # train.jsonl, validation.jsonl and test.jsonl
├── models/       # final model or adapter artifacts
├── checkpoints/  # resumable training checkpoints
├── evaluation/   # experiment CSV results
└── logs/         # training and inference logs
```

### Optional fine-tuning

Fine-tuning is intentionally controlled and does not run from a public API
endpoint. Install the optional dependencies only when reviewed data and
suitable hardware are available:

```powershell
..\.venv\Scripts\python -m pip install -e "ml-engine[training]"
..\.venv\Scripts\python scripts/train_model.py `
  --config ml-engine/config/training.example.json --check-only
```

The readiness check blocks training when reviewed train/validation examples,
licence confirmation, or hardware configuration are missing. Review the
configuration and explicitly add `--confirm` before any training run:

```powershell
..\.venv\Scripts\python scripts/train_model.py `
  --config ml-engine/config/training.example.json --confirm
```

The default model is `google/flan-t5-small`, matching the backend's
encoder-decoder inference path. Training uses the requirement fields as the
input prompt and produces separate target labels in the exact API JSON
contract: `user_story`, `acceptance_criteria`, and
`unsupported_assumptions`. Verify the model licence and hardware suitability
before use. CPU training is disabled by default and, if enabled, is only
suitable for a small experiment. No model has been trained by this repository
yet.

### Research evaluation

Create a JSONL prediction file containing reference fields plus
`predicted_user_story`, `predicted_acceptance_criteria`, optional
`predicted_assumptions`, and optional `latency_ms`, then run:

```powershell
..\.venv\Scripts\python scripts/evaluate_generation.py `
  --input ..\Datasets\story-refinement\splits\test_predictions.jsonl `
  --output ..\Datasets\story-refinement\evaluation\structured-prompt.csv
```

The evaluator reports structural validity, criteria completeness,
unsupported-assumption count, human-review status, and latency where supplied.
Automatic metrics do not prove semantic faithfulness; compare the same held-out
reviewed examples across baseline, structured prompting, and fine-tuned runs,
then add human reviewer ratings.

### Frontend integration

The existing Synapse-Web refinement workspace remains the UI. It can use the
FastAPI service through the gateway by setting this in
`Synapse-Web/.env.local`:

```text
NEXT_PUBLIC_GATEWAY_URL=http://127.0.0.1:8000
NEXT_PUBLIC_STORY_REFINEMENT_API=true
```

With the flag enabled, the current workspace sends validated requirements to
`/api/v1/story-refinement/refine`, displays the returned story and criteria,
and retains the existing editing and review screens. The default remains
`false` so prototype tests and offline demonstrations are not disrupted.

### Data and models

Datasets and trained models are never committed. Keep them in
`AgilePlatform/Datasets/story-refinement/`, next to the repositories (see
[`ml-engine/README.md`](ml-engine/README.md)).

## Synapse Platform Services

| Service | Repository | Type |
|---|---|---|
| Synapse Web | [Synapse-Web](https://github.com/J26-SE-309/Synapse-Web) | Frontend |
| Effort Estimation and Sprint Risk Predictor | [Effort-Estimation-and-Sprint-Risk-Predictor](https://github.com/J26-SE-309/Effort-Estimation-and-Sprint-Risk-Predictor) | Backend + ML engine |
| Requirement Quality and Ambiguity Analyzer | [Requirement-Quality-and-Ambiguity-Analyzer](https://github.com/J26-SE-309/Requirement-Quality-and-Ambiguity-Analyzer) | Backend + ML engine |
| Requirement Traceability Engine | [Requirement-Traceability-Engine](https://github.com/J26-SE-309/Requirement-Traceability-Engine) | Backend + ML engine |
| **User Story Refinement and Acceptance Criteria Generator** | [User-Story-Refinement-Acceptance-Criteria-Generator](https://github.com/J26-SE-309/User-Story-Refinement-Acceptance-Criteria-Generator) | Backend + ML engine |

## Project Lead

- [@Nikeshala22](https://github.com/Nikeshala22)
