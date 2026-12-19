# ML engine: User Story Refinement and Acceptance Criteria Generator

Research code for this component: preparing datasets, training and evaluating models.
The API in [`../backend`](../backend) loads the trained models to serve results to the platform.

## Implemented engine

- **Project-context retrieval:** project-scoped TF-IDF/cosine retrieval over supplied stories, criteria, glossary entries, business rules and requirements.
- **Generation:** an Ollama-compatible local HTTP client generates structured JSON candidates.
- **Quality optimisation:** deterministic INVEST, clarity, completeness, testability, consistency, context relevance and acceptance-criteria coverage heuristics rank valid candidates.
- **Unsupported-assumption detection:** generated story/criterion outcomes are compared with explicit requirement/context evidence; lexical similarity is not treated as proof.
- **Evaluation:** compare against baseline LLM prompting with automated measures and expert ratings.

The engine does not call cloud services. `STORY_LLM_BASE_URL`, `STORY_LLM_MODEL`,
`STORY_LLM_TIMEOUT_SECONDS`, and `STORY_CANDIDATE_COUNT` configure the local provider.
Model failures and malformed JSON raise explicit errors; no placeholder or cloud fallback is used.
Quality scores are documented heuristics and require research validation against expert ratings.

The main entry point is `story_ml.pipeline.refine_requirement`. It returns a structured
`RefinementResult` with retrieved source references, ranked candidates, the best candidate
when one passes validation, risks, and model metadata.

## Layout

```
ml-engine/
├── src/story_ml/   # reusable code: data loading, features, models, evaluation
├── notebooks/        # exploration only; move anything reusable into src/
└── tests/
```

## Data and models

Never commit datasets or trained models. Keep them in `AgilePlatform/Datasets/story-refinement/`, next to the
repositories; `story_ml.config.DATA_DIR` points there (override it with the `STORY_DATA_DIR` environment variable).

## Adding libraries

Add what you need (for example `transformers`, `sentence-transformers`, `torch`) to `dependencies` in
`ml-engine/pyproject.toml`, then reinstall from the repository root:

```powershell
.venv\Scripts\python -m pip install -e "ml-engine[dev]"
```

## FastAPI model service

The local inference API is in `ml-engine/app/` and loads these artifacts independently:

- `models/project_context_model/`: PEFT/LoRA adapter for `Qwen/Qwen2.5-3B-Instruct` (`CAUSAL_LM`).
- `models/flan_t5_user_story_model/`: complete encoder-decoder T5 checkpoint.
- `models/acceptance-criteria-model/`: PEFT/LoRA adapter for `google/flan-t5-base` (`SEQ_2_SEQ_LM`).

The adapter directories contain their adapter weights and tokenizers, not the base-model
weights. Unless those base models are already cached, the service needs Hugging Face Hub
access on first startup. Set `MODEL_LOCAL_FILES_ONLY=true` to prohibit downloads; missing
base weights are then reported by `/health` rather than replaced with another model.
The adapters are applied to their configured base models by PEFT. Do not copy the
fine-tuned user-story checkpoint over either adapter's base model.

Create and activate a virtual environment in PowerShell:

```powershell
Set-Location D:\AgilePlatform\User-Story-Refinement-Acceptance-Criteria-Generator\ml-engine
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For a CPU-only host, set `MODEL_DEVICE=cpu` in `.env`; `auto` selects CUDA when PyTorch
reports a compatible GPU, otherwise CPU. The three models remain in memory after startup.
The service is independent of PostgreSQL and can be run on port 8005 so the existing
Synapse gateway can remain on port 8000:

```powershell
python -m uvicorn app.main:app --reload --port 8005
```

Open `http://127.0.0.1:8005/docs` to exercise the API. `GET /health` reports each model's
load state and returns HTTP 503 while any model is unavailable. The generation routes are:

- `POST /ai/generate-context`: `requirement_id`, `requirement`, and `project_documents`
  (each document has `content` and optional title/reference fields).
- `POST /ai/generate-user-stories`: `requirement_id`, `requirement`, `confirmed_context`,
  and optional `previous_candidates`; a valid response must contain three distinct stories.
- `POST /ai/generate-acceptance-criteria`: requirement and candidate IDs, original
  requirement, confirmed context, and the selected user story.

Example request bodies:

```json
{
  "requirement_id": "REQ-001",
  "requirement": "A learner can book an available tutoring session.",
  "project_documents": [
    {"title": "Booking policy", "content": "Each available session can be booked once."}
  ]
}
```

```json
{
  "requirement_id": "REQ-001",
  "requirement": "A learner can book an available tutoring session.",
  "confirmed_context": "<the context reviewed and confirmed by the user>",
  "previous_candidates": []
}
```

```json
{
  "requirement_id": "REQ-001",
  "candidate_id": "REQ-001-S1",
  "requirement": "A learner can book an available tutoring session.",
  "confirmed_context": "<the same confirmed context>",
  "selected_user_story": "<the selected candidate; unchanged during criteria regeneration>"
}
```

Model responses are parsed as JSON and validated against Pydantic response schemas.
Malformed or empty output is returned as an explicit error; no placeholder model responses
are used. Use a host with enough memory for all three models and the adapter base models.

### Synapse backend and web workflow

The story-refinement component calls this inference service at `AI_ENGINE_URL` (default
`http://localhost:8005`). Copy `backend/.env.example` to `backend/.env` and keep
`AI_ENGINE_URL` pointed at the host and port used above. Start the model service, the
component API on port 8002, the Synapse gateway on port 8000, and the web app. The gateway
exposes the authenticated component workflow at `api/v1/story-refinement/...`; browsers
should call it through `gatewayFetch`, not call this model service directly.

The component workflow endpoints are:

- `GET /api/v1/story-refinement/projects/{project_id}/ai/context-documents`
- `POST /api/v1/story-refinement/ai/generate-context`
- `POST /api/v1/story-refinement/ai/confirm-context`
- `POST /api/v1/story-refinement/ai/generate-user-stories`
- `POST /api/v1/story-refinement/ai/generate-acceptance-criteria`
- `POST /api/v1/story-refinement/ai/save-acceptance-criteria-edits`

Each generation run, candidate set, context version, and criteria version is appended to the
existing PostgreSQL workflow tables. Story regeneration calls only the story model and uses
the current confirmed context. Criteria regeneration calls only the criteria model and
keeps the submitted selected story unchanged. Manual criteria edits are saved as a separate
version. No database migration or model-weight changes are required.

Model availability is distinct from API wiring: the two PEFT adapters require their named
base weights to be locally cached or downloadable, and health remains degraded if a model
cannot load. During local validation the complete T5 user-story checkpoint loaded, but its
observed inference output did not meet the strict three-story JSON contract; generation is
rejected with an explicit error instead of returning synthesized candidates. Do not treat
successful API startup or a loaded model as proof that generated output is valid.
