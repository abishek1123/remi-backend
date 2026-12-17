# Remi Backend

FastAPI backend for [Remi](https://github.com/abishek1123/remi), a voice-enabled personal assistant app for students. It turns free-form messages into tasks, answers questions over uploaded PDFs, generates quizzes, and sends push reminders.

## What it does

- **Intent routing.** `/assistant` takes one message and decides whether to add a task, answer from your documents, summarise a document, or just chat.
- **Hybrid RAG over PDFs.** Vector and keyword search, fused, then reranked by an LLM.
- **Grounded answers.** If the retrieved text doesn't contain the answer, the prompt tells the model to return a fixed refusal instead of guessing.
- **Quiz generation.** Up to 30 multiple-choice questions per document, each tagged as taken from your notes or from a related concept.
- **Reminders.** Tasks that are due trigger Firebase push notifications.

## How retrieval works

```
PDF ──> extract text ──> 1000-char chunks (100 overlap) ──> Gemini embeddings (768-d) ──> Supabase pgvector

question ──┬─> vector search  (top 20) ──┐
           └─> keyword search (top 20) ──┴─> Reciprocal Rank Fusion ──> LLM rerank (12 → 5) ──> grounded answer
```

Embedding runs as a background job, so a large PDF doesn't block the upload request. The document moves from `processing` to `ready` or `failed`. A document is capped at 300 chunks, and scanned PDFs with no text layer are rejected.

If the keyword search function isn't deployed, retrieval falls back to vector search alone.

## Stack

| Layer | Tech |
|---|---|
| API | FastAPI, Uvicorn |
| LLM | Gemini (`gemini-flash-lite-latest`) |
| Embeddings | Gemini (`gemini-embedding-001`, 768 dimensions) |
| Database and auth | Supabase (Postgres, pgvector, row-level security) |
| PDF text | pdfplumber |
| Push | Firebase Cloud Messaging |
| Hosting | Railway (`Procfile`) |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Health check |
| POST | `/assistant` | Main entry point: routes a message to the right action |
| POST | `/parse-input` | Turn text into a task, reminder or note with a due date |
| POST | `/chat` | Companion chat that knows your recent tasks |
| POST | `/upload-document` | Upload a PDF for indexing |
| POST | `/ask-document` | Ask a question over one or all of your documents |
| POST | `/generate-quiz` | Generate multiple-choice questions from a document |
| POST | `/check-reminders` | Send notifications for due tasks (called by the scheduler) |
| POST | `/send-test-push` | Send a test notification to a device |

The app's endpoints expect a Supabase access token in the `Authorization: Bearer <token>` header, and the user is taken from that token. Gemini-backed endpoints share a daily per-user request limit.

Interactive docs are at `/docs` when the server is running.

## Run it locally

You need a Supabase project and a Gemini API key. Checked on Python 3.13.

```bash
git clone https://github.com/abishek1123/remi-backend
cd remi-backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Put these in a `.env` file (already git-ignored):

| Variable | Required | Notes |
|---|---|---|
| `GEMINI_API_KEY` | yes | The server won't start without it |
| `SUPABASE_URL` | yes | |
| `SUPABASE_SERVICE_ROLE_KEY` | yes | Bypasses row-level security, so keep it on the server only |
| `FIREBASE_SERVICE_ACCOUNT_JSON` | for push | The service account JSON as a single string |
| `DAILY_REQUEST_LIMIT` | no | Defaults to 25 |

### Database

Run the files in `migrations/` in order in the Supabase SQL editor. They create the document, chunk and quiz tables, the search functions and the row-level security policies.

Three tables the code uses are not in the migrations yet, so create them yourself:

| Table | Columns used |
|---|---|
| `tasks` | `id`, `user_id`, `title`, `raw_input`, `type`, `due_date`, `status`, `notified`, `created_at` |
| `device_tokens` | `user_id`, `fcm_token` |
| `usage_log` | `user_id`, `usage_date`, `request_count`, unique on (`user_id`, `usage_date`) |

## Reminders

`.github/workflows/check-reminders.yml` calls `/check-reminders` every 15 minutes. The deployment URL is hardcoded there, so change it if you host your own copy.

## Layout

```
main.py                     the whole API
migrations/                 Supabase schema and search functions
match_document_chunks.sql   copy of migration 003
Procfile                    Railway start command
```
