# Text-to-SQL Clarification Engine

A FastAPI service that inspects a PostgreSQL schema, asks Gemini to clarify
ambiguous questions, and runs validated read-only SQL for clear requests.

## Setup

```powershell
cd "C:\Users\mdsha\Desktop\Naresh_IT\AI Engineering\AI_LLM_PROJ\text-to-sql-with-clarification-engine"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set the app-role password in `DATABASE_URL` and configure `GEMINI_API_KEY` in
`.env`. The URL uses the read-only `text_to_sql_app` role and the
`text_to_sql_db` database. The app loads `.env` automatically.

```powershell
uvicorn app:app --reload
```

API documentation: <http://127.0.0.1:8000/docs>

## Query flow

Send a natural-language request to `POST /api/query`:

```json
{
  "question": "Which products had the most orders last month?",
  "context": ""
}
```

If the question is ambiguous, the response has `status: clarification_needed`
and a `clarification_question`. Send the original question plus the user's answer
in `context` on the next request. Completed responses include the SQL, columns,
rows, and a short explanation. Results are capped at 100 rows.

## Tests

```powershell
pytest -q
```

`GET /api/health` checks that the service is running. Set `DATABASE_URL` and
`GEMINI_API_KEY` to use `/api/query`.

This is a demo application. SQL parsing and PostgreSQL read-only transactions
provide defense in depth; use a least-privilege database role and review all
generated queries before production use.