import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Optional

import sqlglot
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

load_dotenv()
WEB_DIR = Path(__file__).parent / "web"


class QueryRequest(BaseModel):
    question: Annotated[str, Field(min_length=3, max_length=2000)]
    context: Annotated[str, Field(max_length=4000)] = ""


class QueryPlan(BaseModel):
    needs_clarification: bool
    clarification_question: Optional[str] = None
    sql: Optional[str] = None
    explanation: str = ""


class QueryResponse(BaseModel):
    status: str
    clarification_question: Optional[str] = None
    sql: Optional[str] = None
    explanation: str = ""
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0


class GeminiProviderError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


def get_engine() -> Engine:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured")
    return create_engine(database_url, pool_pre_ping=True)


def get_schema_details(engine: Engine) -> list[dict[str, Any]]:
    query = text(
        """SELECT table_name, column_name, data_type
           FROM information_schema.columns
           WHERE table_schema = current_schema()
           ORDER BY table_name, ordinal_position"""
    )
    with engine.connect() as connection:
        records = connection.execute(query).mappings().all()
    grouped: dict[str, list[dict[str, str]]] = {}
    for record in records:
        grouped.setdefault(record["table_name"], []).append({
            "name": record["column_name"],
            "type": record["data_type"],
        })
    return [
        {"name": table, "columns": columns}
        for table, columns in grouped.items()
    ]


def get_schema(engine: Engine) -> str:
    tables = get_schema_details(engine)
    if not tables:
        return "No tables found in the current PostgreSQL schema."
    return "\n".join(
        "{}: {}".format(
            table["name"],
            ", ".join(
                "{} ({})".format(column["name"], column["type"])
                for column in table["columns"]
            ),
        )
        for table in tables
    )


def generate_plan(question: str, context: str, schema: str) -> QueryPlan:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    prompt = f"""You translate a user's question into PostgreSQL SELECT queries.
Use only the supplied schema. Never invent tables or columns. Never return SQL
that changes data or database structure. If a necessary detail is ambiguous,
return a single concise clarification question and no SQL. Otherwise return SQL
and a short explanation. For potentially large results, include a LIMIT of at
most 100. Interpret the latest question using the conversation context, including
short follow-ups such as "by region" or "only completed ones".

Schema:
{schema}

Conversation context:
{context or '(none)'}

User question:
{question}"""
    schema_json = {
        "type": "object",
        "properties": {
            "needs_clarification": {"type": "boolean"},
            "clarification_question": {"type": ["string", "null"]},
            "sql": {"type": ["string", "null"]},
            "explanation": {"type": "string"},
        },
        "required": [
            "needs_clarification",
            "clarification_question",
            "sql",
            "explanation",
        ],
    }
    timeout = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
    try:
        response = httpx.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            headers={
                "x-goog-api-key": api_key,
                "Api-Revision": "2026-05-20",
            },
            json={
                "model": model,
                "input": prompt,
                "store": False,
                "generation_config": {
                    "thinking_level": "low",
                    "temperature": 0.1,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema_json,
                },
            },
            timeout=timeout,
        )
    except httpx.TimeoutException as error:
        raise GeminiProviderError(
            504, "Gemini took too long to respond. Please retry the question."
        ) from error
    except httpx.RequestError as error:
        raise GeminiProviderError(
            503, "Gemini could not be reached. Check the network and retry."
        ) from error

    if response.status_code == 401:
        raise GeminiProviderError(
            502, "Gemini rejected GEMINI_API_KEY. Check the key in .env."
        )
    if response.status_code in (429, 503):
        raise GeminiProviderError(
            503, "Gemini is busy right now. Please retry in a few seconds."
        )
    if response.is_error:
        raise GeminiProviderError(
            502, "Gemini request failed with HTTP {}.".format(response.status_code)
        )
    output_text = response.json().get("output_text")
    if not output_text:
        raise RuntimeError("Gemini returned an empty response")
    return QueryPlan.model_validate_json(output_text)


def validate_read_only_sql(sql: str) -> str:
    statements = sqlglot.parse(sql, read="postgres")
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Exactly one SQL statement is required")
    statement = statements[0]
    if not isinstance(statement, sqlglot.exp.Query):
        raise ValueError("Only read-only SELECT queries are allowed")
    if any(
        isinstance(node, (sqlglot.exp.DML, sqlglot.exp.DDL, sqlglot.exp.Command))
        for node in statement.walk()
    ):
        raise ValueError("Only read-only SELECT queries are allowed")
    return statement.sql(dialect="postgres")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = get_engine() if os.getenv("DATABASE_URL") else None
    yield
    if app.state.engine:
        app.state.engine.dispose()


app = FastAPI(title="Text-to-SQL Clarification Engine", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    engine = app.state.engine
    database_status = "not_configured"
    if engine:
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            database_status = "connected"
        except Exception:
            database_status = "unavailable"
    return {
        "status": "ok" if database_status == "connected" else "degraded",
        "database": database_status,
        "gemini": "configured" if os.getenv("GEMINI_API_KEY") else "not_configured",
    }


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/schema")
def schema() -> dict[str, list[dict[str, Any]]]:
    engine = app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="DATABASE_URL is not configured")
    try:
        return {"tables": get_schema_details(engine)}
    except Exception as error:
        raise HTTPException(status_code=503, detail="Unable to load database schema") from error


@app.post("/api/query", response_model=QueryResponse)
def query_database(request: QueryRequest) -> QueryResponse:
    engine = app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="DATABASE_URL is not configured")
    try:
        schema = get_schema(engine)
        plan = generate_plan(request.question, request.context, schema)
    except GeminiProviderError as error:
        raise HTTPException(status_code=error.status_code, detail=error.message) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Unable to create query plan: {error}") from error

    if plan.needs_clarification:
        return QueryResponse(
            status="clarification_needed",
            clarification_question=plan.clarification_question,
            explanation=plan.explanation,
        )
    if not plan.sql:
        raise HTTPException(status_code=502, detail="Gemini returned no SQL or clarification")

    try:
        safe_sql = validate_read_only_sql(plan.sql)
        with engine.connect() as connection:
            with connection.begin():
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                result = connection.execute(text(safe_sql))
                columns = list(result.keys())
                rows = [dict(row) for row in result.mappings().fetchmany(101)]
        if len(rows) > 100:
            rows = rows[:100]
        return QueryResponse(
            status="complete",
            sql=safe_sql,
            explanation=plan.explanation,
            columns=columns,
            rows=rows,
            row_count=len(rows),
        )
    except (sqlglot.errors.ParseError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Generated SQL was rejected: {error}") from error
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Query could not be executed: {error}") from error