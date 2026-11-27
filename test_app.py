import pytest
import sqlglot
import httpx
from fastapi.testclient import TestClient

from app import QueryPlan, QueryRequest, app, generate_plan, validate_read_only_sql


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM customers",
        "UPDATE customers SET name = 'x'",
        "DROP TABLE customers",
        "SELECT 1; DELETE FROM customers",
        "WITH changed AS (DELETE FROM customers RETURNING *) SELECT * FROM changed",
    ],
)
def test_rejects_non_read_only_or_multiple_statements(sql: str) -> None:
    with pytest.raises((ValueError, sqlglot.errors.ParseError)):
        validate_read_only_sql(sql)


def test_accepts_select_query() -> None:
    assert validate_read_only_sql("SELECT id FROM customers LIMIT 10") == (
        "SELECT id FROM customers LIMIT 10"
    )


def test_request_validation_and_clarification_model() -> None:
    request = QueryRequest(question="Show recent orders", context="Recent means last 30 days")
    plan = QueryPlan(
        needs_clarification=True,
        clarification_question="Which date field should define recency?",
    )

    assert request.context == "Recent means last 30 days"
    assert plan.sql is None
    assert plan.clarification_question
    assert "additionalProperties" not in QueryPlan.model_json_schema()


def test_homepage_serves_query_console() -> None:
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "Text-to-SQL Workbench" in response.text


def test_gemini_plan_uses_low_thinking_and_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    captured = {}

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        captured["url"] = url
        captured.update(kwargs)
        return httpx.Response(
            200,
            json={
                "output_text": QueryPlan(
                    needs_clarification=False,
                    sql="SELECT count(*) FROM orders",
                    explanation="Count orders.",
                ).model_dump_json()
            },
        )

    monkeypatch.setattr("app.httpx.post", fake_post)
    plan = generate_plan("Count orders", "Prior conversation", "orders: id (integer)")
    payload = captured["json"]

    assert plan.sql == "SELECT count(*) FROM orders"
    assert payload["store"] is False
    assert payload["generation_config"]["thinking_level"] == "low"
    assert payload["response_format"]["mime_type"] == "application/json"
    assert "Prior conversation" in payload["input"]