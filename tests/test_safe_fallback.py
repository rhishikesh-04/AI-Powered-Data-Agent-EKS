import importlib
import pytest

from decimal import Decimal
from unittest.mock import patch

from Models.schema import AgentSchema


sql_module = importlib.import_module("agents.sql_analyst")


WITHHELD = (
    "The query completed successfully, but its "
    "results cannot be displayed safely. "
    "Please try requesting a count or summary."
)


@pytest.fixture(autouse=True)
def disable_experimental_answers(monkeypatch):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        "false"
    )


def make_state(query, columns, rows, **overrides):

    data = {
        "messages": [],
        "user_question": "Show the requested data.",
        "sql_intent": "read_only",
        "curated_ques": "Retrieve requested data.",
        "prompt_query_context": "",
        "generated_sql_query": query,
        "is_safe": "Yes",
        "comments": "",
        "sql_query_execution_result": str(rows),
        "structured_sql_result": {
            "columns": columns,
            "rows": rows
        },
        "final_answer": ""
    }

    data.update(overrides)

    return AgentSchema(**data)


# Test 1: Sensitive text and unsafe content
@pytest.mark.parametrize("feature_flag", ["true", "false"])
@pytest.mark.parametrize(
    "query, columns, rows, sensitive_value",
    [
        (
            "SELECT email FROM public.users;",
            ["email"],
            [("example@example.com",)],
            "example@example.com"
        ),
        (
            "SELECT phone_number FROM public.users;",
            ["phone_number"],
            [("9876543210",)],
            "9876543210"
        ),
        (
            "SELECT name FROM public.users;",
            ["name"],
            [("<script>alert(1)</script>",)],
            "<script>"
        ),
        (
            "SELECT payment_method, COUNT(*) "
            "FROM public.payments GROUP BY payment_method;",
            ["payment_method", "count"],
            [("<script>alert(1)</script>", 100)],
            "<script>"
        )
    ]
)
def test_sensitive_text_not_exposed(
    monkeypatch, feature_flag,
    query, columns, rows, sensitive_value
):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        feature_flag
    )

    state = make_state(query, columns, rows)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        answer = result["final_answer"]

        assert sensitive_value not in answer
        assert answer == WITHHELD

        mock_llm.assert_not_called()


# Test 2: Raw numeric identifiers in fallback
@pytest.mark.parametrize(
    "query, columns, rows",
    [
        (
            "SELECT phone_number FROM public.users;",
            ["phone_number"],
            [(9876543210,)]
        ),
        (
            "SELECT user_id FROM public.users;",
            ["user_id"],
            [(101,), (102,)]
        )
    ]
)
def test_raw_numeric_records_withheld(
    query, columns, rows
):

    state = make_state(query, columns, rows)

    result = sql_module.represent_final_answer(state)

    assert result["final_answer"] == WITHHELD


# Test 3: Supported numerical aggregate fallback
@pytest.mark.parametrize(
    "query, columns, rows, expected",
    [
        (
            "SELECT COUNT(*) FROM public.rides "
            "WHERE ride_id > 100;",
            ["count"],
            [(3927,)],
            "The read-only query returned **3,927**."
        ),
        (
            "SELECT AVG(amount) FROM public.payments;",
            ["avg"],
            [(Decimal("245.50"),)],
            "The read-only query returned **245.50**."
        ),
        (
            "SELECT AVG(amount) FROM public.payments;",
            ["avg"],
            [(None,)],
            "No numerical value is available for this query."
        )
    ]
)
def test_safe_aggregate_fallback(
    query, columns, rows, expected
):

    state = make_state(query, columns, rows)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == expected

        mock_llm.assert_not_called()


# Test 4: Inconsistent database results
def test_inconsistent_results_not_exposed():

    state = make_state(
        "SELECT COUNT(*) FROM public.users;",
        ["count"],
        [(10000,)],
        sql_query_execution_result="[(999999,)]"
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "No verified database query result is available."
        )

        mock_llm.assert_not_called()

def test_experimental_table_blocks_sensitive_numbers(
    monkeypatch
):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        "true"
    )

    state = make_state(
        "SELECT phone_number FROM public.users;",
        ["phone_number"],
        [(9876543210,), (9876543211,)]
    )

    result = sql_module.represent_final_answer(state)

    assert result["final_answer"] == WITHHELD

@pytest.mark.parametrize("feature_flag", ["true", "false"])
@pytest.mark.parametrize(
    "query, columns, rows",
    [
        (
            "SELECT phone_number FROM public.users;",
            ["phone_number"],
            [(9876543210,)]
        ),
        (
            "SELECT phone_number AS total FROM public.users;",
            ["total"],
            [(9876543210,)]
        ),
        (
            "SELECT MIN(phone_number) FROM public.users;",
            ["min"],
            [(9876543210,)]
        ),
        (
            "SELECT MAX(user_id) FROM public.users;",
            ["max"],
            [(12345,)]
        ),
        (
            "SELECT user_id, phone_number FROM public.users;",
            ["user_id", "phone_number"],
            [(101, 9876543210)]
        ),
        (
            "SELECT payment_method, COUNT(*) "
            "FROM public.payments GROUP BY payment_method;",
            ["payment_method", "count"],
            [("9876543210", 100)]
        )
    ]
)
def test_disclosure_policy_blocks_sensitive_results(
    monkeypatch, feature_flag, query, columns, rows
):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        feature_flag
    )

    state = make_state(query, columns, rows)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == WITHHELD

        mock_llm.assert_not_called()