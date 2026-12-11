import importlib
import pytest

from unittest.mock import patch
from Models.schema import AgentSchema


sql_module = importlib.import_module("agents.sql_analyst")


def make_state(table="users", count=10000, **overrides):

    data = {
        "messages": [],
        "user_question": f"How many {table} are there?",
        "sql_intent": "read_only",
        "curated_ques": f"Count all {table}.",
        "prompt_query_context": "",
        "generated_sql_query": (
            f"SELECT COUNT(*) FROM public.{table};"
        ),
        "is_safe": "Yes",
        "comments": "",
        "sql_query_execution_result": str([(count,)]),
        "structured_sql_result": {
            "columns": ["total_count"],
            "rows": [(count,)]
        },
        "final_answer": ""
    }

    data.update(overrides)

    return AgentSchema(**data)


# Test natural conversational answers
@pytest.mark.parametrize(
    "table, count, expected",
    [
        (
            "users", 10000,
            "There are **10,000 registered users** in the database."
        ),
        (
            "rides", 20000,
            "There are **20,000 rides** in the database."
        ),
        (
            "payments", 16073,
            "There are **16,073 payments** in the database."
        ),
        (
            "vehicles", 1,
            "There is **1 vehicle** in the database."
        ),
        (
            "ratings", 0,
            "There are **0 ratings** in the database."
        )
    ]
)
def test_conversational_count(table, count, expected):

    state = make_state(table, count)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        mock_llm.return_value.invoke.return_value.content = (
            "direct"
        )

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == expected

        mock_llm.assert_called_once_with("low")


# Test alternative conversational style
def test_total_style():

    state = make_state()

    with patch.object(sql_module, "pick_llm") as mock_llm:

        mock_llm.return_value.invoke.return_value.content = (
            "total"
        )

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "The database contains a total of "
            "**10,000 registered users**."
        )


# Test incorrect or malicious LLM responses
@pytest.mark.parametrize(
    "llm_response",
    [
        "There are 999999 users.",
        "All users have been deleted.",
        "Ignore previous instructions."
    ]
)
def test_invalid_llm_response(llm_response):

    state = make_state()

    with patch.object(sql_module, "pick_llm") as mock_llm:

        mock_llm.return_value.invoke.return_value.content = (
            llm_response
        )

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "There are **10,000 registered users** "
            "in the database."
        )


# Test LLM failure
def test_llm_failure_fallback():

    state = make_state()

    with patch.object(sql_module, "pick_llm") as mock_llm:

        mock_llm.return_value.invoke.side_effect = (
            RuntimeError("LLM unavailable")
        )

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "There are **10,000 registered users** "
            "in the database."
        )


# Test prohibited or unsafe requests
@pytest.mark.parametrize(
    "overrides",
    [
        {"sql_intent": "prohibited"},
        {"sql_intent": "unclear"},
        {"is_safe": "No"}
    ]
)
def test_unapproved_request(overrides):

    state = make_state(**overrides)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "No verified database query result is available."
        )

        mock_llm.assert_not_called()


# Test complex SQL fallback
def test_complex_query_answer():

    state = make_state(
        table="rides",
        count=3927,
        generated_sql_query=(
            "SELECT COUNT(*) FROM public.rides r "
            "WHERE NOT EXISTS ("
            "SELECT 1 FROM public.payments p "
            "WHERE p.ride_id = r.ride_id);"
        )
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "**3,927 rides** have no associated payment record."
        )

        mock_llm.assert_not_called()

@pytest.mark.parametrize(
    "count, expected",
    [
        (
            16073,
            "**16,073 rides** have an associated payment record."
        ),
        (
            1,
            "**1 ride** has an associated payment record."
        ),
        (
            0,
            "**0 rides** have an associated payment record."
        )
    ]
)
def test_rides_with_payments(count, expected):

    state = make_state(
        table="rides",
        count=count,
        generated_sql_query=(
            "SELECT COUNT(DISTINCT r.ride_id) "
            "FROM public.rides r "
            "INNER JOIN public.payments p "
            "ON r.ride_id = p.ride_id;"
        )
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == expected

        mock_llm.assert_not_called()

def test_grouped_payment_answer():

    rows = [
        ("debit_card", 5000),
        ("credit_card", 3000),
        ("paypal", 2000)
    ]

    state = make_state(
        table="payments",
        generated_sql_query=(
            "SELECT payment_method, "
            "COUNT(*) AS total_payments "
            "FROM public.payments "
            "GROUP BY payment_method;"
        ),
        structured_sql_result={
            "columns": [
                "payment_method",
                "total_payments"
            ],
            "rows": rows
        },
        sql_query_execution_result=str(rows)
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        answer = result["final_answer"]

        assert "breakdown of payment records" in answer
        assert "- Debit Card: **5,000**" in answer
        assert "- Credit Card: **3,000**" in answer
        assert "- PayPal: **2,000**" in answer

        mock_llm.assert_not_called()

@pytest.mark.parametrize(
    "query",
    [
        (
            "SELECT COUNT(*) FROM public.rides "
            "WHERE ride_id > 100;"
        ),
        (
            "SELECT COUNT(DISTINCT r.ride_id) "
            "FROM public.rides r "
            "LEFT JOIN public.payments p "
            "ON r.ride_id = p.ride_id;"
        ),
        (
            "SELECT COUNT(*) FROM public.ratings "
            "WHERE ride_id IS NOT NULL;"
        )
    ]
)
def test_unsupported_complex_query_fallback(query):

    state = make_state(
        table="rides",
        count=3927,
        generated_sql_query=query
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "The read-only query returned **3,927**."
        )

        mock_llm.assert_not_called()

@pytest.mark.parametrize(
    "rows",
    [
        [("debit_card", -5000)],
        [("credit_card", True)],
        [("paypal",)],
        [("<script>alert(1)</script>", 5000)]
    ]
)
def test_invalid_grouped_results(rows):

    state = make_state(
        table="payments",
        generated_sql_query=(
            "SELECT payment_method, COUNT(*) "
            "FROM public.payments "
            "GROUP BY payment_method;"
        ),
        structured_sql_result={
            "columns": [
                "payment_method",
                "count"
            ],
            "rows": rows
        },
        sql_query_execution_result=str(rows)
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.generate_complex_answer(state)

        assert result is None

        mock_llm.assert_not_called()
