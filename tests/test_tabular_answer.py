import importlib
import pytest

from decimal import Decimal
from unittest.mock import patch

from Models.schema import AgentSchema


sql_module = importlib.import_module("agents.sql_analyst")


def make_state(columns, rows, **overrides):

    data = {
        "messages": [],
        "user_question": (
            "Show payment counts and average amounts "
            "by payment method."
        ),
        "sql_intent": "read_only",
        "curated_ques": "Summarize payments by method.",
        "prompt_query_context": "",
        "generated_sql_query": (
            "SELECT payment_method, "
            "COUNT(*) AS total_payments, "
            "AVG(amount) AS average_amount "
            "FROM public.payments "
            "GROUP BY payment_method;"
        ),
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


# Enable the feature only during testing
@pytest.fixture
def enabled(monkeypatch):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        "true"
    )


# Test 1: Multiple rows and columns
def test_grouped_analytical_answer(enabled):

    state = make_state(
        [
            "payment_method",
            "total_payments",
            "average_amount"
        ],
        [
            ("debit_card", 5000, Decimal("320.50")),
            ("credit_card", 3000, Decimal("180.25")),
            ("paypal", 2000, Decimal("210.75"))
        ]
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        answer = result["final_answer"]

        assert (
            "| Payment method | Total payments | Average amount |"
            in answer
        )

        assert "| Debit Card | 5,000 | 320.50 |" in answer
        assert "| Credit Card | 3,000 | 180.25 |" in answer
        assert "| PayPal | 2,000 | 210.75 |" in answer

        assert result["messages"][-1].content == answer

        mock_llm.assert_not_called()


# Test 2: Multiple aggregate values
def test_multiple_aggregate_values(enabled):

    state = make_state(
        [
            "total_amount",
            "average_amount",
            "maximum_amount"
        ],
        [
            (
                Decimal("2455000.00"),
                Decimal("245.50"),
                Decimal("1500.00")
            )
        ],
        generated_sql_query=(
            "SELECT SUM(amount) AS total_amount, "
            "AVG(amount) AS average_amount, "
            "MAX(amount) AS maximum_amount "
            "FROM public.payments;"
        )
    )

    answer = sql_module.generate_tabular_answer(state)

    assert (
        "| Total amount | Average amount | Maximum amount |"
        in answer
    )

    assert "| 2,455,000.00 | 245.50 | 1,500.00 |" in answer


# Test 3: Negative numbers and SQL NULL
def test_null_and_negative_values(enabled):

    state = make_state(
        ["minimum_amount", "average_amount"],
        [(-100, None)]
    )

    answer = sql_module.generate_tabular_answer(state)

    assert "| -100 | No value |" in answer


# Test 4: Reject unsupported or invalid results
@pytest.mark.parametrize(
    "columns, rows",
    [
        # Incorrect row length
        (
            ["payment_method", "count"],
            [("debit_card",)]
        ),

        # Duplicate column names
        (
            ["count", "count"],
            [(100, 200)]
        ),

        # Invalid column name
        (
            ["<script>", "count"],
            [(100, 200)]
        ),

        # Unsupported personal text data
        (
            ["email", "count"],
            [("example@example.com", 100)]
        ),

        # Invalid payment category
        (
            ["payment_method", "count"],
            [("<script>alert(1)</script>", 100)]
        ),

        # Boolean is not an approved numeric type
        (
            ["count", "amount"],
            [(True, 100)]
        ),

        # Non-finite decimal
        (
            ["count", "amount"],
            [(100, Decimal("NaN"))]
        ),

        # More than 20 rows
        (
            ["count"],
            [(number,) for number in range(21)]
        ),

        # More than six columns
        (
            ["a", "b", "c", "d", "e", "f", "g"],
            [(1, 2, 3, 4, 5, 6, 7)]
        ),

        # Single numeric result uses another formatter
        (
            ["count"],
            [(10000,)]
        )
    ]
)
def test_invalid_tabular_results(enabled, columns, rows):

    state = make_state(columns, rows)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        answer = sql_module.generate_tabular_answer(state)

        assert answer is None

        mock_llm.assert_not_called()


# Test 5: Reject unapproved execution states
@pytest.mark.parametrize(
    "overrides",
    [
        {"sql_intent": "prohibited"},
        {"sql_intent": "unclear"},
        {"is_safe": "No"}
    ]
)
def test_unapproved_tabular_results(enabled, overrides):

    state = make_state(
        ["payment_method", "count"],
        [("debit_card", 5000)],
        **overrides
    )

    assert sql_module.generate_tabular_answer(state) is None


# Test 6: Reject inconsistent results
def test_inconsistent_tabular_results(enabled):

    state = make_state(
        ["payment_method", "count"],
        [("debit_card", 5000)],
        sql_query_execution_result="[('debit_card', 999999)]"
    )

    assert sql_module.generate_tabular_answer(state) is None


# Test 7: Feature flag disabled
def test_tabular_feature_disabled(monkeypatch):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        "false"
    )

    state = make_state(
        ["payment_method", "count"],
        [("debit_card", 5000)]
    )

    assert sql_module.generate_tabular_answer(state) is None