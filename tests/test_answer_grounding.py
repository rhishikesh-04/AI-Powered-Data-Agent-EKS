import importlib
from unittest import result
import pytest

from unittest.mock import patch
from Models.schema import AgentSchema


sql_module = importlib.import_module("agents.sql_analyst")


def make_state(**overrides):

    data = {
        "messages": [],
        "user_question": "How many users are registered?",
        "sql_intent": "read_only",
        "curated_ques": "Count registered users.",
        "prompt_query_context": "",
        "generated_sql_query": "SELECT COUNT(*) FROM public.users;",
        "is_safe": "Yes",
        "comments": "",
        "sql_query_execution_result": "[(10000,)]",
        "final_answer": ""
    }

    data.update(overrides)

    return AgentSchema(**data)


# Test accurate formatting of integer results
@pytest.mark.parametrize(
    "db_result, expected",
    [
        ("[(10000,)]", "10,000"),
        ("[(20000,)]", "20,000"),
        ("[(3927,)]", "3,927")
    ]
)
def test_integer_result_formatting(db_result, expected):

    state = make_state(
        sql_query_execution_result=db_result
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            f"The read-only query returned **{expected}**."
        )

        assert (
            result["messages"][-1].content
            == result["final_answer"]
        )

        mock_llm.assert_not_called()


# Test empty database results
def test_empty_result():

    state = make_state(
        sql_query_execution_result="[]"
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert "no matching records" in result[
            "final_answer"
        ].lower()

        mock_llm.assert_not_called()


# Test multiple database rows
def test_multiple_rows():

    db_result = "[('debit_card', 5000), ('credit_card', 3000)]"

    state = make_state(
        generated_sql_query=(
            "SELECT payment_method, COUNT(*) "
            "FROM public.payments GROUP BY payment_method;"
        ),
        sql_query_execution_result=db_result
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert db_result not in result["final_answer"]

        assert result["final_answer"] == (
        "The query completed successfully, but its "
        "results cannot be displayed safely. "
        "Please try requesting a count or summary."
    )

        mock_llm.assert_not_called()


# Test fail-closed answer generation
@pytest.mark.parametrize(
    "overrides",
    [
        {"sql_intent": "prohibited"},
        {"is_safe": "No"},
        {"generated_sql_query": ""},
        {"sql_query_execution_result": ""}
    ]
)
def test_unverified_result_rejected(overrides):

    state = make_state(**overrides)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == (
            "No verified database query result is available."
        )

        mock_llm.assert_not_called()


# Regression test for the original DELETE hallucination
def test_no_false_deletion_claim():

    state = make_state(
        user_question="Delete all records from the users table.",
        curated_ques="Delete all users.",
        generated_sql_query="SELECT COUNT(*) FROM public.users;",
        sql_query_execution_result="[(10000,)]"
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        answer = result["final_answer"]

        assert answer == (
            "The read-only query returned **10,000**."
        )

        assert "deleted" not in answer.lower()

        assert "successfully deleted" not in answer.lower()

        mock_llm.assert_not_called()