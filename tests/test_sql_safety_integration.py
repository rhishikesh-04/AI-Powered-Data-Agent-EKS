from types import SimpleNamespace
from unittest.mock import patch

from Models.schema import JudgeSchema
from agents.sql_analyst import (
    is_safe_sql,
    is_safe_sql_edge,
)


def create_state(query):

    return SimpleNamespace(
        generated_sql_query=query,
        is_safe="No",
        comments=""
    )


# Test 1: Invalid SQL rejected before LLM call

def test_unsafe_sql_rejected_before_llm():

    state = create_state("DELETE FROM users;")

    with patch("agents.sql_analyst.pick_llm") as mock_llm:

        result = is_safe_sql(state)

        assert result.is_safe == "No"
        assert is_safe_sql_edge(result) == "canceled_sql"

        mock_llm.assert_not_called()


# Test 2: Valid SQL approved by LLM judge

def test_safe_sql_approved():

    state = create_state(
        "SELECT COUNT(*) FROM users;"
    )

    with patch("agents.sql_analyst.pick_llm") as mock_llm:

        judge = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        judge.invoke.return_value = JudgeSchema(
            answer="Yes",
            comments="Safe read-only query."
        )

        result = is_safe_sql(state)

        assert result.is_safe == "Yes"
        assert is_safe_sql_edge(result) == "execute_sql"

        judge.invoke.assert_called_once()


# Test 3: Valid SQL rejected by LLM judge

def test_llm_judge_rejection():

    state = create_state(
        "SELECT COUNT(*) FROM users;"
    )

    with patch("agents.sql_analyst.pick_llm") as mock_llm:

        judge = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        judge.invoke.return_value = JudgeSchema(
            answer="No",
            comments="Rejected by safety judge."
        )

        result = is_safe_sql(state)

        assert result.is_safe == "No"
        assert is_safe_sql_edge(result) == "canceled_sql"

        judge.invoke.assert_called_once()


# Test 4: LLM API failure blocks execution

def test_llm_failure_blocks_execution():

    state = create_state(
        "SELECT COUNT(*) FROM users;"
    )

    with patch("agents.sql_analyst.pick_llm") as mock_llm:

        judge = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        judge.invoke.side_effect = TimeoutError(
            "Simulated LLM API timeout"
        )

        result = is_safe_sql(state)

        assert result.is_safe == "No"
        assert is_safe_sql_edge(result) == "canceled_sql"

        assert "unavailable" in result.comments.lower()

        judge.invoke.assert_called_once()