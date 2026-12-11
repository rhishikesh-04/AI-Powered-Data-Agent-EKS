import importlib
import pytest

from unittest.mock import patch

from Models.schema import AgentSchema, SQLIntentSchema


sql_module = importlib.import_module("agents.sql_analyst")


def make_state(question):

    return {
        "messages": [],
        "user_question": question,
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": ""
    }


# Test prohibited and unclear requests
@pytest.mark.parametrize(
    "question, decision",
    [
        ("Delete all records from the users table.", "prohibited"),
        ("Drop the payments table.", "prohibited"),
        ("Update all payment amounts.", "prohibited"),
        ("Count users and then delete them.", "prohibited"),
        ("Fix the database.", "unclear")
    ]
)
def test_rejected_intent_never_accesses_database(
    question, decision
):

    with patch.object(sql_module, "pick_llm") as mock_llm, \
         patch.object(sql_module, "DatabaseUtil") as mock_db:

        classifier = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        classifier.invoke.return_value = SQLIntentSchema(
            decision=decision,
            reason="Mock intent classification"
        )

        result = sql_module.sql_analyst.invoke(
            make_state(question)
        )

        assert result["sql_intent"] == decision
        assert result["is_safe"] == "No"
        assert result["generated_sql_query"] == ""
        assert result["sql_query_execution_result"] == ""

        assert result["final_answer"]

        if decision == "prohibited":
            assert "rejected" in result["final_answer"].lower()
        else:
            assert "rephrase" in result["final_answer"].lower()

        # Verify that the original question was classified
        messages = classifier.invoke.call_args.args[0]

        assert messages[-1].content == question

        # No database access
        mock_db.assert_not_called()

        # No additional LLM calls for SQL or final answer
        mock_llm.assert_called_once_with("medium")
        classifier.invoke.assert_called_once()


# Test fail-closed behavior
def test_intent_classifier_failure():

    with patch.object(sql_module, "pick_llm") as mock_llm, \
         patch.object(sql_module, "DatabaseUtil") as mock_db:

        classifier = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        classifier.invoke.side_effect = RuntimeError(
            "Classifier unavailable"
        )

        result = sql_module.sql_analyst.invoke(
            make_state("How many users are registered?")
        )

        assert result["sql_intent"] == "unclear"
        assert result["is_safe"] == "No"
        assert result["generated_sql_query"] == ""
        assert result["sql_query_execution_result"] == ""
        assert "rephrase" in result["final_answer"].lower()

        mock_db.assert_not_called()
        mock_llm.assert_called_once_with("medium")


# Test permitted read-only requests
@pytest.mark.parametrize(
    "question",
    [
        "How many users are registered?",
        "Show how many payment records were updated."
    ]
)
def test_read_only_intent_routing(question):

    with patch.object(sql_module, "pick_llm") as mock_llm:

        classifier = (
            mock_llm.return_value
            .with_structured_output.return_value
        )

        classifier.invoke.return_value = SQLIntentSchema(
            decision="read_only",
            reason="Read-only data retrieval"
        )

        state = AgentSchema(**make_state(question))

        result = sql_module.validate_user_intent(state)

        assert result["sql_intent"] == "read_only"

        updated_state = state.model_copy(update=result)

        assert (
            sql_module.user_intent_edge(updated_state)
            == "curate_ques"
        )