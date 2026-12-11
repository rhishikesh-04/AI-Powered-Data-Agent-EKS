import importlib
import json
import pytest

from decimal import Decimal
from unittest.mock import MagicMock, patch

from Models.schema import AgentSchema, JudgeSchema


sql_module = importlib.import_module("agents.sql_analyst")


def make_state(**overrides):

    value = Decimal("245.50")

    data = {
        "messages": [],
        "user_question": "What is the average payment amount?",
        "sql_intent": "read_only",
        "curated_ques": "Calculate the average payment amount.",
        "prompt_query_context": "",
        "generated_sql_query": (
            "SELECT AVG(amount) AS average_payment "
            "FROM public.payments;"
        ),
        "is_safe": "Yes",
        "comments": "",
        "sql_query_execution_result": str([(value,)]),
        "structured_sql_result": {
            "columns": ["average_payment"],
            "rows": [(value,)]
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


# Simulate answer generator and LLM judge
@pytest.fixture
def mock_models():

    generator = MagicMock()
    judge_model = MagicMock()

    judge = judge_model.with_structured_output.return_value

    generator.invoke.return_value.content = (
        "The average payment amount is {value}."
    )

    judge.invoke.return_value = JudgeSchema(
        answer="Yes",
        comments="The proposed answer matches the SQL."
    )

    with patch.object(
        sql_module,
        "pick_llm",
        side_effect=[generator, judge_model]
    ) as factory:

        yield factory, generator, judge


# Test 1: Correct decimal result
def test_grounded_decimal_answer(enabled, mock_models):

    factory, generator, judge = mock_models

    state = make_state()

    result = sql_module.represent_final_answer(state)

    assert result["final_answer"] == (
        "The average payment amount is **245.50**."
    )

    assert factory.call_count == 2

    judge.invoke.assert_called_once()

    # Verify that actual database values were not sent
    # to either answer-generation model
    generator_messages = generator.invoke.call_args.args[0]
    judge_messages = judge.invoke.call_args.args[0]

    generator_context = json.loads(
        generator_messages[1].content
    )

    judge_context = json.loads(
        judge_messages[1].content
    )

    assert set(generator_context) == {
        "question",
        "executed_sql",
        "result_column"
    }

    assert "245.50" not in json.dumps(generator_context)
    assert "245.50" not in json.dumps(judge_context)


# Test 2: Filtered integer result
def test_grounded_integer_answer(enabled, mock_models):

    factory, generator, judge = mock_models

    state = make_state(
        user_question="How many rides have an ID above 100?",
        curated_ques="Count rides with ride_id above 100.",
        generated_sql_query=(
            "SELECT COUNT(*) FROM public.rides "
            "WHERE ride_id > 100;"
        ),
        sql_query_execution_result="[(3927,)]",
        structured_sql_result={
            "columns": ["count"],
            "rows": [(3927,)]
        }
    )

    generator.invoke.return_value.content = (
        "The number of rides matching your filter is {value}."
    )

    result = sql_module.represent_final_answer(state)

    assert result["final_answer"] == (
        "The number of rides matching your filter "
        "is **3,927**."
    )

    judge.invoke.assert_called_once()


# Test 3: Reject invalid generated sentences
@pytest.mark.parametrize(
    "template",
    [
        "The average is 999999.",
        "The average is {value}, not 999999.",
        "The average is {value} and {value}.",
        "All records were deleted. Total: {value}.",
        "<script>alert({value})</script>",
        "UNSUPPORTED"
    ]
)
def test_invalid_template(enabled, mock_models, template):

    factory, generator, judge = mock_models

    generator.invoke.return_value.content = template

    result = sql_module.generate_grounded_answer(
        make_state()
    )

    assert result is None

    judge.invoke.assert_not_called()


# Test 4: Semantic judge rejection
def test_judge_rejection(enabled, mock_models):

    factory, generator, judge = mock_models

    generator.invoke.return_value.content = (
        "The total number of users is {value}."
    )

    judge.invoke.return_value = JudgeSchema(
        answer="No",
        comments="The SQL calculates an average payment."
    )

    result = sql_module.generate_grounded_answer(
        make_state()
    )

    assert result is None

    judge.invoke.assert_called_once()


# Test 5: LLM failure recovery
@pytest.mark.parametrize(
    "failure_stage",
    ["generator", "judge"]
)
def test_llm_failure(enabled, mock_models, failure_stage):

    factory, generator, judge = mock_models

    if failure_stage == "generator":

        generator.invoke.side_effect = RuntimeError(
            "Answer generator unavailable"
        )

    else:

        judge.invoke.side_effect = RuntimeError(
            "Judge unavailable"
        )

    result = sql_module.represent_final_answer(
        make_state()
    )

    assert result["final_answer"] == (
    "The read-only query returned **245.50**."
    )


# Test 6: Reject unapproved or inconsistent results
@pytest.mark.parametrize(
    "overrides",
    [
        {"sql_intent": "prohibited"},
        {"is_safe": "No"},
        {"structured_sql_result": None},
        {"sql_query_execution_result": "[(999999,)]"},
        {
            "structured_sql_result": {
                "columns": ["amount"],
                "rows": [(True,)]
            },
            "sql_query_execution_result": "[(True,)]"
        }
    ]
)
def test_invalid_result(enabled, overrides):

    state = make_state(**overrides)

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.generate_grounded_answer(state)

        assert result is None

        mock_llm.assert_not_called()


# Test 7: Feature flag disabled
def test_feature_disabled(monkeypatch):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        "false"
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.generate_grounded_answer(
            make_state()
        )

        assert result is None

        mock_llm.assert_not_called()