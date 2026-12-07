import pytest
import psycopg2

from unittest.mock import patch
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from api import app

from utils.sql_validator import (
    SQLValidationError,
    SQLResultLimitError
)


client = TestClient(app)


# Test 1: Health endpoint
def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# Test 2: Successful SQL response
def test_successful_sql_response():

    with patch("api.data_agent.invoke") as mock_agent:

        mock_agent.return_value = {
            "messages": [
                {
                    "generated_sql_query": (
                        "SELECT COUNT(*) FROM users;"
                    ),
                    "final_answer": "There are 10000 users."
                }
            ]
        }

        response = client.post(
            "/ask",
            json={"question": "How many users?"}
        )

        assert response.status_code == 200

        assert response.json()["answer"] == (
            "There are 10000 users."
        )

        assert response.json()["generated_sql"] == (
            "SELECT COUNT(*) FROM users;"
        )


# Test 3: Successful ETL response
def test_successful_etl_response():

    with patch("api.data_agent.invoke") as mock_agent:

        mock_agent.return_value = {
            "messages": [
                AIMessage(content="Extraction successful.")
            ]
        }

        response = client.post(
            "/ask",
            json={"question": "Extract Pokemon records"}
        )

        assert response.status_code == 200
        assert response.json()["generated_sql"] is None

        assert response.json()["answer"] == (
            "Extraction successful."
        )


# Tests 4-7: Invalid requests
@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "a" * 4001},
        {}
    ]
)
def test_invalid_question(payload):

    with patch("api.data_agent.invoke") as mock_agent:

        response = client.post(
            "/ask",
            json=payload
        )

        assert response.status_code == 422

        mock_agent.assert_not_called()


# Tests 8-13: Exception handling
@pytest.mark.parametrize(
    "error, expected_status",
    [
        (SQLValidationError("Internal detail"), 400),
        (SQLResultLimitError("Internal detail"), 422),
        (psycopg2.errors.QueryCanceled("Internal detail"), 504),
        (psycopg2.errors.LockNotAvailable("Internal detail"), 503),
        (psycopg2.OperationalError("Internal detail"), 503),
        (RuntimeError("Internal detail"), 500)
    ]
)
def test_api_error_handling(error, expected_status):

    with patch("api.data_agent.invoke") as mock_agent:

        mock_agent.side_effect = error

        response = client.post(
            "/ask",
            json={"question": "How many users?"}
        )

        assert response.status_code == expected_status

        # Internal error details must not be exposed
        assert "Internal detail" not in response.text