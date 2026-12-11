import pytest

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from utils.database import DatabaseUtil
from utils.sql_validator import SQLResultLimitError


def mock_database(columns, rows):

    connection = MagicMock()
    connection.closed = 0

    setup_cursor = MagicMock()
    result_cursor = MagicMock()

    result_cursor.closed = False

    result_cursor.description = [
        SimpleNamespace(name=column)
        for column in columns
    ]

    result_cursor.fetchmany.return_value = rows

    connection.cursor.side_effect = (
        lambda *args, **kwargs:
        result_cursor if kwargs.get("name")
        else setup_cursor
    )

    return connection, result_cursor


# Test 1: Single aggregate result
def test_structured_single_result():

    connection, cursor = mock_database(
        ["registered_user_count"],
        [(10000,)]
    )

    with patch(
        "utils.database.psycopg2.connect",
        return_value=connection
    ):

        db = DatabaseUtil({})

        result = db.execute_sql(
            "SELECT COUNT(*) AS registered_user_count "
            "FROM public.users;",
            structured=True
        )

        assert result == {
            "columns": ["registered_user_count"],
            "rows": [(10000,)]
        }

        cursor.fetchmany.assert_called_once_with(1001)


# Test 2: Multiple columns and rows
def test_structured_multiple_rows():

    rows = [
        ("debit_card", 5000),
        ("credit_card", 3000),
        ("paypal", 2000)
    ]

    connection, cursor = mock_database(
        ["payment_method", "total_payments"],
        rows
    )

    with patch(
        "utils.database.psycopg2.connect",
        return_value=connection
    ):

        db = DatabaseUtil({})

        result = db.execute_sql(
            "SELECT payment_method, "
            "COUNT(*) AS total_payments "
            "FROM public.payments "
            "GROUP BY payment_method;",
            structured=True
        )

        assert result == {
            "columns": [
                "payment_method",
                "total_payments"
            ],
            "rows": rows
        }


# Test 3: Empty result
def test_structured_empty_result():

    connection, cursor = mock_database(
        ["user_id"],
        []
    )

    with patch(
        "utils.database.psycopg2.connect",
        return_value=connection
    ):

        db = DatabaseUtil({})

        result = db.execute_sql(
            "SELECT user_id FROM public.users WHERE FALSE;",
            structured=True
        )

        assert result == {
            "columns": ["user_id"],
            "rows": []
        }


# Test 4: Backward compatibility
def test_legacy_result_format():

    connection, cursor = mock_database(
        ["user_count"],
        [(10000,)]
    )

    with patch(
        "utils.database.psycopg2.connect",
        return_value=connection
    ):

        db = DatabaseUtil({})

        result = db.execute_sql(
            "SELECT COUNT(*) FROM public.users;"
        )

        assert result == "[(10000,)]"


# Test 5: Result limit enforcement
def test_structured_result_limit():

    rows = [(number,) for number in range(1001)]

    connection, cursor = mock_database(
        ["user_id"],
        rows
    )

    with patch(
        "utils.database.psycopg2.connect",
        return_value=connection
    ):

        db = DatabaseUtil({})

        with pytest.raises(SQLResultLimitError):

            db.execute_sql(
                "SELECT user_id FROM public.users;",
                structured=True
            )

        connection.close.assert_called_once()