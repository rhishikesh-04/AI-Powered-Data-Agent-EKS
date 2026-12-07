import pytest

from unittest.mock import patch, MagicMock, call

from utils.database import DatabaseUtil
from utils.sql_validator import SQLValidationError


# Test 1: Unsafe SQL must never reach the database cursor

def test_database_blocks_unsafe_sql():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        db = DatabaseUtil({})

        with pytest.raises(SQLValidationError):

            db.execute_sql("DELETE FROM users;")

        connection.cursor.assert_not_called()
        connection.commit.assert_not_called()
        connection.close.assert_called_once()


# Test 2: Valid SQL can proceed to execution

def test_database_allows_safe_sql():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        setup_cursor = MagicMock()

        result_cursor = MagicMock()
        result_cursor.closed = False

        setup_context = MagicMock()
        setup_context.__enter__.return_value = setup_cursor

        connection.cursor.side_effect = [
            setup_context,
            result_cursor
        ]

        result_cursor.fetchmany.return_value = [(10000,)]

        db = DatabaseUtil({})

        query = "SELECT COUNT(*) FROM users;"

        result = db.execute_sql(query)

        assert result == "[(10000,)]"

        connection.set_session.assert_called_once_with(
            readonly=True,
            autocommit=False
        )

        assert setup_cursor.execute.call_args_list == [
            call("SET LOCAL statement_timeout = '15s';"),
            call("SET LOCAL lock_timeout = '3s';"),
            call(
                "SET LOCAL search_path TO pg_catalog, public, pg_temp;"
            )
        ]

        assert connection.cursor.call_args_list == [
            call(),
            call(name="ai_agent_result")
        ]

        result_cursor.execute.assert_called_once_with(query)

        result_cursor.fetchmany.assert_called_once_with(1001)

        connection.commit.assert_not_called()

        result_cursor.close.assert_called_once()

        connection.close.assert_called_once()


# Test 3: Unauthorized functions must be blocked

def test_database_blocks_unauthorized_function():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        db = DatabaseUtil({})

        with pytest.raises(SQLValidationError):

            db.execute_sql("SELECT pg_sleep(10);")

        connection.cursor.assert_not_called()
        connection.commit.assert_not_called()
        connection.close.assert_called_once()


# Test 4: Multiple statements must be blocked

def test_database_blocks_multiple_statements():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        db = DatabaseUtil({})

        with pytest.raises(SQLValidationError):

            db.execute_sql(
                "SELECT 1; DELETE FROM users;"
            )

        connection.cursor.assert_not_called()
        connection.commit.assert_not_called()
        connection.close.assert_called_once()


def test_database_blocks_excessive_results():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        setup_context = MagicMock()

        result_cursor = MagicMock()
        result_cursor.closed = False

        connection.cursor.side_effect = [
            setup_context,
            result_cursor
        ]

        result_cursor.fetchmany.return_value = [
            (i,) for i in range(1001)
        ]

        db = DatabaseUtil({})

        with pytest.raises(
            SQLValidationError,
            match="more than 1000 rows"
        ):

            db.execute_sql("SELECT * FROM users;")

        result_cursor.fetchmany.assert_called_once_with(1001)

        connection.commit.assert_not_called()

        result_cursor.close.assert_called_once()

        connection.close.assert_called_once()