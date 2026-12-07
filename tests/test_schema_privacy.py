import pytest

from unittest.mock import patch

from utils.database import DatabaseUtil

from utils.sql_validator import (
    SQLValidationError,
    ALLOWED_TABLES
)


def test_schema_returns_only_metadata():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        cursor = connection.cursor.return_value
        cursor.closed = False

        cursor.fetchall.return_value = [
            ("users", "user_id", "integer"),
            ("users", "email", "character varying")
        ]

        db = DatabaseUtil({})

        result = db.schema_details("public")

        assert "Table: users" in result
        assert "Column: user_id" in result
        assert "Column: email" in result

        assert "Sample Data" not in result

        connection.set_session.assert_called_once_with(
            readonly=True,
            autocommit=False
        )

        executed_queries = [
            str(item.args[0]).lower()
            for item in cursor.execute.call_args_list
        ]

        select_queries = [
            query for query in executed_queries
            if query.strip().startswith("select")
        ]

        assert len(select_queries) == 1

        assert (
            "information_schema.columns"
            in select_queries[0]
        )

        assert cursor.execute.call_args.args[1] == (
            "public",
            sorted(ALLOWED_TABLES)
        )

        connection.close.assert_called_once()


def test_schema_rejects_unauthorized_schema():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        db = DatabaseUtil({})

        with pytest.raises(SQLValidationError):

            db.schema_details("private")

        connection.cursor.assert_not_called()

        connection.close.assert_called_once()


def test_schema_blocks_empty_metadata():

    with patch(
        "utils.database.psycopg2.connect"
    ) as mock_connect:

        connection = mock_connect.return_value
        connection.closed = False

        cursor = connection.cursor.return_value
        cursor.closed = False

        cursor.fetchall.return_value = []

        db = DatabaseUtil({})

        with pytest.raises(
            RuntimeError,
            match="No approved database metadata found"
        ):

            db.schema_details("public")

        connection.close.assert_called_once()