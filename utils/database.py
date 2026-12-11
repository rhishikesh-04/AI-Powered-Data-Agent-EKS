import psycopg2
from psycopg2 import sql
import logging
import os

from utils.sql_validator import (
    validate_sql,
    SQLValidationError,
    SQLResultLimitError,
    ALLOWED_TABLES
)

logger = logging.getLogger(__name__)


class DatabaseUtil:

    def __init__(self, db_config):

        self.db_config = db_config.copy()

        # Limit database connection waiting time
        self.db_config.setdefault("connect_timeout", 5)

        self.connection = None

        try:
            self.connection = psycopg2.connect(
                **self.db_config
            )

        except psycopg2.Error:
            logger.exception(
                "Error connecting to the database"
            )

    def schema_details(self, schema_name):

        connection = self.connection
        cursor = None

        try:

            # Restrict schema access
            if schema_name != "public":

                raise SQLValidationError(
                    "Unauthorized database schema."
                )

            # Verify database connection
            if connection is None or connection.closed:

                raise psycopg2.OperationalError(
                    "Database connection unavailable"
                )

            # Enforce read-only transactions
            connection.set_session(
                readonly=True,
                autocommit=False
            )

            cursor = connection.cursor()

            cursor.execute(
                "SET LOCAL statement_timeout = '15s';"
            )

            cursor.execute(
                "SET LOCAL lock_timeout = '3s';"
            )

            # Retrieve metadata for approved tables only
            cursor.execute(
                """
                SELECT table_name, column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = %s
                AND table_name = ANY(%s)
                ORDER BY table_name, ordinal_position;
                """,
                (
                    schema_name,
                    sorted(ALLOWED_TABLES)
                )
            )

            columns = cursor.fetchall()

            if not columns:

                raise RuntimeError(
                    "No approved database metadata found."
                )

            schema_info_context = (
                f"Database Schema: {schema_name}\n"
            )

            current_table = None

            for table_name, column_name, data_type in columns:

                if table_name != current_table:

                    schema_info_context += (
                        f"\nTable: {table_name}\n"
                    )

                    current_table = table_name

                schema_info_context += (
                    f"  Column: {column_name}, "
                    f"Data Type: {data_type}\n"
                )

            return schema_info_context

        except psycopg2.Error:

            logger.exception(
                "Error fetching schema details"
            )

            raise

        finally:

            self._close_resources(cursor, connection)

    def execute_sql(self, query, *, structured=False):

        connection = self.connection
        cursor = None

        try:

            # Validate generated SQL independently
            is_valid, reason = validate_sql(query)

            if not is_valid:

                logger.warning(
                    "SQL execution blocked: %s",
                    reason
                )

                raise SQLValidationError(reason)

            # Verify database connection
            if connection is None or connection.closed:

                raise psycopg2.OperationalError(
                    "Database connection unavailable"
                )

            # Enforce read-only transactions
            connection.set_session(
                readonly=True,
                autocommit=False
            )

            # Configure transaction-level security
            with connection.cursor() as setup_cursor:

                setup_cursor.execute(
                    "SET LOCAL statement_timeout = '15s';"
                )

                setup_cursor.execute(
                    "SET LOCAL lock_timeout = '3s';"
                )

                setup_cursor.execute(
                    "SET LOCAL search_path TO pg_catalog, public, pg_temp;"
                )

            # Use a server-side cursor
            cursor = connection.cursor(
                name="ai_agent_result"
            )

            # Execute validated SQL
            cursor.execute(query)

            # Enforce maximum result size
            max_rows = 1000

            result = cursor.fetchmany(max_rows + 1)

            if len(result) > max_rows:

                raise SQLResultLimitError(
                    "Query returned more than 1000 rows. "
                    "Please request fewer records."
                )

            # Return structured results when requested
            if structured:

                columns = [
                   column.name
                   for column in cursor.description
               ]

                return {
                    "columns": columns,
                    "rows": result
               }

            # Maintain backward compatibility
            return str(result)

        except psycopg2.Error:

            logger.exception(
                "Error executing SQL query"
            )

            raise

        finally:

            self._close_resources(cursor, connection)
    @staticmethod
    def _close_resources(cursor, connection):

        # Safely close cursor
        try:
            if cursor is not None and not cursor.closed:
                cursor.close()

        except psycopg2.Error:
            logger.exception("Error closing database cursor")

        finally:

            # Safely close connection
            try:
                if connection is not None and not connection.closed:
                    connection.close()

            except psycopg2.Error:
                logger.exception(
                    "Error closing database connection"
                )


# Database testing code
# Executes only when this file is run directly
if __name__ == "__main__":

    obj = DatabaseUtil({
        "host": os.environ["host"],
        "port": int(os.environ["port"]),
        "dbname": os.environ["database"],
        "user": os.environ["user"],
        "password": os.environ["password"]
    })

    result = obj.schema_details("public")

    with open("test_schema_details.txt", "w") as f:
        f.write(result)
