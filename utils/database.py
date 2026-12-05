import psycopg2
from psycopg2 import sql
import logging
import os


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

        # Verify database connection
        if connection is None or connection.closed:
            logger.error("Database connection unavailable")

            return (
                "Error fetching schema details: "
                "Database connection unavailable"
            )

        schema_info_context = (
            f"Database Schema: {schema_name}\n"
        )

        try:
            cursor = connection.cursor()

            # Retrieve table names
            cursor.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = %s
                ORDER BY table_name;
                """,
                (schema_name,)
            )

            tables_list = cursor.fetchall()

            for table in tables_list:

                table_name = table[0]

                schema_info_context += (
                    f"\nTable: {table_name}\n"
                )

                # Retrieve column names and data types
                cursor.execute(
                    """
                    SELECT column_name, data_type
                    FROM information_schema.columns
                    WHERE table_schema = %s
                    AND table_name = %s
                    ORDER BY ordinal_position;
                    """,
                    (schema_name, table_name)
                )

                columns_list = cursor.fetchall()

                for column in columns_list:

                    column_name = column[0]
                    data_type = column[1]

                    schema_info_context += (
                        f"  Column: {column_name}, "
                        f"Data Type: {data_type}\n"
                    )

                # Safely retrieve five sample records
                sample_query = sql.SQL(
                    "SELECT * FROM {}.{} LIMIT 5;"
                ).format(
                    sql.Identifier(schema_name),
                    sql.Identifier(table_name)
                )

                cursor.execute(sample_query)

                sample_data = cursor.fetchall()

                schema_info_context += "  Sample Data:\n"

                for row in sample_data:
                    schema_info_context += f"    {row}\n"

        except psycopg2.Error:
            logger.exception("Error fetching schema details")

            schema_info_context = (
                "Error fetching schema details: "
                "Database query failed"
            )

        finally:
            self._close_resources(cursor, connection)

        return schema_info_context

    def execute_sql(self, query):

        connection = self.connection
        cursor = None

        # Verify database connection
        if connection is None or connection.closed:
            logger.error("Database connection unavailable")
            return None

        try:
            cursor = connection.cursor()

            # Execute the generated SQL query
            cursor.execute(query)

            result = cursor.fetchall()

            connection.commit()

            return str(result)

        except psycopg2.Error:
            logger.exception("Error executing SQL query")
            return None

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
