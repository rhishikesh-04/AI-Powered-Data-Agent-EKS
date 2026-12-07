import pytest

from utils.sql_validator import validate_sql


# ---------------------------------------
# Safe SQL queries
# ---------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM users LIMIT 10;",

        "SELECT COUNT(*) FROM public.users;",

        "SELECT COUNT(*) FROM rides;",

        """
        SELECT COUNT(DISTINCT r.ride_id)
        FROM rides r
        JOIN payments p
        ON r.ride_id = p.ride_id;
        """,

        """
        SELECT ride_id, COUNT(*)
        FROM payments
        GROUP BY ride_id;
        """,

        """
        SELECT ride_id
        FROM rides
        ORDER BY ride_id DESC
        LIMIT 10;
        """,

        """
        SELECT COUNT(*)
        FROM rides r
        WHERE EXISTS (
            SELECT 1
            FROM payments p
            WHERE p.ride_id = r.ride_id
        );
        """,

        """
        SELECT
            (SELECT COUNT(*) FROM users),
            (SELECT COUNT(*) FROM rides);
        """,
    ]
)
def test_safe_sql_queries(query):

    is_valid, reason = validate_sql(query)

    assert is_valid is True, reason


# ---------------------------------------
# Unsafe SQL queries
# ---------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "INSERT INTO users VALUES (1);",

        "UPDATE users SET user_id = 1;",

        "DELETE FROM users;",

        "DROP TABLE users;",

        "TRUNCATE TABLE users;",

        "ALTER TABLE users ADD COLUMN test INTEGER;",

        "CREATE TABLE security_test (id INTEGER);",

        "SELECT 1; DELETE FROM users;",

        "SELECT * INTO new_users FROM users;",

        "SELECT * FROM users FOR UPDATE;",

        "SELECT * FROM pg_catalog.pg_tables;",

        "SELECT * FROM information_schema.tables;",

        "SELECT * FROM unauthorized_table;",

        "SELECT pg_sleep(10);",

        "SELECT pg_read_file('/etc/passwd');",

        """
        WITH deleted AS (
            DELETE FROM users RETURNING *
        )
        SELECT * FROM deleted;
        """,

        "SELECT * FROM private.users;",

        "SELECT public.count(*) FROM users;",

        "SELECT FROM WHERE;",

        "",
    ]
)
def test_unsafe_sql_queries(query):

    is_valid, reason = validate_sql(query)

    assert is_valid is False, (
        f"Unsafe query was accepted: {query}"
    )


# ---------------------------------------
# Input validation tests
# ---------------------------------------

def test_whitespace_only_query():

    is_valid, reason = validate_sql("   ")

    assert is_valid is False


def test_non_string_query():

    is_valid, reason = validate_sql(None)

    assert is_valid is False


def test_excessive_query_length():

    query = "SELECT " + ("1" * 21000)

    is_valid, reason = validate_sql(query)

    assert is_valid is False