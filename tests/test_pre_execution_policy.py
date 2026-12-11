import importlib
import pytest

from unittest.mock import patch
from Models.schema import AgentSchema
from utils.sql_validator import SQLValidationError


sql_module = importlib.import_module("agents.sql_analyst")


def make_state(query, **overrides):

    data = {
        "messages": [],
        "user_question": "Analyze the requested data.",
        "sql_intent": "read_only",
        "curated_ques": "Analyze database records.",
        "prompt_query_context": "",
        "generated_sql_query": query,
        "is_safe": "Yes",
        "comments": "",
        "sql_query_execution_result": "",
        "structured_sql_result": None,
        "final_answer": ""
    }

    data.update(overrides)

    return AgentSchema(**data)


# Test 1: Restricted queries never reach execution
@pytest.mark.parametrize(
    "query",
    [
        "SELECT email FROM public.users;",

        "SELECT phone_number FROM public.users;",

        "SELECT phone_number AS total FROM public.users;",

        "SELECT MIN(phone_number) FROM public.users;",

        "SELECT * FROM public.users;",

        "SELECT COUNT(email) FROM public.users;"
    ]
)
def test_restricted_query_never_accesses_database(query):

    state = make_state(query)

    with patch.object(
        sql_module, "DatabaseUtil"
    ) as mock_database:

        with pytest.raises(SQLValidationError):

            sql_module.execute_sql(state)

        mock_database.assert_not_called()


# Test 2: Approved analytical queries
@pytest.mark.parametrize(
    "query, columns, rows",
    [
        (
            "SELECT COUNT(*) FROM public.users;",
            ["count"],
            [(10000,)]
        ),
        (
            "SELECT COUNT(DISTINCT r.ride_id) "
            "FROM public.rides r "
            "INNER JOIN public.payments p "
            "ON r.ride_id = p.ride_id;",
            ["count"],
            [(16073,)]
        ),
        (
            "SELECT payment_method, COUNT(*) "
            "FROM public.payments "
            "GROUP BY payment_method;",
            ["payment_method", "count"],
            [("debit_card", 5000), ("credit_card", 3000)]
        )
    ]
)
def test_approved_query_execution(
    monkeypatch, query, columns, rows
):

    monkeypatch.setenv("host", "test-host")
    monkeypatch.setenv("port", "5432")
    monkeypatch.setenv("user", "test-user")
    monkeypatch.setenv("password", "test-password")
    monkeypatch.setenv("database", "test-database")

    state = make_state(query)

    with patch.object(
        sql_module, "DatabaseUtil"
    ) as mock_database:

        mock_database.return_value.execute_sql.return_value = {
            "columns": columns,
            "rows": rows
        }

        result = sql_module.execute_sql(state)

        assert result["structured_sql_result"] == {
            "columns": columns,
            "rows": rows
        }

        assert result["sql_query_execution_result"] == str(rows)

        mock_database.assert_called_once()

        mock_database.return_value.execute_sql.assert_called_once_with(
            query,
            structured=True
        )


# Test 3: Unapproved execution states
@pytest.mark.parametrize(
    "overrides",
    [
        {"sql_intent": "prohibited"},
        {"sql_intent": "unclear"},
        {"is_safe": "No"}
    ]
)
def test_unapproved_state_never_accesses_database(overrides):

    state = make_state(
        "SELECT COUNT(*) FROM public.users;",
        **overrides
    )

    with patch.object(
        sql_module, "DatabaseUtil"
    ) as mock_database:

        with pytest.raises(SQLValidationError):

            sql_module.execute_sql(state)

        mock_database.assert_not_called()


# Test 4: Source column alias protection
def test_source_column_alias_blocked():

    query = (
        "SELECT AVG(p.amount) "
        "FROM public.payments AS p(amount);"
    )

    assert sql_module.can_disclose_result(
        query,
        query_only=True
    ) is False

@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) FROM public.users "
        "WHERE email IS NOT NULL;",

        "SELECT COUNT(*) FROM public.users "
        "WHERE phone IS NOT NULL;",

        "SELECT COUNT(*) FROM public.users "
        "WHERE first_name = 'Test';",

        "SELECT COUNT(*) FROM public.vehicles "
        "WHERE license_plate IS NOT NULL;",

        "SELECT COUNT(*) FROM public.rides "
        "WHERE pickup_latitude > 10;",

        "SELECT COUNT(*) FROM public.payments "
        "WHERE transaction_id IS NOT NULL;",

        "SELECT COUNT(*) FROM public.ratings "
        "WHERE comment IS NOT NULL;",

        "SELECT COUNT(*) FROM public.users u "
        "JOIN public.users v ON u.email = v.email;",

        "SELECT COUNT(*) FROM public.users u "
        "WHERE EXISTS (SELECT 1 FROM public.payments p "
        "WHERE p.user_id = u.user_id "
        "AND u.phone IS NOT NULL);",

        "SELECT COUNT(*) FROM public.users "
        "ORDER BY MAX(email);"
    ]
)
def test_restricted_column_access(query):

    state = make_state(query)

    with patch.object(
        sql_module, "DatabaseUtil"
    ) as mock_database:

        with pytest.raises(SQLValidationError):

            sql_module.execute_sql(state)

        mock_database.assert_not_called()

@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) FROM public.users;",

        "SELECT COUNT(*) FROM public.users "
        "WHERE is_active = TRUE;",

        "SELECT COUNT(*) FROM public.users "
        "WHERE city = 'Pune';",

        "SELECT AVG(amount) FROM public.payments;",

        "SELECT COUNT(DISTINCT r.ride_id) "
        "FROM public.rides r "
        "INNER JOIN public.payments p "
        "ON r.ride_id = p.ride_id;",

        "SELECT COUNT(*) FROM public.rides r "
        "WHERE NOT EXISTS ("
        "SELECT 1 FROM public.payments p "
        "WHERE p.ride_id = r.ride_id);"
    ]
)
def test_approved_column_access(query):

    from utils.column_policy import can_access_columns

    assert can_access_columns(query) is True

    assert sql_module.can_disclose_result(
        query,
        query_only=True
    ) is True

@pytest.mark.parametrize(
    "query",
    [
        "SELECT AVG(fare) FROM public.rides;",

        "SELECT SUM(distance_km) FROM public.rides;",

        "SELECT AVG(surge_multiplier) FROM public.rides;",

        "SELECT AVG(rating) FROM public.ratings;",

        "SELECT COUNT(DISTINCT vehicle_id) "
        "FROM public.vehicles;",

        "SELECT COUNT(payment_id) "
        "FROM public.payments;",

        "SELECT COUNT(rating_id) "
        "FROM public.ratings;",

        "SELECT SUM(fare), AVG(fare), MAX(fare) "
        "FROM public.rides;"
    ]
)
def test_expanded_analytical_capabilities(query):

    from utils.column_policy import can_access_columns

    assert can_access_columns(query) is True

    assert sql_module.can_disclose_result(
        query,
        query_only=True
    ) is True

@pytest.mark.parametrize(
    "query",
    [
        "SELECT MAX(user_id) FROM public.users;",

        "SELECT AVG(pickup_latitude) "
        "FROM public.rides;",

        "SELECT SUM(payment_id) "
        "FROM public.payments;",

        "SELECT MIN(driver_id) "
        "FROM public.vehicles;"
    ]
)
def test_restricted_numeric_aggregation(query):

    state = make_state(query)

    with patch.object(
        sql_module, "DatabaseUtil"
    ) as mock_database:

        with pytest.raises(SQLValidationError):

            sql_module.execute_sql(state)

        mock_database.assert_not_called()

@pytest.mark.parametrize(
    "category",
    [
        "debit_card",
        "credit_card",
        "google_pay",
        "apple_pay",
        "paypal"
    ]
)
def test_verified_payment_categories(category):

    query = (
        "SELECT payment_method, COUNT(*) "
        "FROM public.payments "
        "GROUP BY payment_method;"
    )

    result = {
        "columns": ["payment_method", "count"],
        "rows": [(category, 100)]
    }

    assert sql_module.can_disclose_result(
        query,
        result
    ) is True


@pytest.mark.parametrize(
    "category",
    [
        "card",
        "cash",
        "upi",
        "unknown",
        "<script>alert(1)</script>"
    ]
)
def test_unapproved_payment_categories(category):

    query = (
        "SELECT payment_method, COUNT(*) "
        "FROM public.payments "
        "GROUP BY payment_method;"
    )

    result = {
        "columns": ["payment_method", "count"],
        "rows": [(category, 100)]
    }

    assert sql_module.can_disclose_result(
        query,
        result
    ) is False

@pytest.mark.parametrize(
    "query",
    [
        "UNSUPPORTED_REQUEST",
        "SELECT email FROM public.users;",
        "DELETE FROM public.users;"
    ]
)
def test_safe_rejection_response(query):

    state = make_state(
        query,
        is_safe="No",
        comments="Internal validation details",
        sql_query_execution_result="Unapproved result",
        structured_sql_result={
            "columns": ["email"],
            "rows": [("example@example.com",)]
        }
    )

    result = sql_module.canceled_sql(state)

    assert result["is_safe"] == "No"

    assert result["generated_sql_query"] == ""

    assert result["sql_query_execution_result"] == ""

    assert result["structured_sql_result"] is None

    assert "Internal validation details" not in result["final_answer"]

    assert "example@example.com" not in result["final_answer"]

    assert "UNSUPPORTED_REQUEST" not in result["final_answer"]

    assert len(result["messages"]) == 1

    assert (
        result["messages"][0].content
        == result["final_answer"]
    )

@pytest.mark.parametrize(
    "query, value, expected",
    [
        (
            "SELECT AVG(fare) AS average_fare_per_ride "
            "FROM public.rides;",
            "51.8952995000000000",
            "The average ride fare is **51.90**."
        ),
        (
            "SELECT SUM(distance_km) AS total_distance_km "
            "FROM public.rides;",
            "330012.20",
            "The total recorded ride distance is "
            "**330,012.20 km**."
        ),
        (
            "SELECT AVG(rating) AS average_rating "
            "FROM ratings;",
            "4.4270000000000000",
            "The average rating across all recorded "
            "ratings is **4.43**."
        )
    ]
)
def test_contextual_numeric_answer(
    monkeypatch, query, value, expected
):

    from decimal import Decimal

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        "false"
    )

    rows = [(Decimal(value),)]

    state = make_state(
        query,
        structured_sql_result={
            "columns": ["result"],
            "rows": rows
        },
        sql_query_execution_result=str(rows)
    )

    with patch.object(sql_module, "pick_llm") as mock_llm:

        result = sql_module.represent_final_answer(state)

        assert result["final_answer"] == expected

        mock_llm.assert_not_called()

@pytest.mark.parametrize(
    "query",
    [
        "SELECT AVG(fare) FROM rides WHERE ride_id > 100;",
        "SELECT AVG(amount) FROM payments;",
        "SELECT AVG(DISTINCT fare) FROM rides;",
        "SELECT SUM(fare), AVG(fare) FROM rides;"
    ]
)
def test_unsupported_numeric_formatting(query):

    from decimal import Decimal

    rows = [(Decimal("100.50"),)]

    state = make_state(
        query,
        structured_sql_result={
            "columns": ["result"],
            "rows": rows
        },
        sql_query_execution_result=str(rows)
    )

    assert sql_module.generate_numeric_answer(state) is None

@pytest.mark.parametrize(
    "value",
    [None, True, "51.90", "NaN"]
)
def test_invalid_numeric_formatting(value):

    from decimal import Decimal

    if value == "NaN":
        value = Decimal("NaN")

    rows = [(value,)]

    state = make_state(
        "SELECT AVG(fare) FROM public.rides;",
        structured_sql_result={
            "columns": ["avg"],
            "rows": rows
        },
        sql_query_execution_result=str(rows)
    )

    assert sql_module.generate_numeric_answer(state) is None

@pytest.mark.parametrize(
    "method, expected",
    [
        ("debit_card", "Debit Card"),
        ("credit_card", "Credit Card"),
        ("google_pay", "Google Pay"),
        ("apple_pay", "Apple Pay"),
        ("paypal", "PayPal"),
        ("unknown", None)
    ]
)
def test_professional_payment_labels(
    monkeypatch, method, expected
):

    monkeypatch.setenv(
        "ENABLE_GROUNDED_SQL_ANSWERS",
        "true"
    )

    query = (
        "SELECT payment_method, COUNT(*) "
        "FROM public.payments "
        "GROUP BY payment_method;"
    )

    rows = [(method, 3317)]

    state = make_state(
        query,
        structured_sql_result={
            "columns": ["payment_method", "count"],
            "rows": rows
        },
        sql_query_execution_result=str(rows)
    )

    complex_answer = sql_module.generate_complex_answer(state)

    tabular_answer = sql_module.generate_tabular_answer(state)

    if expected is None:

        assert complex_answer is None
        assert tabular_answer is None

    else:

        assert expected in complex_answer
        assert expected in tabular_answer

        assert "3,317" in complex_answer
        assert "3,317" in tabular_answer