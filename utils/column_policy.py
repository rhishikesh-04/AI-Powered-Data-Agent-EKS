from pglast import ast, parse_sql

from utils.sql_validator import validate_sql


# Approved source columns for analytical queries
ALLOWED_COLUMNS = {
    "users": {
        "user_id",
        "city",
        "province",
        "user_type",
        "signup_date",
        "is_active"
    },

    "vehicles": {
        "vehicle_id",
        "driver_id",
        "make",
        "model",
        "year",
        "color",
        "is_active"
    },

    "rides": {
        "ride_id",
        "rider_id",
        "driver_id",
        "requested_at",
        "pickup_time",
        "dropoff_time",
        "distance_km",
        "fare",
        "surge_multiplier",
        "status"
    },

    "payments": {
        "payment_id",
        "ride_id",
        "user_id",
        "amount",
        "payment_method",
        "payment_status",
        "payment_time"
    },

    "ratings": {
        "rating_id",
        "ride_id",
        "rider_id",
        "driver_id",
        "rating",
        "rated_at"
    }
}


def collect_sources(node, sources):

    # Resolve database tables and their aliases
    if isinstance(node, ast.RangeVar):

        if (
            node.schemaname not in (None, "public")
            or node.relname not in ALLOWED_COLUMNS
        ):
            return False

        # Prevent source column renaming
        if node.alias and node.alias.colnames:
            return False

        name = (
            node.alias.aliasname
            if node.alias
            else node.relname
        )

        if name in sources:
            return False

        sources[name] = node.relname

        return True

    # Support explicit JOIN conditions
    if isinstance(node, ast.JoinExpr):

        if (
            node.alias is not None
            or node.isNatural
            or node.usingClause
            or node.join_using_alias is not None
        ):
            return False

        return (
            collect_sources(node.larg, sources)
            and collect_sources(node.rarg, sources)
        )

    # Reject unsupported derived table structures
    return False


def validate_column_reference(node, scopes):

    # Reject wildcard and unsupported references
    if not all(
        isinstance(field, ast.String)
        for field in node.fields
    ):
        return False

    parts = [
        field.sval
        for field in node.fields
    ]

    # Unqualified column: require one local table
    if len(parts) == 1:

        local_sources = scopes[-1]

        if len(local_sources) != 1:
            return False

        table = next(iter(local_sources.values()))

        return parts[0] in ALLOWED_COLUMNS[table]

    # Qualified column: resolve table or alias
    if len(parts) == 2:

        alias, column = parts

        # Search from inner query to outer query
        for scope in reversed(scopes):

            if alias in scope:

                table = scope[alias]

                return column in ALLOWED_COLUMNS[table]

        return False

    return False


def inspect_select(statement, outer_scopes):

    if (
        not statement.fromClause
        or statement.withClause is not None
        or statement.intoClause is not None
        or statement.larg is not None
        or statement.rarg is not None
    ):
        return False

    local_sources = {}

    for source in statement.fromClause:

        if not collect_sources(source, local_sources):
            return False

    scopes = outer_scopes + [local_sources]

    # Inspect every SQL clause
    for attribute in statement:

        child = getattr(statement, attribute)

        if not inspect_expression(child, scopes):
            return False

    return True


def inspect_expression(node, scopes):

    if isinstance(node, (tuple, list)):

        return all(
            inspect_expression(child, scopes)
            for child in node
        )

    if not isinstance(node, ast.Node):
        return True

    # Handle nested and correlated SELECT queries
    if isinstance(node, ast.SelectStmt):

        return inspect_select(node, scopes)

    # Validate each actual column reference
    if isinstance(node, ast.ColumnRef):

        return validate_column_reference(
            node,
            scopes
        )

    # Recursively inspect remaining AST nodes
    for attribute in node:

        child = getattr(node, attribute)

        if not inspect_expression(child, scopes):
            return False

    return True


def can_access_columns(query):

    try:

        # Retain existing SQL safety validation
        is_valid, _ = validate_sql(query)

        if not is_valid:
            return False

        statements = parse_sql(query)

        if len(statements) != 1:
            return False

        statement = statements[0].stmt

        if not isinstance(statement, ast.SelectStmt):
            return False

        return inspect_select(statement, [])

    except Exception:

        # Fail closed on unsupported SQL structures
        return False