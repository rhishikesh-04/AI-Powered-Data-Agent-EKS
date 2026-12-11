from utils.column_policy import can_access_columns
from pglast import ast, parse_sql

from utils.sql_validator import ALLOWED_TABLES


# Approved columns for numerical aggregation
ALLOWED_NUMERIC_COLUMNS = {
    ("payments", "amount"),
    ("rides", "fare"),
    ("rides", "distance_km"),
    ("rides", "surge_multiplier"),
    ("ratings", "rating")
}

# Approved columns for counting records
ALLOWED_COUNT_COLUMNS = {
    ("users", "user_id"),
    ("vehicles", "vehicle_id"),
    ("rides", "ride_id"),
    ("payments", "payment_id"),
    ("payments", "ride_id"),
    ("ratings", "rating_id")
}

# Approved categorical output
ALLOWED_CATEGORY = ("payments", "payment_method")

# Verified payment categories from Amazon RDS
ALLOWED_PAYMENT_METHODS = {
    "debit_card",
    "credit_card",
    "google_pay",
    "apple_pay",
    "paypal"
}


def can_disclose_result(
    query,
    structured_result=None,
    *,
    query_only=False
):

    try:
        # Enforce column-level access restrictions
        if not can_access_columns(query):
            return False

        statements = parse_sql(query)

        if len(statements) != 1:
            return False

        statement = statements[0].stmt

        if not isinstance(statement, ast.SelectStmt):
            return False

        if (
            not statement.targetList
            or not statement.fromClause
            or statement.withClause is not None
            or statement.intoClause is not None
            or statement.larg is not None
            or statement.rarg is not None
        ):
            return False

        sources = {}

        # Identify actual source tables and their aliases
        def collect_sources(source):

            if isinstance(source, ast.RangeVar):

                if (
                    source.schemaname not in (None, "public")
                    or source.relname not in ALLOWED_TABLES
                ):
                    return False

                # Prevent renaming source columns
                if source.alias and source.alias.colnames:
                    return False

                name = (
                    source.alias.aliasname
                    if source.alias
                    else source.relname
                )

                if name in sources:
                    return False

                sources[name] = source.relname

                return True

            if isinstance(source, ast.JoinExpr):

                # Reject unsupported JOIN aliases
                if source.alias is not None:
                    return False

                return (
                    collect_sources(source.larg)
                    and collect_sources(source.rarg)
                )

            return False

        for source in statement.fromClause:

            if not collect_sources(source):
                return False

        # Resolve a column to its actual source table
        def resolve_column(expression):

            if not isinstance(expression, ast.ColumnRef):
                return None

            if not all(
                isinstance(field, ast.String)
                for field in expression.fields
            ):
                return None

            parts = [
                field.sval
                for field in expression.fields
            ]

            if len(parts) == 1 and len(sources) == 1:

                table = next(iter(sources.values()))

                return table, parts[0]

            if len(parts) == 2:

                table = sources.get(parts[0])

                if table is not None:
                    return table, parts[1]

            return None

        groups = statement.groupClause or ()

        # Only approved categorical grouping is supported
        if groups:

            if (
                len(groups) != 1
                or resolve_column(groups[0]) != ALLOWED_CATEGORY
            ):
                return False

        category_indexes = []
        aggregate_functions = []

        # Inspect actual SELECT expressions, not output aliases
        for index, target in enumerate(statement.targetList):

            expression = target.val

            if isinstance(expression, ast.FuncCall):

                function = tuple(
                    item.sval
                    for item in expression.funcname
                )

                if expression.over is not None:
                    return False

                arguments = expression.args or ()

                if function == ("count",):

                    if not expression.agg_star:

                        if (
                            len(arguments) != 1
                            or resolve_column(arguments[0])
                            not in ALLOWED_COUNT_COLUMNS
                        ):
                            return False

                elif function in {
                    ("sum",),
                    ("avg",),
                    ("min",),
                    ("max",)
                }:

                    if (
                        len(arguments) != 1
                        or resolve_column(arguments[0])
                        not in ALLOWED_NUMERIC_COLUMNS
                    ):
                        return False

                else:
                    return False

                aggregate_functions.append(function)

            elif (
                groups
                and resolve_column(expression) == ALLOWED_CATEGORY
            ):

                category_indexes.append(index)

            else:

                # Reject unrestricted raw column output
                return False

        # Require at least one approved aggregate
        if not aggregate_functions:
            return False

        # Grouped output must include its category
        if bool(groups) != bool(category_indexes):
            return False

        # Pre-execution validation does not require result rows
        if query_only:
            return True

        # Preserve legacy single-count compatibility
        if structured_result is None:

            return (
                len(statement.targetList) == 1
                and aggregate_functions == [("count",)]
                and not groups
            )

        columns = structured_result.get("columns", [])
        rows = structured_result.get("rows", [])

        if len(columns) != len(statement.targetList):
            return False

        for row in rows:

            if (
                not isinstance(row, (tuple, list))
                or len(row) != len(columns)
            ):
                return False

            # Allow only known payment category values
            for index in category_indexes:

                value = row[index]

                if (
                    not isinstance(value, str)
                    or value.casefold()
                    not in ALLOWED_PAYMENT_METHODS
                ):
                    return False

        return True

    except Exception:

        # Fail closed if the disclosure policy fails
        return False