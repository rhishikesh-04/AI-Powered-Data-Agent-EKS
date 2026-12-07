from pglast import parse_sql, ast


# Approved database tables
ALLOWED_TABLES = {
    "users",
    "vehicles",
    "rides",
    "payments",
    "ratings",
}


# Approved SQL functions
ALLOWED_FUNCTIONS = {
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "round",
    "abs",
    "lower",
    "upper",
    "length",
    "date_trunc",
    "extract",
}


# Approved SQL operators
ALLOWED_OPERATORS = {
    "=", "!=", "<>", "<", ">", "<=", ">=",
    "+", "-", "*", "/", "%",
    "~~", "!~~", "~~*", "!~~*",
}


# Approved PostgreSQL AST node types
ALLOWED_NODES = {
    "SelectStmt",
    "ResTarget",
    "ColumnRef",
    "RangeVar",
    "RangeSubselect",
    "Alias",
    "JoinExpr",
    "FuncCall",
    "A_Expr",
    "A_Const",
    "A_Star",
    "Integer",
    "Float",
    "String",
    "Boolean",
    "BoolExpr",
    "NullTest",
    "BooleanTest",
    "SortBy",
    "SubLink",
    "CaseExpr",
    "CaseWhen",
    "CoalesceExpr",
    "MinMaxExpr",
}


class SQLValidationError(ValueError):
    pass
class SQLResultLimitError(SQLValidationError):
    pass

def inspect_node(node):

    # Recursively inspect collections of AST nodes
    if isinstance(node, (tuple, list)):

        for child in node:
            inspect_node(child)

        return

    if not isinstance(node, ast.Node):
        return

    node_type = type(node).__name__

    # Reject unsupported AST node types
    if node_type not in ALLOWED_NODES:
        raise SQLValidationError(
            f"Unsupported SQL operation: {node_type}"
        )

    # Inspect SELECT statements
    if isinstance(node, ast.SelectStmt):

        if node.intoClause is not None:
            raise SQLValidationError(
                "SELECT INTO is not allowed."
            )

        if node.lockingClause:
            raise SQLValidationError(
                "Row locking is not allowed."
            )

        if node.withClause is not None:
            raise SQLValidationError(
                "CTE queries are not currently allowed."
            )

    # Validate database tables and schemas
    if isinstance(node, ast.RangeVar):

        if node.catalogname is not None:
            raise SQLValidationError(
                "Catalog-qualified tables are not allowed."
            )

        if node.schemaname not in (None, "public"):
            raise SQLValidationError(
                "Unauthorized database schema."
            )

        if node.relname not in ALLOWED_TABLES:
            raise SQLValidationError(
                "Unauthorized database table."
            )

    # Validate SQL functions
    if isinstance(node, ast.FuncCall):

        function_parts = tuple(
            item.sval for item in node.funcname
        )

        if len(function_parts) == 1:

            function_name = function_parts[0]

        elif (
            len(function_parts) == 2
            and function_parts[0] == "pg_catalog"
        ):

            function_name = function_parts[1]

        else:
            raise SQLValidationError(
                "Unauthorized function schema."
            )

        if function_name not in ALLOWED_FUNCTIONS:
            raise SQLValidationError(
                "Unauthorized SQL function."
            )

    # Validate SQL operators
    if isinstance(node, ast.A_Expr):

        operator_parts = tuple(
            item.sval for item in (node.name or ())
        )

        if (
            len(operator_parts) != 1
            or operator_parts[0] not in ALLOWED_OPERATORS
        ):
            raise SQLValidationError(
                "Unauthorized SQL operator."
            )

    # Reject custom ORDER BY operators
    if isinstance(node, ast.SortBy):

        if node.useOp:
            raise SQLValidationError(
                "Custom sorting operators are not allowed."
            )

    # Recursively inspect all child nodes
    for attribute in node:

        child = getattr(node, attribute)

        inspect_node(child)


def validate_sql(query: str) -> tuple[bool, str]:

    # Reject empty or invalid input
    if not isinstance(query, str) or not query.strip():
        return False, "SQL query cannot be empty."

    # Restrict unusually large SQL statements
    if len(query) > 20000:
        return False, "SQL query exceeds maximum length."

    try:

        statements = parse_sql(query)

        # Only one SQL statement is permitted
        if len(statements) != 1:
            return False, "Only one SQL statement is allowed."

        statement = statements[0].stmt

        # Only SELECT statements are permitted
        if not isinstance(statement, ast.SelectStmt):
            return False, "Only SELECT queries are allowed."

        # Inspect the complete SQL structure
        inspect_node(statement)

        return True, "SQL validation passed."

    except SQLValidationError as error:

        return False, str(error)

    except Exception:

        # Fail closed if parsing or inspection fails
        return False, "SQL parsing or validation failed."