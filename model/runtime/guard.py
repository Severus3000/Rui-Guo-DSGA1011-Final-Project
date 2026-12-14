"""Read-only SQL compatibility: no business rewrites or schema suggestions."""

import sqlglot
from sqlglot import exp


class SQLRejected(ValueError):
    pass


class SQLExecutionError(RuntimeError):
    pass


class SQLLimit(RuntimeError):
    pass


TABLES = {
    "stores",
    "users",
    "orders",
    "order_payment_entries",
    "order_store_splits",
    "order_salesperson_splits",
    "order_category_quantities",
    "user_store_memberships",
}
FUNCTIONS = {
    "SUM",
    "COUNT",
    "COALESCE",
    "GREATEST",
    "LEAST",
    "ROUND",
    "ABS",
    "MIN",
    "MAX",
    "AVG",
    "CAST",
    "DATE",
    "DATE_ADD",
    "DATE_SUB",
    "YEAR",
    "MONTH",
    "DAY",
    "NULLIF",
    "IF",
    "IFNULL",
    "CONCAT",
    "LOWER",
    "UPPER",
    "AND",
    "OR",
    "EXISTS",
}

TABLES |= {
    "buildings",
    "business_options",
    "approval_requests",
    "employee_daily_reports",
    "employee_daily_report_sources",
}
from sqlglot.errors import TokenError, ParseError
from sqlglot.tokens import TokenType


def validate_sql(sql):
    if not isinstance(sql, str) or not sql.strip() or len(sql) > 24000:
        raise SQLRejected("sql_size")
    # Keep client escapes forbidden. Tokenization distinguishes quoted data from syntax.
    if "\\" in sql:
        raise SQLRejected("sql_lexical_guard")
    try:
        tokens = sqlglot.tokenize(sql, read="mysql")
    except TokenError as e:
        raise ParseError("invalid_sql_tokens") from e
    if any(t.comments for t in tokens):
        raise SQLRejected("sql_comments_denied")
    if any(t.token_type == TokenType.INTO for t in tokens):
        raise SQLRejected("forbidden_ast")
    if any(
        t.token_type in (TokenType.PARAMETER, TokenType.SESSION_PARAMETER)
        for t in tokens
    ):
        raise SQLRejected("sql_variables_denied")
    semis = [i for i, t in enumerate(tokens) if t.token_type == TokenType.SEMICOLON]
    if semis:
        if semis != [len(tokens) - 1]:
            raise SQLRejected("multiple_statements")
        sql = sql[: tokens[-1].start].rstrip()
    trees = sqlglot.parse(sql, read="mysql")
    if len(trees) != 1 or not isinstance(trees[0], (exp.Select, exp.Union)):
        raise SQLRejected("select_only")
    tree = trees[0]
    forbidden = {
        "Insert",
        "Update",
        "Delete",
        "Create",
        "Drop",
        "Alter",
        "Command",
        "Into",
        "Lock",
        "Transaction",
        "Set",
        "Use",
        "Grant",
        "Revoke",
        "Merge",
        "Placeholder",
        "Parameter",
    }
    for n in tree.walk():
        if type(n).__name__ in forbidden:
            raise SQLRejected("forbidden_ast")
        if isinstance(n, exp.With) and n.args.get("recursive"):
            raise SQLRejected("recursive_cte")
        if isinstance(n, exp.Func):
            name = (
                n.name.upper() if isinstance(n, exp.Anonymous) else n.sql_name().upper()
            )
            # Exact safe classes, not arbitrary functions sharing a similar name.
            safe = isinstance(
                n,
                (
                    exp.TimeToStr,
                    exp.RowNumber,
                    exp.DateDiff,
                    exp.TsOrDsToDate,
                    exp.Trim,
                ),
            )
            month_cast = isinstance(n, exp.TsOrDsToDate) and isinstance(
                n.parent, exp.Month
            )
            if (
                name not in FUNCTIONS
                and not isinstance(n, (exp.Case, exp.If))
                and not safe
                and not month_cast
            ):
                raise SQLRejected("function_not_allowed:" + name)
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    unknown = False
    for t in tree.find_all(exp.Table):
        if t.db or t.catalog:
            raise SQLRejected("table_not_allowed")
        unknown |= t.name.lower() not in TABLES | ctes
    for c in tree.find_all(exp.Column):
        if c.db or c.catalog:
            raise SQLRejected("qualified_column")
    # Only after all safety checks. No DB access and no correct-name hint.
    if unknown:
        raise SQLExecutionError("unknown_table_in_query")
    return sql
