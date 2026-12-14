"""Strict execution-result grading; no natural-language analysis or SQL-string match."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


def compare(rows, want, contract):
    if len(rows) != len(want):
        return "row_count"
    columns = contract["columns"]
    types = contract["types"]
    for a, b in zip(rows, want):
        if list(a) != columns or list(b) != columns:
            return "columns"
        for k in columns:
            x, y = a[k], b[k]
            if x is None or y is None:
                if x is not y:
                    return "null"
                continue
            if types[k] == "text":
                if not isinstance(x, str) or x != str(y):
                    return "text_or_order"
            else:
                try:
                    x, y = Decimal(str(x)), Decimal(str(y))
                    if not x.is_finite() or not y.is_finite():
                        return "nonfinite"
                    if types[k] == "integer":
                        if x != x.to_integral_value() or y != y.to_integral_value():
                            return "integer"
                    elif types[k] == "quantity":
                        pass
                    else:
                        unit = (
                            Decimal(".01") if types[k] == "money" else Decimal(".0001")
                        )
                        x, y = [
                            v.quantize(unit, rounding=ROUND_HALF_UP) for v in (x, y)
                        ]
                    if x != y:
                        return "value_or_order"
                except (InvalidOperation, ValueError, TypeError):
                    return "type"
    return "pass"


def aggregate(task_grades, expected_ids=None):
    """Do not turn an infrastructure failure/missing evaluation into a model zero."""
    if any(g.get("status") == "infrastructure_error" for g in task_grades):
        return {"status": "incomplete_infrastructure"}
    expected_ids = set(expected_ids or [f"T{i:02}" for i in range(1, 29)])
    if (
        len(task_grades) != len(expected_ids)
        or {g["id"] for g in task_grades} != expected_ids
    ):
        return {"status": "incomplete"}
    return {
        "status": "complete",
        "passed": sum(g["status"] == "pass" for g in task_grades),
        "total": len(expected_ids),
    }
