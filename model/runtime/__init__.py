"""Open the synthetic MySQL fixture with the report's SQL parser and grading policy."""

from contextlib import contextmanager
from pathlib import Path
import tempfile


@contextmanager
def database(worlds, output=None):
    import sqlglot

    if sqlglot.__version__ != "27.28.1":
        raise RuntimeError("Install sqlglot==27.28.1 for the report's SQL dialect.")
    from .mysql import Fixture, ActorSQL
    from course_sql import Execution

    with tempfile.TemporaryDirectory() as tmp:
        with Fixture(output or Path(tmp) / "mysql", worlds, Path(__file__).parent) as db:
            yield db, lambda: Execution(ActorSQL(db, "ops"))
