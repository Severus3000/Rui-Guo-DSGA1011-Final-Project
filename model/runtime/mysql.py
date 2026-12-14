"""Isolated MySQL fixture. The agent sees state A and the grader can query A, B and C."""

import json, subprocess, time, uuid, re, xml.etree.ElementTree as ET
from pathlib import Path
from .guard import validate_sql, SQLRejected, SQLExecutionError, SQLLimit

TABLES = [
    "stores",
    "users",
    "buildings",
    "business_options",
    "orders",
    "order_store_splits",
    "order_salesperson_splits",
    "order_category_quantities",
    "order_payment_entries",
    "user_store_memberships",
    "approval_requests",
    "employee_daily_reports",
    "employee_daily_report_sources",
]
HEADER = re.compile(
    r"\AERROR ([0-9]+) \(([A-Z0-9]{5})\)(?: at line [0-9]+)?: (.+)\s*\Z", re.DOTALL
)


def classify(stderr, returncode, policy):
    if returncode != 1:
        return "fatal", None
    m = HEADER.fullmatch(stderr)
    if not m or re.search(r"^ERROR [0-9]+ \(", m.group(3), re.MULTILINE):
        return "fatal", None
    code, state = m.group(1), m.group(2)
    entry = policy["codes"].get(code)
    if not entry or state != entry["sqlstate"]:
        return "fatal", int(code)
    return entry["action"], int(code)


def safe_message(stderr):
    return re.sub(r"train\d+_[abc]", "<database>", stderr)[:500]


IMAGE = "mysql@sha256:f90d1aeb92a5c7b3a4178a3052d8bc27b1f52a811aacb27b619c10b778b9f281"


def literal(v):
    if v is None:
        return "NULL"
    if isinstance(v, int):
        return str(v)
    return "'" + str(v).replace("\\", "\\\\").replace("'", "''") + "'"


class Fixture:
    def __init__(self, out, worlds, resources):
        self.resources = resources
        self.policy = json.loads((resources / "sql-error-policy.json").read_text())
        self.worlds = worlds
        self.out = Path(out)
        self.name = "retail-oec-" + uuid.uuid4().hex[:10]
        self.created = False

    def raw(self, sql, db=None, user="root", xml=False):
        return subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                self.name,
                "mysql",
                "--batch",
                "--binary-mode",
                "--skip-reconnect",
                "--default-character-set=utf8mb4",
                "-u" + user,
            ]
            + (["--xml"] if xml else [])
            + ([db] if db else []),
            input=sql,
            text=True,
            capture_output=True,
            timeout=10,
        )

    def admin(self, sql, db=None):
        p = self.raw(sql, db)
        if p.returncode:
            raise RuntimeError(p.stderr[:500])
        return p.stdout

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=False)
        try:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--pull=never",
                    "-d",
                    "--name",
                    self.name,
                    "--network",
                    "none",
                    "--memory",
                    "1g",
                    "--cpus",
                    "2",
                    "--tmpfs",
                    "/var/lib/mysql:rw,size=768m",
                    "-e",
                    "MYSQL_ALLOW_EMPTY_PASSWORD=yes",
                    IMAGE,
                ],
                check=True,
                capture_output=True,
            )
            self.created = True
            for _ in range(45):
                logs = subprocess.run(
                    ["docker", "logs", self.name], capture_output=True, text=True
                )
                if (
                    "MySQL init process done. Ready for start up."
                    in logs.stdout + logs.stderr
                    and self.raw("SELECT 1").returncode == 0
                ):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("mysql_start_timeout")
            self.admin("CREATE USER 'grader'@'localhost';")
            physical = "train01"
            self.admin(f"CREATE USER 'actor_{physical}'@'localhost';")
            for st in "ABC":
                name = physical + "_" + st.lower()
                sql = f"CREATE DATABASE {name};USE {name};"
                sql += (self.resources / "schema.sql").read_text()
                sql += (self.resources / "extra.sql").read_text()
                for table in TABLES:
                    for row in self.worlds[st][table]:
                        sql += f"INSERT INTO {table} ({','.join(row)}) VALUES ({','.join(literal(v) for v in row.values())});"
                sql += f"GRANT SELECT ON {name}.* TO grader@localhost;"
                if st == "A":
                    sql += f"GRANT SELECT ON {name}.* TO actor_{physical}@localhost;"
                self.admin(sql)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        if self.created:
            p = subprocess.run(
                ["docker", "logs", self.name], capture_output=True, text=True
            )
            (self.out / "mysql.log").write_text(p.stdout + p.stderr)
            p = subprocess.run(
                ["docker", "stop", self.name],
                capture_output=True,
                text=True,
                timeout=40,
            )
            (self.out / "container.json").write_text(
                json.dumps(
                    {"name": self.name, "stopped": p.returncode == 0, "retained": True}
                )
            )

    def query(self, sql, world, state, private=False):
        sql = validate_sql(sql)
        if world != "ops" or state not in ["A", "B", "C"]:
            raise SQLRejected("database_scope")
        if not private and state != "A":
            raise SQLRejected("hidden_state_denied")
        world = "train01"
        user = "grader" if private else "actor_" + world.lower()
        db = world.lower() + "_" + state.lower()
        p = self.raw(
            "SET SESSION MAX_EXECUTION_TIME=3000; SET SESSION SQL_SELECT_LIMIT=1001; START TRANSACTION READ ONLY; "
            + sql
            + "; ROLLBACK;",
            db,
            user,
            True,
        )
        if p.returncode:
            action, _ = classify(p.stderr, p.returncode, self.policy)
            if action == "feedback":
                raise SQLExecutionError(safe_message(p.stderr))
            if action == "limit":
                raise SQLLimit("sql_timeout")
            raise RuntimeError("sql_backend_error:" + safe_message(p.stderr))
        if len(p.stdout.encode()) > 1048576:
            raise SQLLimit("sql_output_bytes")
        rows = []
        for row in ET.fromstring(p.stdout).findall("row"):
            fields = row.findall("field")
            names = [f.attrib["name"] for f in fields]
            if len(set(names)) != len(names):
                raise SQLExecutionError("duplicate_columns")
            rows.append(
                {
                    f.attrib["name"]: None
                    if f.attrib.get("{http://www.w3.org/2001/XMLSchema-instance}nil")
                    == "true"
                    else f.text or ""
                    for f in fields
                }
            )
        if len(rows) > 1000:
            raise SQLLimit("sql_row_limit")
        return rows


class ActorSQL:
    def __init__(self, db, world):
        self.db = db
        self.world = world

    def execute(self, sql, state):
        return self.db.query(sql, self.world, state, private=False)
