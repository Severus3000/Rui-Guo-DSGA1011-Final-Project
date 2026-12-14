import copy, json, re
from pathlib import Path
import harness as P
import qwen_pair
import scoring

CONFIG = {
    "context": 16384,
    "per_output": 2048,
    "total_input": 131072,
    "total_output": 16384,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "thinking": False,
    "snapshot_cutoff": "2026-07-01",
    "calls": 24,
    "read": 10,
    "execute_sql": 10,
    "seed_base": 73000,
}
ASSETS = Path(__file__).parent / "bank"


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def normalize(request):
    r = copy.deepcopy(request)
    for m in r["messages"]:
        for c in m.get("tool_calls", []):
            if isinstance(c["function"]["arguments"], dict):
                c["function"]["arguments"] = json.dumps(c["function"]["arguments"])
    return r


class TokenBudget:
    def __init__(self, path):
        # Tokenizer only. No model weight loading and no download.
        from mlx_lm.tokenizer_utils import load
        from mlx_lm.server import process_message_content

        self.model = str(path)
        self.tokenizer = load(path, tokenizer_config_extra={"local_files_only": True})
        self.process = process_message_content

    def prompt(self, messages, tools):
        ms = normalize({"messages": messages})["messages"]
        self.process(ms)
        return len(
            self.tokenizer.apply_chat_template(
                ms,
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    def output(self, msg):
        return len(self.tokenizer.encode(json.dumps(msg)))


def episode(card, execution, assets=ASSETS, correct=None):
    ep = P.Episode(
        P.Task(
            card["question"] + "\nExpected output: " + card["expected_output"],
            CONFIG["snapshot_cutoff"],
        ),
        execution,
    )
    if card["start"] != "cold":
        a = assets
        c = next(x for x in read(a / "passed.json")["checks"] if x["id"] == card["id"])
        prefix = c["handoff"]
        if correct is None:
            ep.replay([(prefix["action"], prefix["observation"])])
        else:
            import hashlib

            action = copy.deepcopy(prefix["action"])
            fn = action["tool_calls"][0]["function"]
            if json.loads(fn["arguments"])["sql"] != correct["wrong_sql"]:
                raise ValueError("Starting SQL mismatch")
            fn["arguments"] = json.dumps(dict(sql=correct["correct_sql"]))
            ep.apply(action)
            digest = hashlib.sha256(
                json.dumps(normalize(ep.request()), sort_keys=True).encode()
            ).hexdigest()
            if digest != correct["correct_hash"] or ep.successful_ids != {"q1"}:
                raise ValueError("Paired prompt mismatch")
    return ep


class CachedCompletion:
    def __init__(self, path, backend):
        self.path = Path(path)
        self.backend = backend
        self.cache = read(path) if self.path.exists() else []
        self.index = 0
        self.replayed = 0

    def __call__(self, request):
        req = normalize(request)
        if self.index < len(self.cache):
            event = self.cache[self.index]
            if event["request"] != req:
                raise RuntimeError("Resume request mismatch; refusing stale response")
            response = event["response"]
            self.replayed += 1
        else:
            response = self.backend(req)
            if response.get("model") != req["model"]:
                raise RuntimeError("Unexpected served model")
            if type((response.get("usage") or {}).get("completion_tokens")) is not int:
                raise RuntimeError("Missing completion token usage")
            self.cache.append({"request": req, "response": response})
            write(self.path, self.cache)
        self.index += 1
        return copy.deepcopy(response)


def play(ep, budget, complete, seed):
    from runtime.guard import SQLRejected, SQLLimit

    return qwen_pair.play(
        ep,
        budget,
        complete,
        seed,
        model=budget.model,
        config=CONFIG,
        sql_errors=(SQLRejected, SQLLimit),
    )


def grade(card, ep, db, assets=ASSETS):
    if not ep.submission:
        return {"status": "fail", "states": {}, "sql": None}
    sql = ep.submitted_attempt["sql"]
    a = assets
    gold = read(a / "expected-private.json")[card["id"]]
    contract = read(assets / "contracts.json")[card["id"]]
    grades = {}
    for state in "ABC":
        try:
            rows = db.query(sql, "ops", state, private=True)
        except RuntimeError as err:
            # Known SQL/data errors are query failures; unknown failures must not become model zeros.
            m = re.search(r"ERROR (\d+) ", str(err))
            if m and int(m[1]) in {
                1052,
                1054,
                1055,
                1064,
                1146,
                1242,
                1305,
                1365,
                1582,
                1690,
            }:
                grades[state] = "execution_error"
                continue
            raise
        grades[state] = scoring.compare(rows, gold[state], contract)
    return {
        "status": "pass" if all(v == "pass" for v in grades.values()) else "fail",
        "states": grades,
        "sql": sql,
    }


def run_one(card, ep, db, budget, backend, folder, run_identity, assets=ASSETS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = folder / "identity.json"
    if identity.exists():
        if read(identity) != run_identity:
            raise RuntimeError("Run identity changed; use a fresh output directory")
    else:
        write(identity, run_identity)
    final = folder / "result.json"
    if final.exists():
        return read(final)  # no resampling a completed episode
    complete = CachedCompletion(folder / "calls.json", backend)
    try:
        result = play(
            ep, budget, complete, CONFIG["seed_base"] + int(card["id"][1:]) * 100
        )
        write(folder / "trace.json", result.pop("events"))
        g = grade(card, ep, db, assets)
        row = {
            "evaluation_mode": run_identity.get("purpose", "unspecified"),
            "id": card["id"],
            "start": card["start"],
            "difficulty": card["difficulty"],
            **g,
            **result,
            "attempts": ep.executor.attempts,
            "cached_calls_replayed": complete.replayed,
        }
        write(final, row)
        return row
    except Exception as e:
        write(
            folder / "infrastructure-error.json",
            {
                "id": card["id"],
                "status": "infrastructure_error",
                "error": repr(e),
                "completed": False,
            },
        )
        raise


def http_backend(port, model):
    """Optional loopback transport. Construction performs no request or model loading."""
    from http.client import HTTPConnection

    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("Invalid local port")

    def complete(request):
        if request["model"] != model:
            raise RuntimeError("Model identity mismatch")
        conn = HTTPConnection("127.0.0.1", port, timeout=600)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(normalize(request)).encode(),
                {"Content-Type": "application/json"},
            )
            reply = conn.getresponse()
            raw = reply.read(1048577)
            if reply.status != 200 or len(raw) > 1048576:
                raise RuntimeError(
                    "Local inference transport failed: " + str(reply.status)
                )
            return json.loads(raw)
        finally:
            conn.close()

    return complete
