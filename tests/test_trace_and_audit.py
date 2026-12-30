import pytest

from resiver import DictBackend, StateSchema, Trace, TraceLog, TraceRecorder, audit_arguments
from resiver.trace import StateProbe, bind_arguments


@pytest.mark.parametrize("name", ["log.jsonl", "log.jsonl.gz"])
def test_log_round_trip(traces, tmp_path, name):
    log = TraceLog(traces[:20], StateSchema(static_collections=frozenset({"x"})))
    log.save(tmp_path / name)
    loaded = TraceLog.load(tmp_path / name)
    assert loaded == log
    assert loaded.schema == log.schema


def test_traces_accept_post_states():
    data = {"tool": "f", "args": {}, "pre": {"t": {"1": {"a": 1}}}, "post": {"t": {"1": {"a": 2}}}}
    assert Trace.from_dict(data).changes == [(("t", "1", "a"), 1, 2)]
    with pytest.raises(ValueError, match="needs either"):
        Trace.from_dict({"tool": "f", "args": {}, "pre": {}})


def test_broken_lines_are_located(tmp_path):
    (tmp_path / "log.jsonl").write_text('\n{"tool": "f"}\n')
    with pytest.raises(ValueError, match="line 2"):
        TraceLog.load(tmp_path / "log.jsonl")


def test_probe_follows_references_but_not_through_static_collections():
    state = {
        "orders": {"o-10": {"user": "u-10", "sku": "s-10"}},
        "users": {"u-10": {"friend": "u-20"}, "u-20": {"friend": "u-30"}, "u-30": {}},
        "products": {"s-10": {"related": "s-20"}, "s-20": {}},
    }
    schema = StateSchema(static_collections=frozenset({"products"}))
    entities = StateProbe(DictBackend(state, schema), schema).before({"order_id": "o-10"})
    assert set(entities) == {
        ("orders", "o-10"),
        ("users", "u-10"),
        ("products", "s-10"),
        ("users", "u-20"),
    }


def test_created_records_are_found_through_the_result_without_a_listing():
    class Unlisted(DictBackend):
        def keys(self):
            return None

    state = {"notes": {}}

    def add_note(text):
        state["notes"]["note-1"] = {"text": text}
        return {"id": "note-1"}

    recorder = TraceRecorder(Unlisted(state))
    recorder.wrap(add_note)("hello")
    assert recorder.log[0].changes == [(("notes", "note-1", "text"), None, "hello")]


def test_failed_calls_are_not_recorded():
    def fail():
        raise KeyError("x")

    recorder = TraceRecorder(DictBackend({}))
    with pytest.raises(KeyError):
        recorder.wrap(fail)()
    assert recorder.log == []


def test_bind_arguments_names_everything():
    def tool(a, b=2, **rest):
        """Example."""

    assert bind_arguments(tool, (1,), {"c": 3}) == {"a": 1, "b": 2, "c": 3}


def test_audit_finds_arguments_that_are_never_stored():
    def trace(cabin, bags, stored_cabin):
        pre = {("bookings", "bk-10"): {"cabin": "economy", "bags": 0}}
        changes = [(("bookings", "bk-10", "bags"), 0, bags)]
        if stored_cabin != "economy":
            changes.append((("bookings", "bk-10", "cabin"), "economy", stored_cabin))
        return Trace("update", {"booking": "bk-10", "cabin": cabin, "bags": bags}, pre, changes)

    broken = audit_arguments([trace("business", 1, "economy"), trace("economy", 2, "economy")])
    usage = {item.argument: item for item in broken}
    assert usage["cabin"].suspicious and usage["cabin"].unchanged == 1
    assert not usage["bags"].suspicious and usage["bags"].persisted == 2
    fixed = audit_arguments([trace("business", 1, "business")])
    assert not any(item.suspicious for item in fixed)
