"""Stop, crash and resume of a search: the result equals the one of an uninterrupted run."""
import gzip
import json
import shutil

import pytest
from loop_stub import comparable, config, engine, search

from evoim.llm import EngineError, RequestCancelled, ScriptedClient
from evoim.loop import SearchRun, read_calls


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """A complete sequential run that other tests compare with."""
    path = tmp_path_factory.mktemp("reference")
    run, summary = search(path)
    return path, run, summary


class StopsAfter(ScriptedClient):
    """Asks the run to stop, or fails, when the given number of requests is reached."""

    def __init__(self, count, action="stop"):
        super().__init__(engine())
        self.count, self.action, self.run = count, action, None

    def complete(self, messages, seed, cancel=None):
        self.count -= 1
        if self.count == 0:
            if self.action == "stop":
                self.run.request_stop()
            else:
                raise self.action
        return super().complete(messages, seed, cancel)


def interrupted(path, count, action="stop", cfg=None):
    client = StopsAfter(count, action)
    run = SearchRun(cfg or config(), engine(), path, client=client)
    client.run = run
    return run.run()


@pytest.mark.parametrize("count", [1, 7, 16])
def test_stopped_and_resumed_run_equals_an_uninterrupted_one(reference, tmp_path, count):
    summary = interrupted(tmp_path, count)
    assert summary["status"] == "stopped" and summary["calls"] == count
    _, summary = search(tmp_path)
    assert summary["status"] == "finished"
    assert summary["archive_digest"] == reference[2]["archive_digest"]
    assert comparable(tmp_path) == comparable(reference[0])


def test_engine_failure_ends_the_run_without_loss(reference, tmp_path):
    summary = interrupted(tmp_path, 12, EngineError("no answer"))
    assert summary["status"] == "engine_error" and summary["calls"] == 11
    _, summary = search(tmp_path)
    assert summary["archive_digest"] == reference[2]["archive_digest"]


def test_crash_is_repaired_from_the_log(reference, tmp_path):
    """The process dies after an answer was stored and in the middle of writing a record."""
    path = tmp_path / "run"
    shutil.copytree(reference[0], path)
    lines = (path / "calls.jsonl").read_bytes().splitlines(keepends=True)
    keep = 2 + 14                                                     # initial programs and 14 calls
    (path / "calls.jsonl").write_bytes(b"".join(lines[:keep]) + lines[keep][:200])
    answers = (path / "answers.jsonl").read_bytes().splitlines(keepends=True)
    (path / "answers.jsonl").write_bytes(b"".join(answers[:15]) + answers[15][:50])

    class Counting(ScriptedClient):
        requests = 0

        def complete(self, *args):
            Counting.requests += 1
            return super().complete(*args)

    _, summary = search(path, client=Counting(engine()))
    assert summary["archive_digest"] == reference[2]["archive_digest"]
    assert Counting.requests == 15                                    # call 15 is evaluated without a new request
    assert comparable(path) == comparable(reference[0])


def test_resume_with_another_configuration_is_refused(reference, tmp_path):
    path = tmp_path / "run"
    shutil.copytree(reference[0], path)
    for changed in (config(archive={"migration_interval": 5}), config(tuner=False)):
        with pytest.raises(ValueError, match="other values"):
            search(path, changed)
    with pytest.raises(ValueError, match="temperature"):
        search(path, eng=engine(temperature=0.5))
    _, summary = search(path, config(calls=36, workers=2, requests_in_flight=2))       # these may change
    assert summary["calls"] == 36 and summary["status"] == "finished"


def test_changed_archive_rules_are_detected(reference, tmp_path, monkeypatch):
    path = tmp_path / "run"
    shutil.copytree(reference[0], path)
    monkeypatch.setattr("evoim.archive.COMPLEXITY_LIMITS", (1, 2, 3, 4, 5))
    with pytest.raises(RuntimeError, match="does not reproduce"):
        search(path, config(calls=31))
    assert json.loads((path / "summary.json").read_text()) == reference[2]     # a refused resume changes nothing


def test_two_processes_cannot_share_a_run(reference, tmp_path):
    import fcntl
    (tmp_path / "lock").touch()
    with open(tmp_path / "lock") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="another process"):
            search(tmp_path)


def test_packed_run_can_be_read_and_extended(tmp_path):
    _, first = search(tmp_path, config(calls=8, pack=True))
    assert not (tmp_path / "calls.jsonl").exists() and not (tmp_path / "answers.jsonl").exists()
    with gzip.open(tmp_path / "calls.jsonl.gz") as handle:
        assert len(handle.readlines()) == 10
    _, second = search(tmp_path, config(calls=12, pack=False))
    assert second["calls"] == 12
    search(tmp_path / "whole", config(calls=12))
    assert comparable(tmp_path) == comparable(tmp_path / "whole")


def test_asynchronous_run_survives_stops_failures_and_crashes(tmp_path):
    cfg = config(calls=40, requests_in_flight=5, workers=2)
    path = tmp_path / "run"
    done = 0
    for count, action, status in ((6, "stop", "stopped"), (8, EngineError("no answer"), "engine_error")):
        summary = interrupted(path, count, action, cfg)
        assert summary["status"] == status and done < summary["calls"] < 40
        done = summary["calls"]
    # crash: the last three records are lost, their answers are not
    lines = (path / "calls.jsonl").read_bytes().splitlines(keepends=True)
    (path / "calls.jsonl").write_bytes(b"".join(lines[:-3]))
    _, summary = search(path, cfg)
    calls = [r for r in read_calls(path) if r["iteration"]]
    assert summary["status"] == "finished" and summary["calls"] == 40
    assert sorted(r["iteration"] for r in calls) == list(range(1, 41))
    answers = [json.loads(line)["index"] for line in open(path / "answers.jsonl")]
    assert sorted(answers) == list(range(1, 41))                      # no answer was requested twice


def test_stop_during_a_repeated_request_is_a_stop(tmp_path):
    cfg = config(calls=40, requests_in_flight=5, workers=2)

    class Busy(StopsAfter):
        def complete(self, messages, seed, cancel=None):
            self.count -= 1
            if self.count == 0:
                self.run.request_stop()
                raise RequestCancelled("stopped after 1 attempts")
            return ScriptedClient.complete(self, messages, seed, cancel)

    client = Busy(9)
    client.run = SearchRun(cfg, engine(), tmp_path, client=client)
    assert client.run.run()["status"] == "stopped"
    _, summary = search(tmp_path, cfg)
    assert summary["status"] == "finished" and summary["calls"] == 40


def test_time_limit_and_stop_file(tmp_path):
    cfg = config(calls=400, evaluation={"delay": 0.02})
    _, summary = search(tmp_path, cfg, max_seconds=2.0)
    assert summary["status"] == "stopped" and 0 < summary["calls"] < 400
    (tmp_path / "STOP").touch()
    _, again = search(tmp_path, cfg)
    assert again["status"] == "stopped" and again["calls"] == summary["calls"]


def test_evaluator_failure_ends_the_run_and_keeps_the_answer(reference, tmp_path):
    flag = tmp_path / "broken"

    class Breaks(ScriptedClient):
        count = 0

        def complete(self, *args):
            Breaks.count += 1
            if Breaks.count == 6:
                flag.touch()
            return super().complete(*args)

    cfg = config(evaluation={"broken_while": str(flag)})
    _, summary = search(tmp_path / "run", cfg, client=Breaks(engine()))
    assert summary["status"] == "evaluator_error" and "simulator is broken" in summary["message"]
    flag.unlink()
    _, summary = search(tmp_path / "run", cfg)
    assert summary["archive_digest"] == reference[2]["archive_digest"]
