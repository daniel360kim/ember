"""Live updates over a real socket."""

import json
import os
import time

import httpx
import numpy as np
import pytest
from studio_support import serving, until
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from ember_sim.runs import Snapshot
from ember_sim.studio import live
from ember_sim.studio.live import Feed, RunIndex, Tail


class Browser:
    """Collects what the server pushes."""

    def __init__(self, socket):
        self.socket, self.seen = socket, []

    def subscribe(self, *run_ids):
        self.socket.send(json.dumps({"subscribe": run_ids}))

    def wait(self, condition, timeout=15):
        """The first message for which ``condition`` holds, from now on or already received."""
        end = time.monotonic() + timeout
        for message in self.seen:
            if condition(message):
                return message
        while True:
            message = json.loads(self.socket.recv(timeout=max(0.0, end - time.monotonic())))
            self.seen.append(message)
            if condition(message):
                return message

    def rows(self, kind, run_id):
        return [row for m in self.seen if m["type"] == kind and m["id"] == run_id for row in m["rows"]]


@pytest.fixture
def port(app):
    with serving(app) as port:
        yield port


@pytest.fixture
def browser(port):
    with connect(f"ws://127.0.0.1:{port}/api/ws") as socket:
        yield Browser(socket)


@pytest.fixture
def store(app):
    return app.state.runs


def status(run, value):
    return lambda m: m["type"] == "run" and m["info"]["id"] == run.id and m["info"]["status"] == value


def test_following_a_run_started_elsewhere(browser, store):
    run = store.create("train", "policy", {})
    run.start()
    run.log(iteration=0, loss=1.0)
    browser.wait(status(run, "running"))

    browser.subscribe(run.id, "20990101-000000-not-there-yet-0000")
    start = browser.wait(lambda m: m["type"] == "metrics")
    assert start == {"type": "metrics", "id": run.id, "rows": [], "next": 1}  # row 0 is history; fetch it

    run.log(iteration=1, loss=0.5)
    run.log(iteration=2, loss=0.25)
    run.message("halfway")
    browser.wait(lambda m: m["type"] == "metrics" and m["next"] == 3)
    assert [r["iteration"] for r in browser.rows("metrics", run.id)] == [1, 2]
    assert browser.wait(lambda m: m["type"] == "log" and m["rows"])["rows"][0]["text"] == "halfway"

    zeros = np.zeros((2, 1))
    snapshot = Snapshot(np.arange(2.0), np.zeros((2, 1, 3)), np.zeros((2, 1, 4)), np.zeros((2, 1, 2)), zeros, zeros, np.ones(1))
    path = run.file("rollouts", "10.npz")
    snapshot.save(path)
    complete = path.read_bytes()
    path.with_name("20.npz").write_bytes(complete[:200])
    assert browser.wait(lambda m: m["type"] == "snapshot") == {"type": "snapshot", "id": run.id, "iteration": 10}
    path.with_name("20.npz").write_bytes(complete)  # only now can it be fetched
    browser.wait(lambda m: m["type"] == "snapshot" and m["iteration"] == 20)

    run.log(iteration=3)
    run.finish()
    browser.wait(status(run, "done"))
    assert browser.rows("metrics", run.id)[-1]["iteration"] == 3  # rows arrive before the news of the end

    store.delete(run.id)
    browser.wait(lambda m: m == {"type": "removed", "id": run.id})


def test_a_job_from_the_browser(browser, port, vehicle):
    url = f"http://127.0.0.1:{port}/api"
    httpx.post(url + "/vehicles", json={"spec": vehicle})
    run_id = httpx.post(url + "/runs", json={"kind": "flight", "config": {"name": "succeed", "vehicle": "test-rocket"}}).json()["id"]
    done = browser.wait(lambda m: m["type"] == "run" and m["info"]["id"] == run_id and m["info"]["status"] == "done")
    assert done["info"]["summary"] == {"apogee": 123.0}


def test_the_end_of_a_run_is_news_at_once(app, store, monkeypatch):
    """For every browser, whether it follows the run or not, and without looking through all runs again."""
    monkeypatch.setattr(live, "SCAN_EVERY", float("inf"))
    index = app.state.index
    first, second = Feed(index), Feed(index)
    for feed in (first, second):
        assert feed.poll() == [] and feed.pause() == live.TICK
    told = []
    with index.listening(lambda: told.append(True)):
        run = store.create("flight", "hop", {})
        index.announce(run.id)
    assert told
    for feed in (first, second):
        assert [m["info"]["status"] for m in feed.poll()] == ["queued"] and feed.pause() == live.QUICK_TICK
    run.finish({"apogee": 1.0})
    for feed in (first, second):
        assert [m["info"]["status"] for m in feed.poll()] == ["done"]
        assert feed.poll() == [] and feed.pause() == live.TICK


@pytest.mark.parametrize("created", ["2026-01-01T00:00:00+00:00", "2026-01-01", "a while ago", None])
def test_runs_that_take_long_are_not_watched_as_closely(app, store, created):
    """Nor are those that do not say when they began, in a file that somebody has edited."""
    run = store.create("train", "overnight", {})
    run.start()
    run.update(created=created)
    feed = Feed(app.state.index)
    assert [m["info"]["status"] for m in feed.poll()] == ["running"] and feed.pause() == live.TICK


def test_a_new_run_does_not_disturb_who_goes_through_the_others(store):
    index = RunIndex(store)
    store.create("flight", "one", {})
    runs = iter(index.scan().items())
    next(runs)
    index.announce(store.create("flight", "two", {}).id)
    assert list(runs) == [] and len(index.scan()) == 2


def test_a_subscription_starts_with_the_newest_snapshot(browser, store):
    run = store.create("train", "policy", {})
    for iteration in (0, 10, 20):
        np.savez(run.file("rollouts", f"{iteration}.npz"), x=1)
    browser.subscribe(run.id)
    assert browser.wait(lambda m: m["type"] == "snapshot")["iteration"] == 20


def test_subscriptions_replace_each_other(browser, store):
    a, b = store.create("train", "a", {}), store.create("train", "b", {})
    browser.subscribe(a.id)
    browser.wait(lambda m: m["type"] == "metrics" and m["id"] == a.id)
    browser.subscribe(b.id)
    browser.wait(lambda m: m["type"] == "metrics" and m["id"] == b.id)
    a.log(iteration=0)
    b.log(iteration=0)
    browser.wait(lambda m: m["type"] == "metrics" and m["rows"])
    b.log(iteration=1)
    browser.wait(lambda m: m["type"] == "metrics" and m["next"] == 2)
    assert browser.rows("metrics", a.id) == []


def test_a_new_socket_hears_about_active_and_recent_runs_only(port, store):
    active, recent, old = (store.create("train", name, {}) for name in ("active", "recent", "old"))
    active.start()
    recent.finish()
    old.finish()
    os.utime(old.path / "run.json", (0, 0))
    with connect(f"ws://127.0.0.1:{port}/api/ws") as socket:
        browser = Browser(socket)
        browser.wait(status(active, "running"))
        browser.wait(status(recent, "done"))
        old.update(name="renamed")
        browser.wait(status(old, "done"))
        assert [m["info"]["name"] for m in browser.seen if m["info"]["id"] == old.id] == ["renamed"]


@pytest.mark.parametrize("message", ["hello", "{}", '{"subscribe": "x"}', '{"subscribe": [1]}', "[]"])
def test_nonsense_closes_the_socket(browser, message):
    browser.socket.send(message)
    with pytest.raises(ConnectionClosed):
        browser.wait(lambda m: False)
    assert browser.socket.close_code == 1007


def test_the_server_stops_with_a_socket_open(app):
    with serving(app) as port:
        socket = connect(f"ws://127.0.0.1:{port}/api/ws")
    until(lambda: socket.close_code is not None)


def test_tail_reads_only_complete_new_lines(tmp_path):
    path = tmp_path / "metrics.jsonl"
    tail = Tail(path)
    assert tail.read() == []
    path.write_bytes(b'{"i": 0}\n{"i": 1}\n{"i"')
    assert tail.read() == [{"i": 0}, {"i": 1}] and tail.lines == 2
    assert tail.read() == []
    with open(path, "ab") as f:
        f.write(': 2, "name": "é\u2028"}\n'.encode())
    assert tail.read() == [{"i": 2, "name": "é\u2028"}] and tail.lines == 3


def test_index_reads_a_run_again_only_when_it_changed(store, monkeypatch):
    runs = [store.create("train", f"{i}", {}) for i in range(3)]
    index = RunIndex(store)
    index.scan()
    read = []
    monkeypatch.setattr(live.json, "loads", lambda text, original=json.loads: read.append(1) or original(text))
    index.scan()
    assert not read
    runs[1].progress(0.5)
    read.clear()
    assert index.scan()[runs[1].id].info["progress"] == 0.5 and len(read) == 1
