import pytest

import src.auth_log as al
import src.auth_store as store
import src.live_pipeline as lp
from src import demo_traffic as dt


@pytest.fixture()
def live(tmp_path, monkeypatch):
    monkeypatch.setattr(al, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(al, "EVENT_FILE", tmp_path / "auth_events.csv")
    monkeypatch.setattr(al, "TEXT_LOG", tmp_path / "security.log")
    monkeypatch.setattr(store, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(store, "DB_FILE", tmp_path / "users.db")
    pipe = lp.LivePipeline(event_file=al.EVENT_FILE, scored_file=tmp_path / "scored.csv",
                           alert_file=tmp_path / "alerts.csv")
    return pipe, tmp_path



def test_store(live):
    assert store.create_user("alice", "secret1")[0]
    assert not store.create_user("ALICE", "secret1")[0]            # names are case-insensitive
    assert not store.create_user("x", "secret1")[0]
    assert not store.create_user("bob", "123")[0]
    assert store.verify("Alice", "secret1")
    assert not store.verify("alice", "wrong") and not store.verify("nobody", "x")


def test_log_format(live):
    pipe, tmp = live
    al.log_event("alice", True, "ws-1", 2)
    al.log_event("alice", False, "ws-1", 2)
    text = (tmp / "security.log").read_text()
    assert "EventID=4624" in text and "EventID=4625" in text
    rows = pipe.poll()
    assert [r["event"] for r in rows] == ["Success (4624)", "Failure (4625)"]
    assert rows[0]["status"].startswith("learning")
    assert pipe.poll() == []                                         # nothing new -> nothing reprocessed


def test_normal_user_not_alerted_attack_is_(live):
    pipe, tmp = live
    dt.seed_normal("carol")
    pipe.poll()
    last = pipe.frame().iloc[-1]
    assert last["status"] == "scored" and int(last["votes"]) < 2
    dt.simulate_attack("carol", "brute")
    rows = pipe.poll()
    assert rows[-1]["risk_level"] in ("High", "Critical")
    assert "new device" in " ".join(r["reasons"] for r in rows)
    assert (tmp / "alerts.csv").exists()


def test_log_reset_restarts_pipeline(live):
    pipe, tmp = live
    al.log_event("dave", True, "ws-d", 2)
    pipe.poll()
    al.reset()
    al.log_event("erin", True, "ws-e", 2)
    rows = pipe.poll()
    assert [r["user"] for r in rows] == ["ERIN"] and len(pipe.frame()) == 1
