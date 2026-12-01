"""Writes every sign-in attempt of the sample system to a logon log.

Two files are written side by side:
  Data/live/auth_events.csv  - machine-readable, read by the live pipeline (the 5 detector columns + source)
  Data/live/security.log     - human-readable, Windows-Security-style lines (4624 = success, 4625 = failure)"""
import csv
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

from config import LIVE_DIR, LOCAL_TZ

EVENT_FILE = LIVE_DIR / "auth_events.csv"
TEXT_LOG = LIVE_DIR / "security.log"
FIELDS = ["timestamp", "user", "pc", "event_id", "logon_type", "source"]
_lock = threading.Lock()


def now_local():
    """Current time in LOCAL_TZ as a naive datetime (the detector works on local wall-clock hours)."""
    return datetime.now(ZoneInfo(LOCAL_TZ)).replace(tzinfo=None)


def log_event(user, success, pc, logon_type=2, ts=None, source="live"):
    """Append one logon event. success -> 4624, failure -> 4625. Returns the event dict."""
    ts = ts or now_local()
    ev = {"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "user": str(user).upper(), "pc": str(pc).upper(),
          "event_id": 4624 if success else 4625, "logon_type": int(logon_type), "source": source}
    log_events([ev])
    return ev


def log_events(events):
    """Append many events in one write (used by the demo seeding / attack buttons)."""
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        new = not EVENT_FILE.exists() or EVENT_FILE.stat().st_size == 0
        with open(EVENT_FILE, "a", newline="") as f, open(TEXT_LOG, "a") as t:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for ev in events:
                w.writerow({k: ev[k] for k in FIELDS})
                what = "An account was successfully logged on" if ev["event_id"] == 4624 else "An account failed to log on"
                t.write(f"{ev['timestamp']} EventID={ev['event_id']} {what}. Account={ev['user']} "
                        f"Workstation={ev['pc']} LogonType={ev['logon_type']} Source={ev['source']}\n")


def reset():
    """Delete the log files (demo reset)."""
    with _lock:
        for p in (EVENT_FILE, TEXT_LOG):
            p.unlink(missing_ok=True)
