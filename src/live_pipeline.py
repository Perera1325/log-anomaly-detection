"""Real-time pipeline: sample login system -> logon log -> models -> risk verdict per event.

LivePipeline tails Data/live/auth_events.csv (written by src/auth_log.py), feeds each new event
to the Detector (Isolation Forest + One-Class SVM + LOF voting) and appends one scored row per
event to Data/live/scored.csv. Users with an alert are also written to Data/live/alerts.csv.

Run standalone (no dashboard):  python -m src.live_pipeline --watch"""
import argparse
import csv
import io
import threading
import time

import pandas as pd

from config import LIVE_DIR, MODELS_DIR, OFF_HOURS, MIN_EVENTS_FOR_SCORING
from src.alerting import Alerter
from src.auth_log import EVENT_FILE
from src.detector import Detector

SCORED_FILE = LIVE_DIR / "scored.csv"
LIVE_ALERT_FILE = LIVE_DIR / "alerts.csv"
SCORED_FIELDS = ["time", "user", "pc", "event", "logon_type", "source", "status", "votes", "risk_level",
                 "models", "reasons", "fail_ratio", "off_hours_ratio", "unique_pcs", "max_fail_streak"]
EVENT_COLS = ["timestamp", "user", "pc", "event_id", "logon_type", "source"]


class LivePipeline:
    def __init__(self, models_dir=MODELS_DIR, event_file=EVENT_FILE, scored_file=SCORED_FILE,
                 alert_file=LIVE_ALERT_FILE):
        self.detector = Detector(models_dir)
        self.event_file, self.scored_file = event_file, scored_file
        self.alerter = Alerter(csv_path=alert_file, quiet=True)
        self.lock = threading.Lock()
        self._reset_state()

    def _reset_state(self):
        self.offset, self.header, self.head = 0, None, b""
        self.pcs, self.streak, self.n_seen = {}, {}, {}
        self.scored = []

    # ------------------------------------------------------------------ reading
    def _read_new(self):
        if not self.event_file.exists():
            return []
        size = self.event_file.stat().st_size
        with open(self.event_file, "rb") as f:
            head = f.read(256)
        replaced = bool(self.head) and not head.startswith(self.head[:min(len(self.head), len(head))])
        if size < self.offset or replaced:          # log was reset or replaced: start over
            self.detector = Detector(MODELS_DIR)
            self._reset_state()
            self.scored_file.unlink(missing_ok=True)
        with open(self.event_file, "rb") as f:
            f.seek(self.offset)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1                # only complete lines
        if end == 0:
            return []
        self.offset += end
        if not self.head:
            self.head = chunk[:256]
        text = chunk[:end].decode(errors="ignore")
        if self.header is None:
            text = text.split("\n", 1)
            self.header = text[0].strip().split(",")
            text = text[1] if len(text) > 1 else ""
        return list(csv.DictReader(io.StringIO(text), fieldnames=self.header))

    # ------------------------------------------------------------------ scoring
    def _reasons(self, ev, ts):
        why = []
        u = ev["user"]
        known = self.pcs.setdefault(u, set())
        if known and ev["pc"] not in known:
            why.append("new device")
        known.add(ev["pc"])
        if ts.hour < OFF_HOURS[0] or ts.hour >= OFF_HOURS[1]:
            why.append("off-hours")
        self.streak[u] = 0 if ev["event_id"] == 4624 else self.streak.get(u, 0) + 1
        if self.streak[u] >= 3:
            why.append(f"{self.streak[u]} failures in a row")
        return why

    def poll(self):
        """Process every new logged event. Returns the list of new scored rows."""
        with self.lock:
            rows, out = self._read_new(), []
            for r in rows:
                ev = {"timestamp": pd.Timestamp(r["timestamp"]), "user": r["user"], "pc": r["pc"],
                      "event_id": int(r["event_id"]), "logon_type": int(r["logon_type"])}
                why = self._reasons(ev, ev["timestamp"])
                self.n_seen[ev["user"]] = self.n_seen.get(ev["user"], 0) + 1
                res, alert = self.detector.process_scored(ev)
                row = {"time": str(ev["timestamp"]), "user": ev["user"], "pc": ev["pc"],
                       "event": "Success (4624)" if ev["event_id"] == 4624 else "Failure (4625)",
                       "logon_type": ev["logon_type"], "source": r.get("source", ""),
                       "reasons": ", ".join(why)}
                if res is None:
                    row.update(status=f"learning {self.n_seen[ev['user']]}/{MIN_EVENTS_FOR_SCORING}",
                               votes="", risk_level="", models="", fail_ratio="", off_hours_ratio="",
                               unique_pcs="", max_fail_streak="")
                else:
                    f = res["features"]
                    row.update(status="scored", votes=res["votes"], risk_level=res["risk_level"],
                               models="+".join(res["models"]), fail_ratio=round(f["fail_ratio"], 3),
                               off_hours_ratio=round(f["off_hours_ratio"], 3), unique_pcs=int(f["unique_pcs"]),
                               max_fail_streak=int(f["max_fail_streak"]))
                if alert:
                    self.alerter.send(alert)
                out.append(row)
            if out:
                self.scored.extend(out)
                new = not self.scored_file.exists()
                with open(self.scored_file, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=SCORED_FIELDS)
                    if new:
                        w.writeheader()
                    w.writerows(out)
            return out

    def frame(self):
        df = pd.DataFrame(self.scored, columns=SCORED_FIELDS)
        for c in ("votes", "unique_pcs", "max_fail_streak"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        for c in ("fail_ratio", "off_hours_ratio"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    def user_state(self):
        """Latest verdict per user (for the dashboard table)."""
        df = self.frame()
        if df.empty:
            return df
        last = df.groupby("user").tail(1).copy()
        last["events"] = last["user"].map(self.n_seen)
        return last.sort_values(["votes", "time"], ascending=False, na_position="last")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true", help="keep following the log (Ctrl+C to stop)")
    a = ap.parse_args()
    p = LivePipeline()
    while True:
        for r in p.poll():
            tag = f"{r['risk_level'] or '-':8}" if r["status"] == "scored" else r["status"]
            print(f"{r['time']}  {r['user']:12} {r['event']:15} {r['pc']:12} {tag} {r['reasons']}")
        if not a.watch:
            break
        time.sleep(1)


if __name__ == "__main__":
    main()
