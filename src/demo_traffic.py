"""Generates demo traffic for the sample login system (normal history and attack scenarios)."""
import random
from datetime import datetime, timedelta

from src.auth_log import log_events, now_local


def _ev(user, ts, ok, pc, lt, source):
    return {"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "user": user.upper(), "pc": pc.upper(),
            "event_id": 4624 if ok else 4625, "logon_type": lt, "source": source}


def seed_normal(user, days=32, now=None, rng=None):
    """Back-dated history of a normal office worker: about one morning logon per weekday on their own
    workstation, no failed attempts (like most accounts in the CERT training data). Returns events written."""
    rng, now = rng or random.Random(7), now or now_local()
    pc, evs = f"WS-{user.upper()}", []
    for d in range(days, 0, -1):
        day = (now - timedelta(days=d)).replace(hour=0, minute=0, second=0, microsecond=0)
        if day.weekday() >= 5:
            continue
        evs.append(_ev(user, day + timedelta(hours=rng.randint(7, 9), minutes=rng.randint(0, 59),
                                             seconds=rng.randint(0, 59)), True, pc, 2, "demo-normal"))
    log_events(evs)
    return evs


SCENARIOS = {
    "Brute force (many failures, unknown PC, night)": "brute",
    "Credential stuffing (many PCs, mixed result)": "stuffing",
    "Off-hours remote login (weekend 3 AM)": "offhours",
}


def simulate_attack(user, kind, now=None, rng=None):
    """Writes an attack burst for `user` and returns the events. Timestamps start at `now`, shifted to 03:xx for
    the night-time scenarios so the off-hours features respond whatever the clock says."""
    rng, now = rng or random.Random(), now or now_local()
    night = now.replace(hour=3, minute=rng.randint(5, 40), second=0, microsecond=0)
    if night < now - timedelta(hours=20):
        night += timedelta(days=1)
    t0, evs = max(night, now) if night > now else night, []
    t = t0
    if kind == "brute":
        for _ in range(14):
            evs.append(_ev(user, t, False, "UNKNOWN-HOST", 10, "demo-attack")); t += timedelta(seconds=rng.randint(2, 6))
        evs.append(_ev(user, t, True, "UNKNOWN-HOST", 10, "demo-attack"))
    elif kind == "stuffing":
        for i in range(10):
            evs.append(_ev(user, t, i == 9, f"ATTACKER-{i % 6}", 3, "demo-attack")); t += timedelta(seconds=rng.randint(3, 9))
    else:
        for i in range(5):
            evs.append(_ev(user, t, True, "VPN-GATEWAY", 10, "demo-attack")); t += timedelta(minutes=rng.randint(3, 25))
    log_events(evs)
    return evs
