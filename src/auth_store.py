"""Tiny user store for the sample login system (SQLite, salted PBKDF2 hashes).

Demo only: it exists to produce realistic logon events for the anomaly detector."""
import hashlib
import hmac
import os
import re
import sqlite3
import threading

from config import LIVE_DIR

DB_FILE = LIVE_DIR / "users.db"
_lock = threading.Lock()
USER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{2,19}$")


def _conn():
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_FILE, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, salt BLOB, hash BLOB)")
    return c


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 120_000)


def create_user(username, password):
    """Returns (ok, message). Usernames are stored upper-case, like Windows account names in the dataset."""
    if not USER_RE.match(username or ""):
        return False, "Username: 3-20 characters, start with a letter, then letters, digits, . _ -"
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters."
    salt = os.urandom(16)
    with _lock, _conn() as c:
        try:
            c.execute("INSERT INTO users VALUES (?,?,?)", (username.upper(), salt, _hash(password, salt)))
        except sqlite3.IntegrityError:
            return False, "That username is already taken."
    return True, "Account created. You can sign in now."


def user_exists(username):
    with _lock, _conn() as c:
        return c.execute("SELECT 1 FROM users WHERE username=?", ((username or "").upper(),)).fetchone() is not None


def verify(username, password):
    with _lock, _conn() as c:
        row = c.execute("SELECT salt, hash FROM users WHERE username=?", ((username or "").upper(),)).fetchone()
    if not row:
        _hash(password or "", b"0" * 16)             # same work either way: no timing hint about valid names
        return False
    return hmac.compare_digest(_hash(password or "", row[0]), row[1])


def list_users():
    with _lock, _conn() as c:
        return [r[0] for r in c.execute("SELECT username FROM users ORDER BY username")]
