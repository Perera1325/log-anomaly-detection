"""Streamlit pages for the sample login system and the live monitor."""
import secrets

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import LOCAL_TZ, MIN_EVENTS_FOR_SCORING
from src import auth_log, auth_store, charts, demo_traffic, ui
from src.auth_log import TEXT_LOG
from src.live_pipeline import LIVE_ALERT_FILE, SCORED_FILE, LivePipeline

RISK_BG = {"Low": "#E8EEF6", "Medium": "#FFF1CC", "High": "#FDDCD6", "Critical": "#F8B9C7"}
PLACES = {"My usual workstation": ("WS-{u}", 2), "A new, unknown device": ("UNKNOWN-HOST", 10),
          "Remote (VPN gateway)": ("VPN-GATEWAY", 10)}


@st.cache_resource(show_spinner="Loading the three detectors...")
def get_pipeline():
    p = LivePipeline()
    p.poll()                                  # replay whatever is already in the log
    return p


def _style(df):
    def row(r):
        c = RISK_BG.get(r.get("risk_level", ""), "")
        return [f"background-color: {c}; color: #1E293B" if c else ""] * len(r)
    return df.style.apply(row, axis=1)


def verdict(row):
    """Plain-language verdict for one scored row."""
    if row["status"] != "scored":
        return ("note", "Building this account's normal behaviour profile.")
    why = f" Reasons: {row['reasons']}." if row["reasons"] else ""
    models = row["models"].replace("+", ", ") or "none"
    if int(row["votes"]) >= 2:
        return ("warn", f"<b>{row['risk_level']} - anomalous behaviour.</b> {row['votes']} of 3 detectors flagged "
                        f"this account ({models}).{why}")
    return ("note", f"<b>{row['risk_level']} - behaviour looks normal.</b> {row['votes']} of 3 detectors flagged "
                    f"this account ({models}).{why}")


def _alert_count():
    return len(pd.read_csv(LIVE_ALERT_FILE)) if LIVE_ALERT_FILE.exists() else 0


def sign_in(pipe, user, pw, place_name):
    """Check credentials and write the logon event; the models score it. A wrong username or password is a
    fake login and always raises an alert. Returns (ok, last scored row of that user or None)."""
    pc, lt = PLACES[place_name]
    ok = auth_store.verify(user, pw)
    before = _alert_count()
    ev = auth_log.log_event(user, ok, pc.format(u=(user or "").upper()), lt, source="web-login")
    pipe.poll()
    mine = pipe.frame()
    mine = mine[mine["user"] == (user or "").upper()]
    last = mine.iloc[-1] if len(mine) else None
    if not ok and _alert_count() == before:             # models did not alert on their own: raise it now
        def num(k):
            v = last[k] if last is not None else None
            return 0 if v is None or pd.isna(v) else v
        pipe.alerter.send({"time": ev["timestamp"], "user": ev["user"], "risk_level": "High",
                           "votes": int(num("votes")), "models": "fake login (wrong credentials)",
                           "fail_ratio": float(num("fail_ratio")), "off_hours_ratio": float(num("off_hours_ratio")),
                           "unique_pcs": int(num("unique_pcs")), "max_fail_streak": int(num("max_fail_streak"))})
    st.session_state["demo_user"] = (user or "").upper()
    if ok:
        st.session_state["signed_in"] = user.upper()
        st.session_state["flash"] = f"Genuine login: signed in as {user.upper()}."
    return ok, last


def new_account(pipe, name, pw):
    """Create an account and quietly give it a normal history so its logins can be scored right away."""
    ok, m = auth_store.create_user(name, pw)
    if ok:
        demo_traffic.seed_normal(name)
        pipe.poll()
    return ok, m


FAKE_MSG = "Fake login: wrong username or password. An alert has been raised."


GATE_CSS = """
<style>
html, body, .stApp {background: #EEF1F5 !important; color-scheme: light;}
.stApp::before, .stApp::after {display: none !important;}
[data-testid="stHeader"] {background: transparent !important;}
[data-testid="stHeader"] * {color: #475569 !important;}
.stApp {border-top: 5px solid #0B2545;}
.st-key-gate_card {border-radius: 4px !important; border: 1px solid #CBD5E1 !important;
  background: #FFFFFF !important; padding: 0 1.7rem 1.2rem !important; overflow: hidden;
  box-shadow: 0 1px 2px rgba(15,23,42,.06), 0 12px 32px rgba(15,23,42,.10);}
.st-key-gate_card label, .st-key-gate_card p,
.st-key-gate_card span, .st-key-gate_card [data-testid="stMarkdownContainer"] * {
  color: #1E293B !important;}
.gate-head {background: #0B2545; margin: 0 -1.7rem 1.3rem; padding: 1.3rem 1.7rem 1.2rem; display: flex; gap: .9rem; align-items: center;}
.gate-head svg {flex: none;}
.gate-head .t {color: #FFFFFF !important; font: 600 1.15rem "Segoe UI", Arial, sans-serif !important; margin: 0 !important; letter-spacing: .2px;}
.gate-head .s {color: #A9BBD6 !important; font: 400 .8rem "Segoe UI", Arial, sans-serif !important; margin: .15rem 0 0 !important;}
.st-key-gate_card input {background: #FFFFFF !important; color: #0F172A !important;
  border: 1px solid #94A3B8 !important; border-radius: 2px !important; -webkit-text-fill-color: #0F172A !important;}
.st-key-gate_card [data-baseweb="input"], .st-key-gate_card [data-baseweb="base-input"] {
  background: #FFFFFF !important; border-radius: 2px !important;}
.st-key-gate_card [data-baseweb="select"] > div {background: #FFFFFF !important; border: 1px solid #94A3B8 !important;
  border-radius: 2px !important;}
.st-key-gate_card [data-baseweb="select"] * {color: #0F172A !important;}
.st-key-gate_card svg {fill: #475569;}
[data-baseweb="popover"] li, [data-baseweb="popover"] ul {background: #FFFFFF !important; color: #0F172A !important;}
[data-baseweb="popover"] li * {color: #0F172A !important;}
[data-testid="stFormSubmitButton"] {width: 100%;}
[data-testid="stFormSubmitButton"] button {width: 100% !important; border-radius: 2px !important; background: #0B2545 !important;
  border: 1px solid #0B2545 !important; padding: .55rem 0 !important;}
.st-key-gate_card [data-testid="stFormSubmitButton"] button, .st-key-gate_card [data-testid="stFormSubmitButton"] button * {color: #FFFFFF !important; font-weight: 600;}
[data-testid="stFormSubmitButton"] button:hover {background: #13396B !important;}
[data-testid="stForm"] {border: none !important; padding: 0 !important;}
.gate-note {color: #64748B !important; font-size: .76rem !important; line-height: 1.45; margin: .9rem 0 0 !important; border-top: 1px solid #E2E8F0; padding-top: .8rem;}
.st-key-gate_skip button {border-radius: 2px !important; background: transparent !important; border: 1px solid #94A3B8 !important;}
.st-key-gate_skip button * {color: #334155 !important;}
.st-key-gate_card [data-baseweb="input"] *, .st-key-gate_card [data-baseweb="select"] * {background-color: #FFFFFF !important;}
.st-key-gate_card [data-testid="stAlert"], .st-key-gate_card [data-testid="stAlertContainer"] {background-color: #FDECEA !important;
  border: 1px solid #F1B5AE !important; border-left: 4px solid #B42318 !important; border-radius: 2px !important;}
.st-key-gate_card [data-testid="stAlert"] *, .st-key-gate_card [data-testid="stAlertContainer"] * {color: #7A1C14 !important; background: transparent !important; font-weight: 500;}
.st-key-gate_card [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]), .st-key-gate_card [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
  background-color: #E8F5EC !important; border-color: #A7D7B4 !important; border-left-color: #1E7B3A !important;}
.st-key-gate_card [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) *, .st-key-gate_card [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) * {color: #14532D !important;}
.st-key-gate_card [data-testid="stSelectbox"] *, .st-key-gate_card [data-testid="stTextInputRootElement"], .st-key-gate_card [data-testid="stTextInputRootElement"] * {background-color: #FFFFFF !important;}
.st-key-gate_card [data-testid="stTextInputRootElement"], .st-key-gate_card [data-testid="stSelectbox"] [data-baseweb="select"] {border: 1px solid #94A3B8 !important; border-radius: 2px !important; box-shadow: none !important;}
.st-key-gate_card [data-testid="stTextInputRootElement"] input, .st-key-gate_card [data-testid="stSelectbox"] [data-baseweb="select"] > div {border: none !important;}
.st-key-gate_card [data-testid="stRadioOption"] > div > div:first-child {background-color: #FFFFFF !important; border: 2px solid #64748B !important;}
.st-key-gate_card [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {background-color: #0B2545 !important; border-color: #0B2545 !important;}
.st-key-gate_card [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {background-color: #FFFFFF !important;}
.st-key-gate_card [data-testid="stTextInputRootElement"] svg, .st-key-gate_card [data-testid="stSelectbox"] svg {fill: #475569 !important; color: #475569 !important;}
.st-key-gate_card [data-baseweb="radio"] > div:first-child {background-color: #FFFFFF !important; border: 2px solid #64748B !important;}
.st-key-gate_card [data-baseweb="radio"]:has(input:checked) > div:first-child {background-color: #0B2545 !important; border-color: #0B2545 !important;}
.st-key-gate_card [data-baseweb="radio"]:has(input:checked) > div:first-child > div {background-color: #FFFFFF !important;}
</style>
"""

SHIELD = ("<svg width='38' height='38' viewBox='0 0 24 24' fill='none' stroke='#FFFFFF' stroke-width='1.6' "
          "stroke-linecap='round' stroke-linejoin='round'><path d='M12 2.5 4 5.8v5.6c0 4.8 3.3 8.6 8 10.1 4.7-1.5 8-5.3 8-10.1V5.8z'/>"
          "<path d='m8.6 12.2 2.4 2.4 4.6-4.8'/></svg>")


def gate():
    """Login page shown before the dashboard. Returns True once the visitor is signed in or chose guest view."""
    if st.session_state.get("signed_in") or st.session_state.get("guest"):
        return True
    pipe = get_pipeline()
    st.markdown(GATE_CSS, unsafe_allow_html=True)
    st.markdown("<div style='height:4vh'></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        with st.container(border=True, key="gate_card"):
            st.markdown(f"<div class='gate-head'>{SHIELD}<div><p class='t'>Log Anomaly Detection</p>"
                        "<p class='s'>Account sign-in and behaviour monitoring</p></div></div>", unsafe_allow_html=True)
            mode = st.radio("Mode", ["Sign in", "Sign up"], horizontal=True, label_visibility="collapsed",
                            key="gate_mode")
            if mode == "Sign in":
                place = st.selectbox("Signing in from", list(PLACES), key="gate_place")
                with st.form("gate_in", border=False):
                    u = st.text_input("Username", key="gate_user")
                    pw = st.text_input("Password", type="password", key="gate_pw")
                    if st.form_submit_button("Sign in", width="stretch"):
                        ok, _row = sign_in(pipe, u, pw, place)
                        if ok:
                            st.rerun()
                        st.error(FAKE_MSG)
            else:
                with st.form("gate_up", border=False):
                    u2 = st.text_input("Choose a username", key="gate_su")
                    p2 = st.text_input("Choose a password", type="password", key="gate_sp")
                    if st.form_submit_button("Create account", width="stretch"):
                        ok, m = new_account(pipe, u2, p2)
                        (st.success if ok else st.error)(m + (" Switch to Sign in." if ok else ""))
            st.markdown("<p class='gate-note'>Sign-in activity (time, device, result) is recorded in the logon log and "
                        "analysed by three unsupervised models. Demo system: do not use a real password.</p>",
                        unsafe_allow_html=True)
        if st.button("Continue as guest (no sign-in)", key="gate_skip", width="stretch"):
            st.session_state["guest"] = True
            st.rerun()
    return False


def session_banner():
    """Slim status bar under the top bar: who is signed in and the model verdict for their account."""
    user = st.session_state.get("signed_in")
    if st.session_state.get("flash"):
        st.toast(st.session_state.pop("flash"))
    a, b = st.columns([8, 1.2], vertical_alignment="center")
    with a:
        if user:
            df = get_pipeline().frame()
            df = df[df["user"] == user]
            color, text = "#0B2545", "No logon events scored yet."
            if len(df):
                row = df.iloc[-1]
                kind, text = verdict(row)
                color = {"": "#64748B", "Low": "#2F6FB5", "Medium": "#E69F00", "High": "#D55E00",
                         "Critical": "#B4002D"}.get(row["risk_level"] or "", "#64748B")
            st.markdown(f"<div class='statusbar' style='--c:{color}'><b class='u'>Signed in as {ui.esc(user)}</b>"
                        f"<span>{text}</span></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='statusbar' style='--c:#64748B'><b class='u'>Guest view</b>"
                        "<span>Sign in to have your logins checked by the detectors.</span></div>", unsafe_allow_html=True)
    if b.button("Sign out" if user else "Sign in page", key="signout_top", width="stretch"):
        st.session_state["signed_in"] = None
        st.session_state["guest"] = False
        st.rerun()


# ====================================================================== sample login system
def render_system():
    pipe = get_pipeline()
    ui.section("Sign in",
               "Every attempt is recorded in the logon log and checked by the detectors within seconds. "
               "Correct details are a genuine login; wrong details are a fake login and raise an alert.")
    place_name = st.radio("Where are you signing in from?", list(PLACES), horizontal=True,
                          help="Device and time of day are behavioural features, like in the real Windows logs.")
    c1, c2 = st.columns(2)
    msg = None
    with c1:
        with st.form("signup"):
            st.markdown("**1. Sign up**")
            su_user = st.text_input("Username", key="su_user")
            su_pw = st.text_input("Password", type="password", key="su_pw")
            if st.form_submit_button("Create account", width="stretch"):
                msg = new_account(pipe, su_user, su_pw)
                if msg[0]:
                    st.session_state["in_user"] = su_user.upper()
    with c2:
        with st.form("signin"):
            st.markdown("**2. Sign in**")
            in_user = st.text_input("Username", key="in_user")
            in_pw = st.text_input("Password", type="password", key="in_pw")
            go_in = st.form_submit_button("Sign in", width="stretch")
    if msg:
        (st.success if msg[0] else st.error)(msg[1])

    if go_in:
        ok, last = sign_in(pipe, in_user, in_pw, place_name)
        if ok:
            st.success(f"Genuine login: signed in as {in_user.upper()}.")
        else:
            st.error(FAKE_MSG)
        if last is not None:
            kind, text = verdict(last)
            ui.callout(text, "High" if kind == "warn" else "note", title="Behaviour check")

    user = st.session_state.get("signed_in")
    if user:
        a, b = st.columns([4, 1])
        a.info(f"Session active: **{user}**")
        if b.button("Sign out", key="signout_tab"):
            st.session_state["signed_in"] = None
            st.session_state["guest"] = False
            st.rerun()

    ui.section("Recent logins", "Latest sign-in attempts on this system.")
    df = pipe.frame()
    df = df[df["source"] == "web-login"].iloc[::-1].head(12)
    if len(df):
        show = pd.DataFrame({"Time": df["time"], "Account": df["user"], "Device": df["pc"],
                             "Result": df["event"].map(lambda e: "Genuine login" if e.startswith("Success")
                                                       else "Fake login (alert raised)")})
        st.dataframe(show, hide_index=True, width="stretch")
    else:
        st.caption("No sign-in attempts yet.")


# ====================================================================== live monitor
def render_monitor():
    ui.section("Live monitor", "Each logged event is scored by three detectors against the account's behaviour so far. "
                               "Two or more votes raise an alert.")
    auto = st.toggle("Auto-refresh every 3 seconds", value=True, key="live_auto")

    @st.fragment(run_every=3 if auto else None)
    def live():
        pipe = get_pipeline()
        pipe.poll()
        df = pipe.frame()
        if df.empty:
            ui.callout("No events yet. Open the <b>Sign-in</b> tab, create an account and sign in.", "note")
            return
        scored = df[df["status"] == "scored"]
        votes = scored["votes"]
        n_alert = len(pd.read_csv(LIVE_ALERT_FILE)) if LIVE_ALERT_FILE.exists() else 0
        ui.key_figures([("Events logged", f"{len(df):,}", "from the login system"),
                        ("Accounts", df["user"].nunique(), f"scored from {MIN_EVENTS_FOR_SCORING} events"),
                        ("Anomalous events", int((votes >= 2).sum()), "2+ detectors agree"),
                        ("Alerts raised", n_alert, "new threshold crossings"),
                        ("Latest verdict", scored.iloc[-1]["risk_level"] if len(scored) else "learning",
                         scored.iloc[-1]["user"] if len(scored) else "")], animate=False)

        ui.table_caption("feed", "Live event feed, newest first. Row colour is the risk level after that event.")
        feed = df.iloc[::-1].head(40)[["time", "user", "pc", "event", "status", "risk_level", "votes", "models",
                                       "reasons"]]
        st.dataframe(_style(feed), hide_index=True, width="stretch", height=330)

        if len(scored):
            fig = go.Figure()
            for u, g in scored.groupby("user"):
                fig.add_trace(go.Scatter(x=list(range(1, len(g) + 1)), y=g["votes"].astype(int), name=u,
                                         mode="lines+markers", line_shape="hv", marker=dict(size=5)))
            fig.add_hline(y=2, line_dash="dash", line_color="#FF2E63", annotation_text="alert threshold")
            fig.update_layout(height=300, xaxis_title="Scored events per account", yaxis_title="Detectors flagging",
                              yaxis=dict(range=[-0.2, 3.3], dtick=1), margin=dict(l=50, r=20, t=20, b=50))
            plot_live(fig)
            ui.figure_caption("votes", "Detector votes after each event. A step up across the dashed line is an "
                                       "alert.")

        c1, c2 = st.columns(2)
        with c1:
            ui.table_caption("users", "Latest verdict per account.")
            us = pipe.user_state()[["user", "events", "status", "risk_level", "votes", "reasons"]]
            st.dataframe(us, hide_index=True, width="stretch", height=240)
        with c2:
            ui.table_caption("lalerts", "Alerts raised, newest first.")
            if LIVE_ALERT_FILE.exists():
                st.dataframe(pd.read_csv(LIVE_ALERT_FILE).iloc[::-1], hide_index=True, width="stretch", height=240)
            else:
                st.caption("No alerts yet.")
        st.download_button("Download scored events (CSV)", df.to_csv(index=False), "live_scored_events.csv",
                           "text/csv")

    live()


def plot_live(fig):
    ui.plot(fig, animate=False)
