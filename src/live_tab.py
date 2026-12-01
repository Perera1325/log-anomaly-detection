"""Streamlit pages for the sample login system and the live monitor."""
import secrets

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import LOCAL_TZ, MIN_EVENTS_FOR_SCORING
from src import auth_log, auth_store, charts, demo_traffic, ui
from src.auth_log import TEXT_LOG
from src.live_pipeline import LIVE_ALERT_FILE, SCORED_FILE, LivePipeline

RISK_BG = {"Low": "#1c2a44", "Medium": "#5a4310", "High": "#6b2418", "Critical": "#8a1034"}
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
        return [f"background-color: {c}" if c else ""] * len(r)
    return df.style.apply(row, axis=1)


def verdict(row):
    """Plain-language verdict for one scored row."""
    if row["status"] != "scored":
        return ("note", f"Learning this account's normal behaviour ({row['status'].replace('learning ', '')} events). "
                        "Scoring starts at 20 events - use <b>Add normal history</b> to skip the wait.")
    why = f" Reasons: {row['reasons']}." if row["reasons"] else ""
    models = row["models"].replace("+", ", ") or "none"
    if int(row["votes"]) >= 2:
        return ("warn", f"<b>{row['risk_level']} - anomalous behaviour.</b> {row['votes']} of 3 detectors flagged "
                        f"this account ({models}).{why}")
    return ("note", f"<b>{row['risk_level']} - behaviour looks normal.</b> {row['votes']} of 3 detectors flagged "
                    f"this account ({models}).{why}")


# ====================================================================== sample login system
def render_system():
    pipe = get_pipeline()
    ui.section("Sample login system",
               "A small web login that writes every attempt to a logon log. The log is read by the detectors "
               "within seconds, so you can watch normal and abnormal behaviour being told apart.")
    ui.callout("Demo only: do not use a real password. Accounts live in a local SQLite file on the server and "
               "the logon log is shared by everyone using this page. Event times use the "
               f"<b>{LOCAL_TZ}</b> clock.", "note")

    place_name = st.radio("Where are you signing in from?", list(PLACES), horizontal=True,
                          help="Device and time of day are behavioural features, like in the real Windows logs.")
    c1, c2 = st.columns(2)
    msg = None
    with c1:
        with st.form("signup"):
            st.markdown("**1. Sign up**")
            su_user = st.text_input("Username", key="su_user")
            su_pw = st.text_input("Password", type="password", key="su_pw")
            if st.form_submit_button("Create account"):
                msg = auth_store.create_user(su_user, su_pw)
                if msg[0]:                       # pre-fill the other boxes (they are created further down)
                    st.session_state["in_user"] = st.session_state["demo_user"] = su_user.upper()
    with c2:
        with st.form("signin"):
            st.markdown("**2. Sign in**")
            in_user = st.text_input("Username", key="in_user")
            in_pw = st.text_input("Password", type="password", key="in_pw")
            go_in = st.form_submit_button("Sign in")
    if msg:
        (st.success if msg[0] else st.error)(msg[1])

    if go_in:
        pc, lt = PLACES[place_name]
        ok = auth_store.verify(in_user, in_pw)
        auth_log.log_event(in_user, ok, pc.format(u=in_user.upper()), lt, source="web-login")   # 3. system log
        pipe.poll()                                                                              # 4. models load + predict
        st.session_state["signed_in"] = in_user.upper() if ok else st.session_state.get("signed_in")
        st.session_state["demo_user"] = in_user.upper()
        (st.success if ok else st.error)(f"Signed in as {in_user.upper()}." if ok else "Wrong username or password.")
        mine = pipe.frame()
        mine = mine[mine["user"] == in_user.upper()]
        if len(mine):
            kind, text = verdict(mine.iloc[-1])
            ui.callout(text, "High" if kind == "warn" else "note", title="Behaviour check (unsupervised models)")

    user = st.session_state.get("signed_in")
    if user:
        a, b = st.columns([4, 1])
        a.info(f"Session active: **{user}**")
        if b.button("Sign out"):
            st.session_state["signed_in"] = None
            st.rerun()

    ui.section("Demo controls", "Real users take days to build a history, so these buttons write demo traffic "
                                "into the same logon log.")
    target = st.text_input("Account to use", key="demo_user",
                           placeholder="sign up first, then type the username")
    d1, d2, d3 = st.columns([1, 2, 1])
    if d1.button("Add normal history", help="32 days of one office-hours logon per weekday, no failures"):
        if auth_store.user_exists(target):
            n = len(demo_traffic.seed_normal(target))
            pipe.poll()
            st.success(f"Wrote {n} normal events for {target.upper()}.")
        else:
            st.warning("Create that account first.")
    scen = d2.selectbox("Attack scenario", list(demo_traffic.SCENARIOS), label_visibility="collapsed")
    if d2.button("Simulate attack on this account"):
        if auth_store.user_exists(target):
            n = len(demo_traffic.simulate_attack(target, demo_traffic.SCENARIOS[scen]))
            pipe.poll()
            st.success(f"Wrote {n} attack events. Open the Live monitor tab to see the verdicts.")
        else:
            st.warning("Create that account first.")
    if d3.button("Reset everything", help="Deletes accounts, log and verdicts"):
        auth_log.reset()
        SCORED_FILE.unlink(missing_ok=True)
        LIVE_ALERT_FILE.unlink(missing_ok=True)
        auth_store.DB_FILE.unlink(missing_ok=True)
        get_pipeline.clear()
        st.session_state.clear()
        st.rerun()

    ui.section("System log", "What the login system wrote (Windows Security style: 4624 success, 4625 failure).")
    if TEXT_LOG.exists():
        st.code("".join(TEXT_LOG.read_text().splitlines(keepends=True)[-12:]), language="text")
    else:
        st.caption("No log yet. Sign up and sign in above.")


# ====================================================================== live monitor
def render_monitor():
    ui.section("Live monitor", "Every logged event is scored by Isolation Forest, One-Class SVM and Local Outlier "
                               "Factor on the account's behaviour so far. Two or more votes raise an alert.")
    auto = st.toggle("Auto-refresh every 3 seconds", value=True, key="live_auto")

    @st.fragment(run_every=3 if auto else None)
    def live():
        pipe = get_pipeline()
        pipe.poll()
        df = pipe.frame()
        if df.empty:
            ui.callout("No events yet. Use the <b>Sample login system</b> tab: sign up, sign in, then add normal "
                       "history and simulate an attack.", "note")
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
