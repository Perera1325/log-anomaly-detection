import hashlib
import os
import platform
import subprocess

import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

from bootstrap import ensure_ready
from src.live_pipeline import LIVE_ALERT_FILE
from config import (ALERT_FILE, ALERT_MIN_VOTES, CLEAN_FILE, COMPARISON_FILE, CONTAMINATION, FEATURE_FILE,
                    MIN_EVENTS_FOR_SCORING, MODEL_RESULTS_FILE, MODELS_DIR, OFF_HOURS, RANDOM_STATE, RESULTS_DIR,
                    RISK_FILE, ROOT, TRUTH_FILE, WINDOW_DAYS)
from src import attack_tab, charts, insights_tab, live_tab, stats, ui
from src.features import FEATURE_COLS

st.set_page_config(page_title="Log Anomaly Detection", layout="wide", initial_sidebar_state="collapsed")
ui.inject_css()
ui.reset_numbers()
animate = st.session_state.get("animate", False)
if not animate:
    st.markdown("<style>*, *::before, *::after {animation: none !important;} .trace path {stroke-dashoffset: 0 !important;}</style>", unsafe_allow_html=True)

if not live_tab.gate():                    # login page first, dashboard after sign-in
    st.stop()

with st.spinner("Preparing data and models (first run only)..."):
    ensure_ready()
ui.topbar()
live_tab.session_banner()


plot = ui.plot


@st.cache_data(show_spinner=False)
def load_csv(path, mtime, **kw):
    return pd.read_csv(path, **kw)


def mtime(p):
    return os.path.getmtime(p) if os.path.exists(p) else 0


MODELS = {"IsolationForest": "IF_score", "OneClassSVM": "SVM_score", "LOF": "LOF_score"}


CI_FILE = RESULTS_DIR / "bootstrap_ci.csv"
CI_META = RESULTS_DIR / "bootstrap_ci.key"


def _ci_key(results_df, truth_arr, n_boot):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(results_df[list(MODELS) + list(MODELS.values())].to_numpy(dtype=float)).tobytes())
    h.update(np.asarray(truth_arr, dtype=int).tobytes())
    h.update(str(n_boot).encode())
    return h.hexdigest()


@st.cache_data(show_spinner="Computing bootstrap intervals (first run only)...")
def cached_ci(results_df, truth_arr, n_boot=400):
    """Bootstrap intervals; the result is stored on disk and reused, so later starts are instant."""
    key = _ci_key(results_df, truth_arr, n_boot)
    try:
        if CI_FILE.exists() and CI_META.read_text().strip() == key:
            return pd.read_csv(CI_FILE)
    except Exception:
        pass
    table = stats.bootstrap_table(results_df, truth_arr, n_boot)
    try:
        table.to_csv(CI_FILE, index=False)
        CI_META.write_text(key)
    except Exception:
        pass
    return table


@st.cache_data(show_spinner=False)
def data_fingerprint(path, mtime):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3,
                             cwd=ROOT).stdout.strip()
        return out or "not available"
    except Exception:
        return "not available"

risk = load_csv(RISK_FILE, mtime(RISK_FILE))
feats = load_csv(FEATURE_FILE, mtime(FEATURE_FILE))
results = load_csv(MODEL_RESULTS_FILE, mtime(MODEL_RESULTS_FILE))
clean = load_csv(CLEAN_FILE, mtime(CLEAN_FILE), usecols=["timestamp", "user", "pc", "event_id", "logon_type"],
                 parse_dates=["timestamp"])
summary = load_csv(COMPARISON_FILE, mtime(COMPARISON_FILE))
has_truth = TRUTH_FILE.exists() and "Precision" in summary
z_all = charts.zscores(feats, FEATURE_COLS)
n2, n3 = int((risk["anomaly_votes"] >= 2).sum()), int((risk["anomaly_votes"] >= 3).sum())
d0, d1 = clean["timestamp"].min(), clean["timestamp"].max()

truth = None
if has_truth:
    truth = results[["user"]].merge(pd.read_csv(TRUTH_FILE)[["user", "is_anomalous"]], on="user",
                                    how="left")["is_anomalous"].fillna(0).astype(int)

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Log Anomaly Detection")
    st.caption("Unsupervised detection of anomalous logon behaviour in Windows and Linux authentication logs.")
    st.caption("Developed by Methum Dulneth")
    st.divider()
    ui.status_block(MODELS_DIR, ALERT_FILE)
    st.divider()
    st.markdown(f"<div class='meta'><b>Records</b><br>{len(clean):,} cleaned logon events<br><br>"
                f"<b>Period</b><br>{d0:%d %b %Y} to {d1:%d %b %Y}<br><br>"
                f"<b>Accounts</b><br>{len(risk):,} analysed<br><br>"
                f"<b>Detectors</b><br>Isolation Forest, One-Class SVM, Local Outlier Factor<br><br>"
                f"<b>Decision rule</b><br>Risk level = number of detectors that flag the account</div>",
                unsafe_allow_html=True)
    st.divider()
    st.caption("A flag marks unusual behaviour. It is not evidence of an incident.")

# ------------------------------------------------------------------ header
summary_sentence = ""
if has_truth:
    best = summary.loc[summary["F1"].idxmax()]
    summary_sentence = (f" Against the reference labels, the best single detector ({best['Model']}) reaches "
                        f"F1 = {best['F1']:.2f} (precision {best['Precision']:.2f}, recall {best['Recall']:.2f}).")
hours = clean["timestamp"].dt.hour
fail = (clean["event_id"] == 4625)
bad_h = [int(((hours == h) & fail).sum()) for h in range(24)]
ok_h = [int(((hours == h) & ~fail).sum()) for h in range(24)]
ui.hero("Logon Behaviour Monitor",
        "Real-time sign-in monitoring with three unsupervised models and explainable risk scores",
        ok_h, bad_h)
st.markdown(
    f"<p class='abstract'><span class='h'>Overview.</span>{len(clean):,} logon events (Windows 4624 and 4625) from "
    f"{len(risk):,} accounts, each profiled with {len(FEATURE_COLS)} behavioural features and scored by an Isolation "
    f"Forest, a One-Class SVM and a Local Outlier Factor model. {n2} accounts are flagged by two or more detectors; "
    f"{'none is' if n3 == 0 else f'{n3} are'} flagged by all three.{summary_sentence}</p>",
    unsafe_allow_html=True)

(tab_over, tab_sys, tab_live, tab_eval, tab_users, tab_alerts, tab_attack, tab_insights, tab_method) = st.tabs(
    ["Overview", "Sign-in", "Live monitor", "Model performance", "Accounts", "Alerts",
     "Attack simulator", "Insights", "About"])

# ------------------------------------------------- sample login system + live monitor
with tab_sys:
    live_tab.render_system()
with tab_live:
    live_tab.render_monitor()

# ---------------------------------------------------------------- insights
with tab_insights:
    insights_tab.render(results, truth)

# ---------------------------------------------------------------- overview
with tab_over:
    n_alerts = len(load_csv(ALERT_FILE, mtime(ALERT_FILE))) if ALERT_FILE.exists() else 0
    ui.key_figures([
        ("Logon events", f"{len(clean):,}", "cleaned and validated"),
        ("Accounts profiled", f"{len(risk):,}", f"{len(FEATURE_COLS)} behavioural features"),
        ("Watchlist", int((risk['anomaly_votes'] >= 1).sum()), "flagged by 1+ detectors"),
        ("Alert-grade", n2, "flagged by 2+ detectors"),
        ("Alerts raised", n_alerts, "by the live monitor")])

    ui.section("Risk landscape")
    a, b = st.columns([2, 3])
    with a:
        plot(charts.risk_donut(risk))
        ui.figure_caption("risk", "Accounts by risk level. Risk equals the number of detectors (0 to 3) that flag the account.")
    with b:
        plot(charts.user_map(feats, risk, FEATURE_COLS))
        ui.figure_caption("map", "Behaviour map (PCA). Each marker is an account; the further apart, the more different the behaviour.")

    ui.section("Behaviour map in 3D", "Drag to rotate. Accounts far from the main cloud behave differently from most others.")
    ui.plot3d(charts.user_map_3d(feats, risk, FEATURE_COLS))
    ui.figure_caption("map3d", "Same map with a third component. Shape and colour show the risk level.")

    ui.section("When people sign in")
    a, b = st.columns([3, 2])
    with a:
        plot(charts.activity_heatmap(clean))
        ui.figure_caption("heat", "Logon volume by weekday and hour, all accounts combined.")
    with b:
        plot(charts.hourly_profile(clean))
        ui.figure_caption("hourly", f"Successful and failed logons by hour. Off-hours are before {OFF_HOURS[0]:02d}:00 and from {OFF_HOURS[1]:02d}:00.")

# -------------------------------------------------------------- evaluation
with tab_eval:
    cons_path = RESULTS_DIR / "consistency_summary.csv"
    cons = load_csv(cons_path, mtime(cons_path), index_col=0)["value"] if cons_path.exists() else pd.Series(dtype=float)
    if not has_truth:
        ui.callout("No reference labels found, so precision, recall and F1 are not shown. Detector agreement is below.", title="Note.")
    else:
        best = summary.loc[summary["F1"].idxmax()]
        ui.key_figures([
            ("Best F1", f"{best['F1']:.3f}", best["Model"]),
            ("Best precision", f"{summary['Precision'].max():.3f}", summary.loc[summary['Precision'].idxmax(), "Model"]),
            ("Best recall", f"{summary['Recall'].max():.3f}", summary.loc[summary['Recall'].idxmax(), "Model"]),
            ("Mean pairwise kappa", f"{cons['mean_pairwise_kappa']:.3f}" if len(cons) else "n/a",
             "agreement between detectors")])
        ui.section("Detection quality",
                   "Labels are used only to grade the detectors, never to train them. Precision, recall and F1 use a "
                   f"{CONTAMINATION:.0%} flagging rate; AUC and average precision do not depend on a threshold.")
        table = summary[["Model", "Precision", "Recall", "F1", "TP", "FP", "FN", "TN"]].copy()
        table["ROC AUC"] = [f"{roc_auc_score(truth, -results[MODELS[m]]):.3f}" if m in MODELS else "n/a"
                            for m in table["Model"]]
        table["Avg. precision"] = [f"{average_precision_score(truth, -results[MODELS[m]]):.3f}" if m in MODELS
                                   else "n/a" for m in table["Model"]]
        ui.table_caption("perf", "Results per detector and for the two-vote ensemble. TP, FP, FN, TN are account counts.")
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in ["Precision", "Recall", "F1"]})
        a, b = st.columns([2, 3])
        with a:
            plot(charts.metrics_bars(summary))
            ui.figure_caption("bars", "Precision, recall and F1 at the flagging rate.")
        with b:
            plot(charts.confusion_grid(summary))
            ui.figure_caption("cm", "Confusion matrices; shading shows the share of each true class.")
        ui.section("Ranking quality")
        plot(charts.roc_pr(results, truth))
        ui.figure_caption("rocpr", "How well raw anomaly scores rank insiders above normal users. Dashed lines mark chance.")

        n_pos = int(truth.sum())
        ui.section("How certain are these numbers?",
                   f"Only {n_pos} of {len(truth)} accounts are labelled insiders, so every estimate carries uncertainty. "
                   "Ranges are 95% bootstrap intervals (400 resamples).")
        ci = cached_ci(results, truth.to_numpy())
        wide = ci.assign(v=lambda d: d.apply(lambda r: f"{r.Estimate:.3f}  [{r.Lower:.3f}, {r.Upper:.3f}]", axis=1)) \
            .pivot(index="Model", columns="Metric", values="v").reindex(
                ["IsolationForest", "OneClassSVM", "LOF", "Ensemble (>=2 votes)"]).fillna("n/a").reset_index()
        ui.table_caption("ci", "Estimate and 95% interval for each metric.")
        st.dataframe(wide[["Model", "Precision", "Recall", "F1", "ROC AUC", "Avg. precision"]], hide_index=True,
                     width="stretch")
        plot(charts.ci_plot(ci), animate=False)
        ui.figure_caption("ciplot", "Overlapping intervals mean the difference between two detectors is not clearly established.")

        ui.section("What-if: flagging rate",
                   "Flag more accounts and you catch more insiders (recall rises) but raise more false alarms "
                   "(precision falls). Pick a detector and a rate to see the trade-off.")
        c1, c2 = st.columns([1, 2])
        det = c1.selectbox("Detector", list(MODELS), key="whatif_det")
        pct = c2.slider("Share of accounts flagged (%)", 1, 20, int(round(CONTAMINATION * 100)), key="whatif_rate")
        curve = stats.operating_curve(-results[MODELS[det]].to_numpy(), truth.to_numpy(), [i / 100 for i in range(1, 21)])
        cur = curve.iloc[pct - 1]
        ui.key_figures([("Accounts flagged", f"{int(cur.flagged):,}", f"{pct}% of accounts"),
                        ("Insiders caught", f"{int(cur.tp)} of {n_pos}", "true positives"),
                        ("Precision", f"{cur.Precision:.3f}", "share of flags that are insiders"),
                        ("Recall", f"{cur.Recall:.3f}", "share of insiders caught"),
                        ("F1", f"{cur.F1:.3f}", "harmonic mean")], animate=False)
        plot(charts.operating_chart(curve, pct / 100), animate=False)
        ui.figure_caption("operating", f"{det}: precision, recall and F1 as the flagged share grows. The dashed line is your selection.")

    ui.section("Do the detectors agree?")
    a, b = st.columns(2)
    kappa = load_csv(RESULTS_DIR / "model_consistency.csv", mtime(RESULTS_DIR / "model_consistency.csv"),
                     index_col=0)
    with a:
        plot(charts.kappa_heatmap(kappa))
        ui.figure_caption("kappa", "Cohen's kappa between detectors (1 = identical, 0 = chance).")
    with b:
        plot(charts.vote_combinations(results))
        ui.figure_caption("votes", "Accounts flagged by each combination of detectors (IF = Isolation Forest, SVM = One-Class SVM).")
    if len(cons):
        stab = cons.get("isolation_forest_seed_stability_jaccard")
        if stab is not None:
            st.markdown(f"<p class='meta'>Isolation Forest stability across five random seeds (Jaccard overlap of flagged accounts): <b>{float(stab):.3f}</b>.</p>", unsafe_allow_html=True)

# ------------------------------------------------------------------- users
with tab_users:
    ui.section("Accounts under review", "Filter by risk level or search for an account, then open its profile below.")
    f1, f2 = st.columns([2, 1])
    levels = f1.multiselect("Risk level", ["Medium", "High", "Critical", "Low"], default=["High", "Critical"])
    query = f2.text_input("Search account")
    table = risk[risk["risk_level"].isin(levels)]
    if query:
        table = table[table["user"].str.contains(query, case=False)]
    table = table.sort_values(["anomaly_votes", "user"], ascending=[False, True])
    show = table[["user", "risk_level", "anomaly_votes", "IsolationForest", "OneClassSVM", "LOF"]].copy()
    for m in ["IsolationForest", "OneClassSVM", "LOF"]:
        show[m] = show[m].map({-1: "Flagged", 1: "-"})
    ui.table_caption("accounts", "Accounts matching the filter and the detectors that flagged them.")
    st.dataframe(show, hide_index=True, width="stretch", height=260, column_config={
        "user": "Account", "risk_level": "Risk", "anomaly_votes": st.column_config.ProgressColumn(
            "Votes", min_value=0, max_value=3, format="%d / 3")})

    flagged_users = table["user"].head(25).tolist()
    if flagged_users:
        plot(charts.feature_heatmap(z_all.loc[flagged_users]))
        ui.figure_caption("fheat", "How each account differs from the population (red = above average, blue = below).")
        ui.section("Account profile")
        u = st.selectbox("Account", table["user"].tolist())
        row = risk.set_index("user").loc[u]
        ev = clean[clean["user"] == u]
        off = ((ev["timestamp"].dt.hour < OFF_HOURS[0]) | (ev["timestamp"].dt.hour >= OFF_HOURS[1])).mean()
        ui.key_figures([
            ("Risk level", row["risk_level"], f"{int(row['anomaly_votes'])} of 3 detectors"),
            ("Events", f"{len(ev):,}", f"{(ev['event_id'] == 4625).mean():.0%} failed"),
            ("Distinct sources", ev["pc"].nunique(), "machines or addresses"),
            ("Off-hours share", f"{off:.0%}", f"outside {OFF_HOURS[0]:02d}:00 to {OFF_HOURS[1]:02d}:00")])
        a, b = st.columns(2)
        with a:
            plot(charts.zscore_bar(z_all.loc[u]))
            ui.figure_caption("zbar", f"The ten biggest behavioural deviations for {ui.esc(u)}.")
        with b:
            plot(charts.user_timeline(ev))
            ui.figure_caption("timeline", f"{ui.esc(u)}: logon events by time of day. Shaded bands are off-hours.")
    else:
        ui.callout("No accounts match the selected filter.")

# ------------------------------------------------------------------ alerts
with tab_alerts:
    ui.section("Alert stream", f"An alert fires when {ALERT_MIN_VOTES} or more of 3 detectors flag an account, and escalates as more detectors agree.")
    auto = st.toggle("Refresh every 5 seconds", value=False)

    @st.fragment(run_every=5 if auto else None)
    def live_alerts():
        files = [f for f in (ALERT_FILE, LIVE_ALERT_FILE) if f.exists()]
        if not files:
            ui.callout("No alerts yet. Sign in with a wrong password on the Sign-in tab to raise one.")
            return
        alerts = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        alerts["time"] = pd.to_datetime(alerts["time"], errors="coerce")
        alerts = alerts.sort_values("time").reset_index(drop=True)
        ui.key_figures([("Alerts", len(alerts), "all sources"),
                        ("Critical", int((alerts["risk_level"] == "Critical").sum()), "all detectors agree"),
                        ("Accounts alerted", alerts["user"].nunique(), "distinct")])
        plot(charts.alerts_timeline(alerts))
        ui.figure_caption("alerts", "When each account crossed the alert threshold.")
        ui.table_caption("alerttable", "Alert log, newest first.")
        st.dataframe(alerts.iloc[::-1], hide_index=True, width="stretch", height=300)

    live_alerts()

# --------------------------------------------------------- attack analyzer
with tab_attack:
    attack_tab.render(plot)

# ------------------------------------------------------------- methodology
with tab_method:
    ui.section("Data")
    st.markdown(
        "Only interactive logon events are used: Windows Event ID 4624 (successful logon) and 4625 (failed "
        "logon). Logs are accepted as CSV, as a Windows Get-WinEvent export, in the CERT r4.2 `logon.csv` format "
        "and as Linux sshd `auth.log`. Records are cleaned and validated before feature extraction. Device, file "
        "and e-mail activity are not used.")
    ui.section("Features")
    st.markdown(
        f"Each account is summarised by {len(FEATURE_COLS)} behavioural features computed over a rolling window of "
        f"{WINDOW_DAYS} days, including failure ratio and longest failure streak, failure followed by success, "
        "share of off-hours and weekend activity, number of distinct machines and the rate of machine switching, "
        "burstiness of event timing, and deviation from the account's own working-hours baseline. Features are "
        "standardised (z-scores) before modelling. Accounts with fewer than "
        f"{MIN_EVENTS_FOR_SCORING} events are not scored.")
    ui.section("Detectors and decision rule")
    ui.table_caption("detectors", "The three detectors and their settings.")
    st.dataframe(pd.DataFrame({
        "Detector": ["Isolation Forest", "One-Class SVM", "Local Outlier Factor"],
        "Principle": ["Random partitioning isolates anomalies in few splits",
                      "Learns a boundary around normal behaviour",
                      "Compares local density with that of neighbours"],
        "Setting": [f"contamination = {CONTAMINATION}", f"RBF kernel, nu = {CONTAMINATION}",
                    f"contamination = {CONTAMINATION}"]}), hide_index=True, width="stretch")
    ui.table_caption("risk", "Risk level by detector agreement.")
    st.dataframe(pd.DataFrame({
        "Detectors flagging": [0, 1, 2, 3], "Risk level": ["Low", "Medium", "High", "Critical"],
        "Alert": ["No", "No", "Yes", "Yes, escalated"]}), hide_index=True, width="stretch")
    ui.section("How it is evaluated")
    st.markdown(
        "Reference labels are used only for scoring. Reported measures are precision, recall and F1 at the "
        "flagging threshold, ROC AUC and average precision from the raw scores, Cohen's kappa between detectors, "
        "and the Jaccard overlap of flagged accounts across random seeds. A stratified 50/50 held-out split is "
        "provided in `holdout_eval.py`, and `stream_model_eval.py` evaluates the models used by the real-time "
        "monitor.")
    ui.section("Known limitations")
    for t in ["Recall is low at the alert threshold: many true insiders are not flagged. Alerts are leads for an "
              "analyst, not verdicts.",
              "The One-Class SVM and LOF detectors rank accounts close to chance on the benchmark; the Isolation "
              "Forest carries most of the signal.",
              "Models are trained on the CERT r4.2 benchmark. Logs from another environment can appear unusual "
              "only because they differ from it, so retraining on local data is required before operational use.",
              "Feature design was informed by the labelled scenarios, so scores on the same data are optimistic; "
              "the held-out split reduces but does not remove this.",
              "Account tenure partly separates insiders from normal users in CERT, which is an artefact of the "
              "synthetic data generator.",
              "Only logon events are used; file, device and e-mail behaviour are future work."]:
        st.markdown(f"- {t}")
    ui.section("Reproducibility")
    models_mtime = max((p.stat().st_mtime for p in MODELS_DIR.glob("*.pkl")), default=0)
    ui.table_caption("repro", "Environment and settings behind the numbers on this page.")
    st.dataframe(pd.DataFrame({"Item": [
        "Python", "scikit-learn", "pandas", "NumPy", "Streamlit", "Random state", "Contamination",
        "Feature window (days)", "Number of features", "Code version (git commit)",
        "Cleaned data fingerprint (SHA-256, first 12 hex)", "Models last trained"],
        "Value": [platform.python_version(), sklearn.__version__, pd.__version__, np.__version__, st.__version__,
                  RANDOM_STATE, CONTAMINATION, WINDOW_DAYS, len(FEATURE_COLS), git_commit(),
                  data_fingerprint(str(CLEAN_FILE), mtime(CLEAN_FILE)),
                  pd.Timestamp(models_mtime, unit="s").strftime("%d %b %Y %H:%M") if models_mtime else "n/a"]}
        ).astype({"Value": str}), hide_index=True, width="stretch", height=35 * 13 + 3)
