import base64
import html
import json
import os
import re
from datetime import datetime

import numpy as np
import streamlit as st
from plotly.offline import get_plotlyjs_version

SERIF = 'Georgia, "Times New Roman", Times, serif'
PLOTLY_CDN = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"

CSS = f"""
<style>
.block-container {{padding-top: 4.2rem; max-width: 1180px;}}
#MainMenu, footer {{visibility: hidden;}}

/* ---------------------------------------------------------------- dark aurora theme */
.stApp {{background: #070B18;}}
.stApp::before {{content: ""; position: fixed; inset: -20%; z-index: 0; pointer-events: none;
  background: radial-gradient(40% 35% at 15% 10%, rgba(76,201,240,.22), transparent 70%),
              radial-gradient(35% 35% at 90% 5%, rgba(199,125,255,.22), transparent 70%),
              radial-gradient(40% 40% at 60% 100%, rgba(46,230,166,.12), transparent 70%);
  animation: aurora 26s ease-in-out infinite alternate;}}
@keyframes aurora {{from {{transform: translate3d(0,0,0) scale(1);}} to {{transform: translate3d(3%,2%,0) scale(1.12);}}}}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {{position: relative; z-index: 1; background: transparent;}}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stSidebar"] {{background: rgba(12,18,38,.88); border-right: 1px solid rgba(255,255,255,.08);}}
.block-container {{max-width: 1400px; padding-left: 2.2rem; padding-right: 2.2rem;}}
.titlebar .title {{background: linear-gradient(90deg,#E8ECF8 10%,#7DD3FC 55%,#C77DFF); -webkit-background-clip: text;
  background-clip: text; -webkit-text-fill-color: transparent;}}
/* tab bar: numbered glass capsule with a glowing selection pill (react-aria and older baseweb markup) */
[role="tablist"], [data-baseweb="tab-list"] {{counter-reset: tabn; gap: 2px !important; padding: 5px !important; width: fit-content; max-width: 100%;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.10) !important; border-radius: 999px;
  backdrop-filter: blur(6px); box-shadow: 0 0 30px rgba(76,201,240,.08);}}
[data-baseweb="tab-border"] {{display: none !important;}}
[role="tab"], [data-baseweb="tab"] {{counter-increment: tabn; position: relative; isolation: isolate; height: auto !important;
  padding: .5rem 1.15rem !important; border-radius: 999px !important; background: transparent !important; border: none !important;
  transition: color .25s ease, transform .25s ease;}}
[role="tab"]::before, [data-baseweb="tab"]::before {{content: counter(tabn, decimal-leading-zero);
  font: 600 .68rem ui-monospace, "SF Mono", Consolas, monospace; letter-spacing: .06em; color: #4CC9F0; opacity: .6;
  margin-right: .5rem; vertical-align: .1em; transition: opacity .25s;}}
[role="tab"], [role="tab"] * {{white-space: nowrap;}}
[role="tab"] {{display: inline-flex; align-items: center;}}
[role="tab"]:hover, [data-baseweb="tab"]:hover {{color: #fff !important; transform: translateY(-1px);}}
[role="tab"]:hover::before {{opacity: 1;}}
[role="tab"][aria-selected="true"], [data-baseweb="tab"][aria-selected="true"] {{color: #fff !important;}}
[role="tab"][aria-selected="true"]::before {{opacity: 1; color: #7DD3FC;}}
[role="tab"][aria-selected="true"] p {{color: #fff !important;}}
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"] {{position: absolute !important; inset: 0 !important; height: auto !important;
  width: auto !important; border-radius: 999px !important; z-index: -1; pointer-events: none;
  background: linear-gradient(120deg, rgba(76,201,240,.30), rgba(199,125,255,.30)) !important;
  border: 1px solid rgba(125,211,252,.65) !important; box-shadow: 0 0 18px rgba(76,201,240,.45), 0 0 36px rgba(199,125,255,.20);
  animation: pill .4s cubic-bezier(.2,.8,.2,1) both;}}
@keyframes pill {{from {{opacity: 0; transform: scale(.85);}} to {{opacity: 1; transform: none;}}}}
/* vertical navigation rail: tabs stacked on the left, panel on the right */
@media (min-width: 900px) {{
  div[data-orientation="horizontal"]:has(> [role="tablist"]) {{display: grid; grid-template-columns: 218px minmax(0, 1fr);
    column-gap: 1.8rem; align-items: start;}}
  div[data-orientation="horizontal"]:has(> [role="tablist"]) > [role="tablist"] {{grid-column: 1; grid-row: 1 / span 20;
    position: sticky; top: 4.4rem; flex-direction: column; align-items: stretch; width: 100%; gap: 6px !important;
    padding: 12px !important; border-radius: 18px; overflow: visible;}}
  div[data-orientation="horizontal"]:has(> [role="tablist"]) > [role="tablist"]::before {{content: "SECTIONS";
    font: 600 .66rem ui-monospace, Consolas, monospace; letter-spacing: .22em; color: #6B7AA3; padding: .1rem .6rem .5rem .6rem;}}
  div[data-orientation="horizontal"]:has(> [role="tablist"]) > [role="tabpanel"], 
  div[data-orientation="horizontal"]:has(> [role="tablist"]) > div:not([role="tablist"]) {{grid-column: 2;}}
  [role="tablist"] > [role="tab"] {{width: 100%; justify-content: flex-start; border-radius: 12px !important; padding: .7rem .9rem !important;}}
  [role="tablist"] > [role="tab"] .react-aria-SelectionIndicator {{border-radius: 12px !important;}}
  [role="tablist"] > [role="tab"][aria-selected="true"]::after {{content: ""; position: absolute; right: .8rem; top: 50%; width: 6px; height: 6px;
    margin-top: -3px; border-radius: 50%; background: #7DD3FC; box-shadow: 0 0 10px #4CC9F0;}}
}}
iframe {{border-radius: 12px;}}
h1, h2, h3, h4, h5 {{font-family: {SERIF} !important; color: #E8ECF8; font-weight: 600; letter-spacing: 0;}}
.titlebar {{padding-bottom: .5rem;}}
.titlebar > div {{flex: 1 1 360px; min-width: 0;}}
.titlebar > svg {{flex: 0 0 330px;}}
.titlebar .title {{font-family: {SERIF} !important; font-size: 2.1rem !important; font-weight: 600 !important; line-height: 1.22 !important; color: #E8ECF8; margin: 0 !important;}}
.titlebar .byline {{font-size: 1rem !important; color: #9AA6C4; margin: .4rem 0 0 0;}}
.abstract {{font-family: {SERIF}; font-size: 1.02rem; line-height: 1.62; color: #DCE2F2; margin: 0 0 .4rem 0;}}
.abstract .h {{font-weight: 700; font-variant: small-caps; letter-spacing: .04em; margin-right: .4rem;}}
.sec {{font-family: {SERIF}; font-size: 1.28rem; font-weight: 600; color: #E8ECF8; margin: 1.9rem 0 .7rem 0;}}
.sec::after {{content: ""; display: block; height: 1px; background: linear-gradient(90deg,#4CC9F0,#C77DFF 55%,transparent); margin-top: .25rem;
              transform-origin: left; animation: grow 1.1s .15s cubic-bezier(.2,.7,.2,1) both;}}
.lead {{font-size: .95rem; color: #B7C1DC; line-height: 1.55; margin: 0 0 .8rem 0;}}
.cap {{font-family: {SERIF}; font-size: .92rem; color: #CBD3EA; line-height: 1.5; margin: .1rem 0 1.6rem 0;}}
.cap b {{font-weight: 700;}}
.tcap {{font-family: {SERIF}; font-size: .92rem; color: #CBD3EA; line-height: 1.5; margin: .9rem 0 .35rem 0;}}
.tcap b {{font-weight: 700;}}
.figs {{display: flex; border-top: 2px solid #4CC9F0; border-bottom: 1px solid rgba(255,255,255,.16); margin: .5rem 0 1.1rem 0;}}
.figs .f {{flex: 1; padding: .55rem .95rem .6rem .95rem; border-left: 1px solid rgba(255,255,255,.09); min-width: 0;}}
.figs .f:first-child {{border-left: none; padding-left: .1rem;}}
.figs .l {{font-size: .7rem; text-transform: uppercase; letter-spacing: .09em; color: #9AA6C4;}}
.figs .v {{font-family: {SERIF}; font-size: 1.75rem; color: #E8ECF8; line-height: 1.25;
           font-variant-numeric: tabular-nums;}}
.figs .s {{font-size: .78rem; color: #8794B5; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}}
.note {{border-left: 3px solid var(--c, #555); background: rgba(255,255,255,.05); border-radius: 0 8px 8px 0; padding: .55rem .95rem; font-size: .93rem;
        line-height: 1.5; margin: .5rem 0 .9rem 0; color: #DCE2F2;}}
.note .t {{font-weight: 700; margin-right: .35rem;}}
.meta {{font-size: .85rem; color: #9AA6C4; line-height: 1.55;}}
.meta b {{color: #E8ECF8;}}
.refs {{font-size: .9rem; line-height: 1.55; padding-left: 1.6rem; text-indent: -1.6rem;}}
[data-baseweb="tab"] {{font-size: .95rem;}}

/* ---------------------------------------------------------------- motion */
@keyframes rise {{from {{opacity: 0; transform: translateY(14px);}} to {{opacity: 1; transform: none;}}}}
@keyframes grow {{from {{transform: scaleX(0);}} to {{transform: scaleX(1);}}}}
@keyframes draw {{from {{stroke-dashoffset: 1;}} to {{stroke-dashoffset: 0;}}}}
@keyframes fade {{from {{opacity: 0;}} to {{opacity: 1;}}}}
@keyframes ping {{0% {{r: 3; opacity: .75;}} 100% {{r: 13; opacity: 0;}}}}
@keyframes blink {{0%, 100% {{opacity: 1;}} 50% {{opacity: .25;}}}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {{animation: rise .7s cubic-bezier(.2,.7,.2,1) both;}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(2) {{animation-delay: .05s;}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(3) {{animation-delay: .10s;}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(4) {{animation-delay: .15s;}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(5) {{animation-delay: .20s;}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(6) {{animation-delay: .25s;}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:nth-child(n+7) {{animation-delay: .30s;}}
[data-baseweb="tab-panel"] {{animation: fade .5s ease both;}}
.titlebar {{display: flex; justify-content: space-between; align-items: flex-end; gap: 2rem; flex-wrap: wrap;}}
.rule {{height: 2px; background: linear-gradient(90deg,#4CC9F0,#C77DFF 60%,transparent); transform-origin: left; animation: grow 1.3s cubic-bezier(.2,.7,.2,1) both;
        margin-bottom: 1.1rem;}}
.trace {{display: block;}}
.trace .axis {{stroke: #5B6A8F; stroke-width: .8;}}
.trace .tick {{font: 8.5px {SERIF}; fill: #666;}}
.trace .cap {{font: italic 9px {SERIF}; fill: #555;}}
.trace path {{fill: none; stroke-width: 1.6; stroke-linejoin: round; stroke-linecap: round;
              stroke-dasharray: 1; stroke-dashoffset: 1; animation: draw 2.6s cubic-bezier(.4,0,.2,1) .4s forwards;}}
.trace path.ok {{stroke: #4CC9F0;}}
.trace path.bad {{stroke: #FF6B6B; animation-delay: 1.1s;}}
.trace circle.pk {{fill: #4CC9F0;}}
.trace circle.ring {{fill: none; stroke: #4CC9F0; stroke-width: 1; animation: ping 2.4s ease-out 2.6s infinite;}}
.dot {{display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: .5rem; background: #7A7A7A;}}
.dot.ok {{background: #2EE6A6;}}
.dot.live {{background: #2EE6A6; animation: blink 1.8s ease-in-out infinite;}}
@media (prefers-reduced-motion: reduce) {{*, *::before, *::after {{animation: none !important; transition: none !important;}}}}
</style>
"""


ENTERPRISE_CSS = """<style>
:root {--navy: #0B2545; --navy2: #13396B; --ink: #1E293B; --mute: #64748B; --line: #D5DCE6; --card: #FFFFFF;}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background: #EEF1F5 !important; color: var(--ink);}
.stApp {border-top: 5px solid var(--navy);}
.stApp::before, .stApp::after {display: none !important;}
[data-testid="stHeader"] {background: transparent !important;}
.block-container {max-width: 1440px; padding-top: 3.2rem !important;}
html, body, [class*="st-"], .stMarkdown, p, label, button, input, textarea {font-family: "Segoe UI", Inter, "Helvetica Neue", Arial, sans-serif;}
[data-testid="stIconMaterial"], [class*="material-symbols"], [data-testid="stIconMaterial"] * {font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;}
h1, h2, h3, h4, h5, .sec, .titlebar .title {font-family: "Segoe UI", Inter, "Helvetica Neue", Arial, sans-serif !important; color: var(--navy) !important;
  background: none !important; -webkit-text-fill-color: var(--navy) !important;}
.titlebar .title * {background: none !important; -webkit-text-fill-color: var(--navy) !important; color: var(--navy) !important;}
.titlebar .title {font-size: 1.85rem !important; font-weight: 700 !important;}
.titlebar .byline {color: var(--mute) !important;}
.abstract, .cap:not(text), .tcap {font-family: "Segoe UI", Inter, Arial, sans-serif !important; color: #334155 !important; font-size: .95rem !important;}
.abstract {background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--navy); border-radius: 2px; padding: .9rem 1.1rem;}
.cap:not(text), .tcap {color: var(--mute) !important; font-size: .85rem !important;}
.lead {color: #475569 !important;}
.rule {background: var(--navy) !important; height: 3px; animation: none !important;}
.sec {font-size: 1.15rem !important; font-weight: 700 !important; letter-spacing: .1px;}
.sec::after {background: linear-gradient(90deg, var(--navy) 0, var(--navy) 56px, var(--line) 56px) !important; height: 2px !important; animation: none !important;}

/* sidebar: navy console panel */
[data-testid="stSidebar"] {background: var(--navy) !important; border-right: none !important;}
[data-testid="stSidebar"] *, [data-testid="stSidebar"] .meta, [data-testid="stSidebar"] .meta b {color: #DCE6F5 !important; -webkit-text-fill-color: #DCE6F5 !important;}
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] .meta b {color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color: #A9BBD6 !important; -webkit-text-fill-color: #A9BBD6 !important;}
[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.14) !important;}
[data-testid="stSidebar"] .dot.ok {background: #34D399;}

/* section navigation: flat white panel, navy selection */
[role="tablist"] {background: var(--card) !important; border: 1px solid var(--line) !important; border-radius: 4px !important; backdrop-filter: none !important;
  box-shadow: 0 1px 2px rgba(15,23,42,.05) !important;}
[role="tablist"]::before {color: var(--mute) !important;}
[role="tab"], [role="tab"] p {color: #334155 !important;}
[role="tab"]::before {color: var(--mute) !important; opacity: .9 !important;}
[role="tab"]:hover {color: var(--navy) !important; transform: none !important; background: #F1F5F9 !important;}
[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] p {color: #FFFFFF !important;}
[role="tab"][aria-selected="true"]::before {color: #A9BBD6 !important;}
[role="tab"][aria-selected="true"]::after {display: none !important;}
[role="tablist"] > [role="tab"], .react-aria-SelectionIndicator, [data-baseweb="tab-highlight"] {border-radius: 3px !important;}
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"] {background: var(--navy) !important; border: none !important; box-shadow: none !important; animation: none !important;}

/* headline figures: white tiles */
.figs {background: var(--card); border: 1px solid var(--line) !important; border-top: 3px solid var(--navy) !important; border-radius: 2px; margin-bottom: 1.2rem;
  box-shadow: 0 1px 2px rgba(15,23,42,.05);}
.figs .f {border-left: 1px solid #E2E8F0 !important; padding: .75rem 1rem !important;}
.figs .f:first-child {padding-left: 1rem !important;}
.figs .l {color: var(--mute) !important; font-weight: 600; letter-spacing: .08em;}
.figs .v {font-family: "Segoe UI", Inter, Arial, sans-serif !important; color: var(--navy) !important; font-weight: 700; font-size: 1.7rem !important;}
.figs .s {color: var(--mute) !important;}

/* callouts, tables, charts, controls */
.note {background: var(--card) !important; border: 1px solid var(--line); border-left: 4px solid var(--c, #475569); border-radius: 2px !important; color: var(--ink) !important;}
.meta {color: #475569;}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {background: var(--card); border: 1px solid var(--line); border-radius: 2px; padding: .4rem;}
[data-testid="stPlotlyChart"] {box-shadow: 0 1px 2px rgba(15,23,42,.05);}
.stButton > button, .stDownloadButton > button {border-radius: 2px !important; border: 1px solid var(--navy) !important; background: #FFFFFF !important; color: var(--navy) !important; font-weight: 600;}
.stButton > button:hover, .stDownloadButton > button:hover {background: var(--navy) !important; color: #FFFFFF !important;}
.stButton > button:hover *, .stDownloadButton > button:hover * {color: #FFFFFF !important;}
[data-testid="stFormSubmitButton"] button {background: var(--navy) !important; color: #FFFFFF !important;}
[data-testid="stFormSubmitButton"] button * {color: #FFFFFF !important;}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {border-radius: 2px !important;}
[data-testid="stAlert"] {border-radius: 2px !important;}

/* ---- console layout: navy top bar, horizontal underline navigation, compact header ---- */
.topbar {margin: -3.2rem -2.2rem 1.1rem; padding: 0 2.2rem; height: 58px; background: var(--navy); display: flex; align-items: center;
  justify-content: space-between; box-shadow: 0 2px 8px rgba(15,23,42,.18);}
.topbar .brand {display: flex; align-items: center; gap: .7rem; color: #FFFFFF; font: 600 1.05rem "Segoe UI", Inter, Arial, sans-serif; letter-spacing: .2px;}
.topbar .brand small {color: #8FA8CC; font-weight: 400; font-size: .78rem; margin-left: .5rem; padding-left: .8rem; border-left: 1px solid rgba(255,255,255,.22);}
.topbar .right {color: #A9BBD6; font-size: .8rem;}
.topbar .live {display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #34D399; margin-right: .45rem; box-shadow: 0 0 0 3px rgba(52,211,153,.2);}
.statusbar {display: flex; gap: .8rem; align-items: baseline; background: var(--card); border: 1px solid var(--line); border-left: 5px solid var(--c, #475569);
  border-radius: 2px; padding: .55rem .9rem; font-size: .9rem; color: var(--ink); line-height: 1.45;}
.statusbar b.u {color: var(--navy); white-space: nowrap;}
@media (min-width: 900px) {
  div[data-orientation="horizontal"]:has(> [role="tablist"]) {display: block !important;}
  div[data-orientation="horizontal"]:has(> [role="tablist"]) > [role="tablist"] {position: sticky !important; top: 0; z-index: 20; flex-direction: row !important;
    width: 100% !important; padding: 0 !important; background: #EEF1F5 !important; border: none !important; border-bottom: 1px solid var(--line) !important;
    border-radius: 0 !important; box-shadow: none !important; gap: 0 !important; overflow-x: auto !important; margin-bottom: 1.2rem;}
  [role="tablist"]::before {display: none !important;}
  [role="tablist"] > [role="tab"] {width: auto !important; justify-content: center !important; padding: .8rem 1.15rem !important; border-radius: 0 !important;
    background: transparent !important;}
  [role="tab"]::before {display: none !important;}
  [role="tab"], [role="tab"] p {color: #475569 !important; font-weight: 500;}
  [role="tab"]:hover {background: #E6EBF2 !important; color: var(--navy) !important;}
  [role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] p {color: var(--navy) !important; font-weight: 700;}
  [role="tablist"] > [role="tab"] .react-aria-SelectionIndicator, .react-aria-SelectionIndicator {inset: auto 0 0 0 !important; height: 3px !important;
    background: var(--navy) !important; border-radius: 0 !important;}
  div[data-orientation="horizontal"]:has(> [role="tablist"]) > [role="tabpanel"], div[data-orientation="horizontal"]:has(> [role="tablist"]) > div:not([role="tablist"]) {grid-column: auto !important;}
}
.titlebar {padding-bottom: .2rem;}
.titlebar .title {font-size: 1.35rem !important;}
.titlebar .byline {font-size: .9rem !important; margin-top: .2rem !important;}
.titlebar > svg {flex: 0 0 240px; width: 240px; height: 70px;}
.rule {height: 1px !important; background: var(--line) !important; margin-bottom: .8rem;}
.abstract {background: transparent !important; border: none !important; padding: 0 !important; color: #475569 !important; font-size: .9rem !important;}
</style>"""

LEVEL_COLOR = {"Low": "#7F8AA8", "Medium": "#FFB703", "High": "#FF6B6B", "Critical": "#FF2E63", "note": "#4CC9F0"}


def esc(x) -> str:
    return html.escape(str(x))


# ------------------------------------------------------------------ light / dark mode
# The page is designed dark. Light mode inverts the page chrome with a CSS filter and re-inverts the chart frames,
# whose own colours are remapped to the light palette here so that the net result is a normal light chart.
_LIGHT = {
    "#E8ECF8": "#111111", "#DCE2F2": "#1A1A1A", "#CBD3EA": "#222222", "#B7C1DC": "#333333", "#9AA6C4": "#555555",
    "#8794B5": "#666666", "#6B7AA3": "#444444", "#5B6A8F": "#888888",
    "#4CC9F0": "#0072B2", "#7DD3FC": "#1F3A5F", "#C77DFF": "#CC79A7", "#2EE6A6": "#009E73", "#FF6B6B": "#D55E00",
    "#FFB703": "#E69F00", "#FF2E63": "#7F1D1D", "#7F8AA8": "#9A9A9A",
    "#070B18": "#FFFFFF", "#121A33": "#FFFFFF", "#0D1530": "#FAFAFA", "#0F1730": "#FFFFFF", "#1B2444": "#FFFFFF",
    "#2A3560": "#DDDDDD", "#3A86FF": "#08306B", "#119C7A": "#0B5D52",
}
_LIGHT_RE = re.compile(r"rgba\(255,\s*255,\s*255,|" + "|".join(re.escape(k) for k in _LIGHT), re.I)

LIGHT_CSS = """<style>
html {filter: invert(1) hue-rotate(180deg);}
iframe, [data-testid="stPlotlyChart"] {filter: invert(1) hue-rotate(180deg);}
.stApp::before {display: none;}
</style>"""


def is_dark() -> bool:
    return False            # single "enterprise" light theme (see ENTERPRISE_CSS)


def _to_light(s: str) -> str:
    return _LIGHT_RE.sub(lambda m: "rgba(0,0,0," if m.group(0).lower().startswith("rgba") else _LIGHT[m.group(0).upper()], s)


def themed_fig(fig):
    """The figure unchanged in dark mode; in light mode the same figure with the light palette and template."""
    if is_dark():
        return fig
    import plotly.graph_objects as go
    d = json.loads(fig.to_json())
    d.get("layout", {}).pop("template", None)
    out = go.Figure(json.loads(_to_light(json.dumps(d))))
    out.update_layout(template="plotly_white")
    return out


def inject_css():
    st.markdown(_to_light(CSS) + ENTERPRISE_CSS, unsafe_allow_html=True)


def topbar():
    st.markdown("<div class='topbar'><div class='brand'><svg width='26' height='26' viewBox='0 0 24 24' fill='none' stroke='#FFFFFF' "
                "stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'><path d='M12 2.5 4 5.8v5.6c0 4.8 3.3 8.6 8 10.1 4.7-1.5 8-5.3 "
                "8-10.1V5.8z'/><path d='m8.6 12.2 2.4 2.4 4.6-4.8'/></svg>Log Anomaly Detection<small>Logon behaviour monitoring</small></div>"
                "<div class='right'><span class='live'></span>Models active &nbsp;|&nbsp; Developed by Methum Dulneth</div></div>",
                unsafe_allow_html=True)


def reset_numbers():
    """Called once per full script run so captions are numbered top to bottom (fragments keep their numbers)."""
    st.session_state["_nums"] = {"Figure": {}, "Table": {}}


def _number(kind: str, key: str) -> int:
    nums = st.session_state.setdefault("_nums", {"Figure": {}, "Table": {}})[kind]
    return nums.setdefault(key, len(nums) + 1)


def figure_caption(key: str, text: str):
    st.markdown(f"<p class='cap'>{text}</p>", unsafe_allow_html=True)


def table_caption(key: str, text: str):
    st.markdown(f"<p class='tcap'>{text}</p>", unsafe_allow_html=True)


def section(title: str, lead: str = None):
    title = re.sub(r"^\d+\.\d+\s+", "", title)          # no academic section numbers
    st.markdown(f"<div class='sec'>{esc(title)}</div>", unsafe_allow_html=True)
    if lead:
        st.markdown(f"<p class='lead'>{lead}</p>", unsafe_allow_html=True)


def _embed(doc: str, height: int):
    """Raw HTML in an iframe: st.iframe on current Streamlit, components.html on older versions."""
    if not is_dark():
        doc = _to_light(doc)
    if hasattr(st, "iframe"):
        st.iframe(doc, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(doc, height=height, scrolling=False)


def animating() -> bool:
    return bool(st.session_state.get("animate", False))


def _plain(o):
    """Plotly figure dict -> JSON-safe python (numpy arrays become plain lists, datetimes become strings)."""
    if isinstance(o, dict):
        if "bdata" in o and "dtype" in o:                      # plotly >= 6 stores numpy arrays as base64
            raw = o["bdata"]
            raw = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
            arr = np.frombuffer(raw, dtype=np.dtype(o["dtype"]).newbyteorder("<"))
            if "shape" in o:
                arr = arr.reshape([int(x) for x in str(o["shape"]).split(",")])
            return _plain(arr)
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        if np.issubdtype(o.dtype, np.datetime64):
            return o.astype("datetime64[ms]").astype(str).tolist()
        return _plain(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and o != o:
        return None
    if hasattr(o, "isoformat"):
        return o.isoformat(sep=" ")
    return o


def _js(obj) -> str:
    return json.dumps(_plain(obj), default=str).replace("</", "<\\/")


def key_figures(items, animate=True):
    """items: list of (label, value, note). Flat strip of headline numbers (numbers count up when scrolled into view)."""
    if not (animating() and animate):
        cells = "".join(f"<div class='f'><div class='l'>{esc(l)}</div><div class='v'>{esc(v)}</div>"
                        f"<div class='s'>{esc(s)}&nbsp;</div></div>" for l, v, s in items)
        st.markdown(f"<div class='figs'>{cells}</div>", unsafe_allow_html=True)
        return
    html_doc = _KF_HTML.replace("__ITEMS__", _js([[str(l), str(v), str(s)] for l, v, s in items]))
    _embed(html_doc, 112)


def plot(fig, animate=True):
    """Render a Plotly figure; when animations are on, traces build up (bars grow, curves draw) on first view."""
    fig = themed_fig(fig)
    if not (animating() and animate):
        st.plotly_chart(fig, width="stretch", theme=None,
                        config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "scale": 3}})
        return
    d = fig.to_dict()
    height = int(d.get("layout", {}).get("height") or 360)
    cfg = {"displaylogo": False, "toImageButtonOptions": {"format": "svg", "scale": 3}}
    doc = (_PLOT_HTML.replace("__CDN__", PLOTLY_CDN).replace("__FIG__", _js({"data": d["data"], "layout": d["layout"]}))
           .replace("__CFG__", _js(cfg)).replace("__H__", str(height)))
    _embed(doc, height + 4)


def plot3d(fig, animate=True):
    """3-D Plotly scene: points fan out from the centre on first view, then the scene orbits slowly.
    The orbit pauses while the pointer is over the figure, and there is a button to stop it."""
    fig = themed_fig(fig)
    d = fig.to_dict()
    height = int(d.get("layout", {}).get("height") or 520)
    cfg = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}
    if not (animating() and animate):
        st.plotly_chart(fig, width="stretch", theme=None, config=cfg)
        return
    doc = (_P3D_HTML.replace("__CDN__", PLOTLY_CDN).replace("__FIG__", _js({"data": d["data"], "layout": d["layout"]}))
           .replace("__CFG__", _js(cfg)).replace("__H__", str(height)))
    _embed(doc, height + 4)


def hero(title: str, byline: str, ok, bad):
    """Title block with a hand-drawn-style signal trace of hourly logon volume (drawn in once on load)."""
    ok, bad = list(ok), list(bad)
    top = max(max(o + b for o, b in zip(ok, bad)), 1)
    w, h, x0, x1, base, amp = 330, 96, 10, 322, 70, 58

    def path(vals):
        pts = [(x0 + i * (x1 - x0) / (len(vals) - 1), base - v / top * amp) for i, v in enumerate(vals)]
        return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts), pts

    p_ok, pts = path([o + b for o, b in zip(ok, bad)])
    p_bad, _ = path(bad)
    pk = max(range(len(pts)), key=lambda i: -pts[i][1])
    ticks = "".join(f"<text class='tick' x='{x0 + i * (x1 - x0) / 23:.1f}' y='84' text-anchor='middle'>{i:02d}</text>"
                    for i in (0, 6, 12, 18, 23))
    svg = (f"<svg class='trace' width='{w}' height='{h}' viewBox='0 0 {w} {h}' role='img' "
           f"aria-label='Hourly logon volume'>"
           f"<line class='axis' x1='{x0}' y1='{base}' x2='{x1}' y2='{base}'/>{ticks}"
           f"<path class='ok' pathLength='1' d='{p_ok}'/><path class='bad' pathLength='1' d='{p_bad}'/>"
           f"<circle class='ring' cx='{pts[pk][0]:.1f}' cy='{pts[pk][1]:.1f}' r='3'/>"
           f"<circle class='pk' cx='{pts[pk][0]:.1f}' cy='{pts[pk][1]:.1f}' r='3'/>"
           f"<text class='cap' x='{x0}' y='95'>Logons per hour of day: all (blue), failed (red)</text></svg>")
    st.markdown(f"<div class='titlebar'><div><p class='title'>{esc(title)}</p><p class='byline'>{esc(byline)}</p></div>"
                f"{svg}</div><div class='rule'></div>", unsafe_allow_html=True)


def status_block(models_dir, alert_file):
    """Small instrument-style status panel for the sidebar."""
    ready = all((models_dir / f).exists() for f in ("scaler.pkl", "isolation_forest.pkl", "oneclass_svm.pkl",
                                                    "lof.pkl"))
    rows = [("ok" if ready else "", "Models loaded" if ready else "Models not found")]
    if os.path.exists(alert_file):
        age = datetime.now().timestamp() - os.path.getmtime(alert_file)
        live = age < 120
        txt = "Monitor active" if live else f"Alert log updated {_ago(age)} ago"
        rows.append(("live" if live else "ok", txt))
    else:
        rows.append(("", "No alert log yet"))
    st.markdown("<div class='meta'><b>System status</b><br>" + "<br>".join(
        f"<span class='dot {c}'></span>{esc(t)}" for c, t in rows) + "</div>", unsafe_allow_html=True)


def _ago(sec: float) -> str:
    for n, u in ((86400, "d"), (3600, "h"), (60, "min")):
        if sec >= n:
            return f"{int(sec // n)} {u}"
    return f"{int(sec)} s"


_KF_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:"Helvetica Neue",Arial,sans-serif;color:#E8ECF8}
.figs{display:flex;position:relative;border-bottom:1px solid rgba(255,255,255,.16);margin-top:6px}
.figs::before{content:"";position:absolute;left:0;top:0;height:2px;width:100%;background:linear-gradient(90deg,#4CC9F0,#C77DFF);transform-origin:left;transform:scaleX(0)}
.f{flex:1;min-width:0;padding:10px 14px 10px 14px;border-left:1px solid rgba(255,255,255,.09);opacity:0;transform:translateY(8px)}
.f:first-child{border-left:none;padding-left:2px}
.l{font-size:11px;text-transform:uppercase;letter-spacing:.09em;color:#9AA6C4}
.v{font:28px Georgia,"Times New Roman",serif;line-height:1.25;font-variant-numeric:tabular-nums}
.s{font-size:12.5px;color:#8794B5;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.go .figs::before{animation:grow 1.1s cubic-bezier(.2,.7,.2,1) forwards}
.go .f{animation:rise .7s cubic-bezier(.2,.7,.2,1) forwards;animation-delay:calc(var(--i)*110ms + 150ms)}
@keyframes grow{to{transform:scaleX(1)}}
@keyframes rise{to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){.figs::before{transform:none}.f{opacity:1;transform:none}.go .f,.go .figs::before{animation:none}}
</style></head><body><div class="figs" id="s"></div><script>
const ITEMS=__ITEMS__;
const root=document.getElementById('s');
ITEMS.forEach(function(it,i){
  var d=document.createElement('div');d.className='f';d.style.setProperty('--i',i);
  d.innerHTML='<div class="l"></div><div class="v"></div><div class="s"></div>';
  d.children[0].textContent=it[0];d.children[1].textContent=it[1];d.children[2].textContent=it[2]||'\\u00a0';
  root.appendChild(d);
});
function parse(v){var m=/^(\\d[\\d,]*)(\\.(\\d+))?(%?)$/.exec(v);if(!m)return null;
  return {n:parseFloat(m[1].replace(/,/g,'')+(m[2]||'')),dec:m[3]?m[3].length:0,comma:m[1].indexOf(',')>-1,pct:m[4]};}
function fmt(x,p){var s=p.comma?x.toLocaleString('en-US',{minimumFractionDigits:p.dec,maximumFractionDigits:p.dec}):x.toFixed(p.dec);return s+p.pct;}
function run(){
  document.body.classList.add('go');
  if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;
  Array.from(root.children).forEach(function(c,i){
    var el=c.children[1],p=parse(ITEMS[i][1]);if(!p)return;
    var t0=performance.now()+150+i*110,dur=1300;el.textContent=fmt(0,p);
    function step(now){var k=Math.min(Math.max((now-t0)/dur,0),1),e=1-Math.pow(1-k,3);el.textContent=fmt(p.n*e,p);if(k<1)requestAnimationFrame(step);else el.textContent=ITEMS[i][1];}
    requestAnimationFrame(step);
  });
}
new IntersectionObserver(function(es,io){if(es.some(function(e){return e.isIntersecting})){io.disconnect();run();}},{threshold:0.3}).observe(root);
</script></body></html>"""

_PLOT_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent}#g{width:100%;height:__H__px}
</style><script src="__CDN__"></script></head><body><div id="g"></div><script>
(function(){
var FIG=__FIG__,CFG=__CFG__;
var gd=document.getElementById('g'),data=FIG.data,layout=FIG.layout||{};
delete layout.width;layout.autosize=true;layout.height=__H__;
var config=Object.assign({responsive:true},CFG);
var ANIM=!matchMedia('(prefers-reduced-motion: reduce)').matches;
function L(a){return Array.isArray(a)?a:[];}
function frame(t){
  return data.map(function(tr){
    var o={},ty=tr.type||'scatter';
    if(ty==='bar'){
      if(tr.orientation==='h')o.x=L(tr.x).map(function(v){return v*t;});else o.y=L(tr.y).map(function(v){return v*t;});
    }else if(ty==='scatter'||ty==='scattergl'){
      var n=L(tr.x).length,k=t>=1?n:Math.floor(t*n);
      o.x=tr.x.slice(0,k);o.y=tr.y.slice(0,k);if(Array.isArray(tr.text))o.text=tr.text.slice(0,k);
    }else if(ty==='heatmap'){
      o.z=tr.z.map(function(r){return r.map(function(v){return v*t;});});
    }
    return o;
  });
}
function merged(t){var f=frame(t);return data.map(function(tr,i){return Object.assign({},tr,f[i]);});}
data.forEach(function(tr){
  if(tr.type==='heatmap'&&tr.zmin==null){var fl=[].concat.apply([],tr.z);tr.zmin=Math.min.apply(null,fl);tr.zmax=Math.max.apply(null,fl);}
});
function done(){Plotly.react(gd,data,layout,config);}
function play(){
  var N=36,fr=[],idx=data.map(function(_,i){return i;});
  for(var i=1;i<=N;i++){var x=i/N;fr.push({data:frame(1-Math.pow(1-x,3)),traces:idx});}
  Plotly.animate(gd,fr,{frame:{duration:28,redraw:true},transition:{duration:0},mode:'immediate'}).then(done).catch(done);
}
var started=false;
function start(){
  if(started)return;started=true;gd.style.visibility='hidden';
  Plotly.newPlot(gd,data,layout,config).then(function(){
    if(!ANIM){gd.style.visibility='visible';return;}
    Object.keys(gd._fullLayout).forEach(function(k){
      if(/^[xy]axis\\d*$/.test(k)){var ax=gd._fullLayout[k],u=layout[k]||{};
        if(u.range==null&&ax.range){layout[k]=Object.assign({},u,{range:ax.range.slice(),autorange:false});}}
    });
    return Plotly.react(gd,merged(0),layout,config).then(function(){gd.style.visibility='visible';play();});
  }).catch(function(e){console.error(e);gd.style.visibility='visible';});
}
new IntersectionObserver(function(es,io){if(es.some(function(e){return e.isIntersecting})){io.disconnect();start();}},{threshold:0.2}).observe(gd);
})();
</script></body></html>"""


_P3D_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:Georgia,'Times New Roman',serif}
#w{position:relative}#g{width:100%;height:__H__px}
#b{position:absolute;right:10px;bottom:10px;font:12px Georgia,serif;color:#E8ECF8;background:rgba(18,26,51,.9);border:1px solid rgba(76,201,240,.55);
padding:3px 10px;cursor:pointer;border-radius:2px}#b:hover{background:rgba(76,201,240,.2)}
#h{position:absolute;left:10px;bottom:12px;font:12px Georgia,serif;color:#8794B5}
</style><script src="__CDN__"></script></head><body><div id="w"><div id="g"></div>
<span id="h">Drag to rotate, scroll to zoom, click a legend entry to hide a level</span>
<button id="b" type="button">Pause rotation</button></div><script>
(function(){
var FIG=__FIG__,CFG=__CFG__;
var gd=document.getElementById('g'),btn=document.getElementById('b');
var data=FIG.data,layout=FIG.layout||{};
delete layout.width;layout.autosize=true;layout.height=__H__;
var ANIM=!matchMedia('(prefers-reduced-motion: reduce)').matches;
var config=Object.assign({responsive:true},CFG);
var ax=['x','y','z'];
ax.forEach(function(a){
  var lo=Infinity,hi=-Infinity;
  data.forEach(function(tr){(tr[a]||[]).forEach(function(v){if(v<lo)lo=v;if(v>hi)hi=v;});});
  var p=(hi-lo)*0.06;
  layout.scene[a+'axis']=Object.assign({},layout.scene[a+'axis'],{range:[lo-p,hi+p],autorange:false});
});
var mid=ax.map(function(a){var r=layout.scene[a+'axis'].range;return (r[0]+r[1])/2;});
var orig=data.map(function(tr){return {x:tr.x.slice(),y:tr.y.slice(),z:tr.z.slice()};});
var idx=data.map(function(_,i){return i;});
function setT(t){
  var X=[],Y=[],Z=[];
  orig.forEach(function(o){
    X.push(o.x.map(function(v){return mid[0]+(v-mid[0])*t;}));
    Y.push(o.y.map(function(v){return mid[1]+(v-mid[1])*t;}));
    Z.push(o.z.map(function(v){return mid[2]+(v-mid[2])*t;}));
  });
  return Plotly.restyle(gd,{x:X,y:Y,z:Z},idx);
}
var e0=(layout.scene.camera||{}).eye||{x:1.75,y:0.9,z:0.75};
var theta=Math.atan2(e0.y,e0.x),R=Math.hypot(e0.x,e0.y),Zc=e0.z;
var spinning=ANIM,hover=false,ready=false,last=null;
function setLabel(){btn.textContent=spinning?'Pause rotation':'Resume rotation';}
btn.onclick=function(){spinning=!spinning;setLabel();};
setLabel();
if(!ANIM)btn.style.display='none';
gd.addEventListener('mouseenter',function(){hover=true;});
gd.addEventListener('mouseleave',function(){hover=false;});
function tick(ts){
  if(last===null)last=ts;var dt=Math.min(ts-last,64);last=ts;
  if(ready&&spinning&&!hover){
    theta+=dt*0.00014;
    Plotly.relayout(gd,{'scene.camera.eye':{x:R*Math.cos(theta),y:R*Math.sin(theta),z:Zc}});
  }
  requestAnimationFrame(tick);
}
function follow(){
  gd.on('plotly_relayout',function(ev){
    var c=ev&&ev['scene.camera'];
    if(c&&c.eye){theta=Math.atan2(c.eye.y,c.eye.x);R=Math.hypot(c.eye.x,c.eye.y);Zc=c.eye.z;}
  });
}
function ease(x){return 1-Math.pow(1-x,3);}
function intro(){
  var t0=null,D=1500;
  function step(ts){
    if(t0===null)t0=ts;var x=Math.min((ts-t0)/D,1);
    setT(ease(x));
    if(x<1)requestAnimationFrame(step);else{ready=true;}
  }
  requestAnimationFrame(step);
}
var started=false;
function start(){
  if(started)return;started=true;gd.style.visibility='hidden';
  if(ANIM){data.forEach(function(tr,i){tr.x=orig[i].x.map(function(){return mid[0];});
    tr.y=orig[i].y.map(function(){return mid[1];});tr.z=orig[i].z.map(function(){return mid[2];});});}
  Plotly.newPlot(gd,data,layout,config).then(function(){
    gd.style.visibility='visible';follow();
    if(ANIM){intro();requestAnimationFrame(tick);}
  }).catch(function(e){console.error(e);gd.style.visibility='visible';});
}
new IntersectionObserver(function(es,io){if(es.some(function(e){return e.isIntersecting})){io.disconnect();start();}},{threshold:0.2}).observe(gd);
})();
</script></body></html>"""


def callout(text_html: str, level: str = "note", title: str = None):
    """text_html must already be escaped where it contains data."""
    head = f"<span class='t'>{esc(title)}</span>" if title else ""
    st.markdown(f"<div class='note' style='--c:{LEVEL_COLOR.get(level, '#555')}'>{head}{text_html}</div>",
                unsafe_allow_html=True)