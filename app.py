"""CNC Machine Failure Dashboard - FYP II (AI4I 2020 dataset, Gradient Boosting model). One page: results and failure insights.
Run:  python -m streamlit run app.py
Needs (same folder): data/ai4i2020.csv, models/ai4i_gradient_boosting.joblib, models/ai4i_scaler.joblib
Optional: results/all_test_results.csv   (all created by: 01_AI4I_models.ipynb and 04_Comparison.ipynb)"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
TEAL, NAVY, BRIGHT, RED, GREEN, AMBER = "#3D41A6", "#060959", "#1118F2", "#d64545", "#2e9e6b", "#e0a100"
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TYPE_NAMES = {"TWF": "Tool wear", "HDF": "Heat build-up", "PWF": "Power", "OSF": "Overstrain", "RNF": "Random"}
SENSORS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
ENGINEERED = ["Temp gap [K]", "Power [W]", "Wear x torque [min.Nm]"]
FEATURES = ["Type"] + SENSORS + ENGINEERED   # same order the model was trained on (pipeline.py)
TYPE_MAP = {"L": 0, "M": 1, "H": 2}
READ = {"Air temperature [K]": ("Air temperature", "K", 1), "Process temperature [K]": ("Process temperature", "K", 1),
        "Rotational speed [rpm]": ("Spindle speed", "rpm", 0), "Torque [Nm]": ("Torque", "Nm", 1), "Tool wear [min]": ("Tool wear", "min", 0)}

st.set_page_config(page_title="CNC Machine Analytics", page_icon="🛠️", layout="wide")

CSS = r'''@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {--bg:#f2f4f8;--line:#e8ebf1;--ink:#26314c;--muted:#8a94a6;--blue:#45a8f5;--green:#08c79b;--rose:#f25778;--orange:#ffa30c;}
html,body,.stApp,[class*="st-"],button,input {font-family:'Inter',sans-serif;}
.stApp {background:var(--bg);color:var(--ink);}

header[data-testid="stHeader"],#MainMenu,footer,[data-testid="stToolbar"] {display:none!important;}
.block-container,[data-testid="stMainBlockContainer"] {max-width:1600px!important;padding:0 26px 36px!important;}
.hdr {margin:0 -26px 23px;background:#fff;border-bottom:1px solid var(--line);padding:0 26px 21px;}
.topbar {height:58px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #eef0f4;margin-bottom:18px;}
.brandline {display:flex;align-items:center;gap:10px;font-size:14px;font-weight:800;color:#303b54;}
.brandmark {display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:7px;background:#f0f5ff;color:#478dea;font-size:18px;}
.crumb {font-size:10px;font-weight:800;color:#a1aabb;letter-spacing:1px;margin-bottom:8px;}
.ttl {font-size:21px;font-weight:800;color:#26314c;letter-spacing:-.4px;}
.sub {font-size:12px;color:#8a94a6;margin-top:6px;line-height:1.55;}
.sec {display:flex;justify-content:space-between;align-items:baseline;gap:15px;margin:25px 0 13px;}
.sec .tt {font-size:15px;font-weight:800;color:#293550;}
.sec .note {font-size:11px;color:#919caf;}
.grid {display:grid;gap:14px;margin-bottom:15px;}
.g4 {grid-template-columns:repeat(4,minmax(0,1fr));}.g5 {grid-template-columns:repeat(5,minmax(0,1fr));}.g3 {grid-template-columns:repeat(3,minmax(0,1fr));}
.tile {border-radius:15px;padding:18px 18px 17px;min-height:132px;color:white!important;box-shadow:0 4px 13px #2830440c;transition:transform .18s;}
.tile:hover {transform:translateY(-3px);}
.tile .top {display:flex;justify-content:space-between;align-items:center;}
.tile .n {font-size:32px;font-weight:800;line-height:1.15;letter-spacing:-.7px;color:white!important;}
.tile .t {font-size:12px;font-weight:800;margin-top:11px;color:white!important;}
.tile .e {font-size:13px;font-weight:600;line-height:1.5;margin-top:5px;color:#ffffffdf!important;}
.tile svg {background:#ffffff2b;border-radius:50%;box-sizing:content-box;padding:9px;stroke:white;}
.find {background:#fff;border:1px solid var(--line);border-left:4px solid #45a8f5;border-radius:8px;padding:16px 18px;font-size:12px;color:#4b5870;line-height:1.75;box-shadow:0 2px 7px #29355006;}
.ft {background:#fff;border:1px solid var(--line);border-radius:9px;padding:17px 16px;min-height:142px;box-shadow:0 2px 7px #29355006;}
.ft .top {display:flex;justify-content:space-between;align-items:center;}
.ft .n {font-size:27px;font-weight:800;color:#293550;}
.ft .h {font-size:15px;font-weight:800;color:#293550;margin-top:9px;}
.ft .c {font-size:13px;font-weight:700;color:#4b5568;line-height:1.5;margin-top:6px;}
.tw {background:#fff;border:1px solid var(--line);border-radius:9px;overflow:hidden;box-shadow:0 2px 7px #29355006;}
.tbl {width:100%;border-collapse:collapse;table-layout:fixed;}
.tbl th {background:#f9fafc;text-align:left;padding:15px 13px;font-size:13px;color:#5b6478;font-weight:800;border-bottom:1px solid var(--line);}
.tbl td {padding:14px 13px;font-size:14px;font-weight:700;color:#26314c;border-bottom:1px solid #f0f2f5;}
.tbl tr:last-child td {border-bottom:none;}
.ch-t {font-size:15px;font-weight:800;color:#293550;margin-bottom:4px;}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlockBorderWrapper"]>div {background:#fff!important;border-color:var(--line)!important;border-radius:9px!important;}
[data-testid="stVerticalBlockBorderWrapper"] {box-shadow:0 2px 8px #29355008;}
.rk {background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px 18px 16px;box-shadow:0 2px 8px #29355008;display:flex;flex-direction:column;}
.rk-top {display:flex;justify-content:space-between;align-items:center;gap:8px;}
.rk-ic {display:inline-flex;align-items:center;justify-content:center;width:38px;height:38px;border-radius:10px;}
.rk-x {font-size:11px;font-weight:800;padding:5px 10px;border-radius:20px;white-space:nowrap;}
.rk-n {font-size:34px;font-weight:800;color:#26314c;letter-spacing:-.8px;margin-top:14px;line-height:1.1;}
.rk-s {font-size:12px;font-weight:600;color:#8a94a6;margin-top:2px;}
.rk-c {font-size:14px;font-weight:800;color:#30385C;margin-top:12px;line-height:1.4;}
.rk-a {font-size:13px;font-weight:600;color:#4b5568;line-height:1.5;margin-top:12px;padding-top:12px;border-top:1px dashed #e3e6ee;}
.rk-a b {color:#30385C;}
.rk2-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-bottom:15px;}
.rk2 {display:flex;align-items:center;gap:16px;background:#fff;border:1px solid #edf0f5;border-radius:16px;padding:16px 20px;box-shadow:0 2px 10px #2935500a;}
.rk2-wide {grid-column:1 / -1;border-color:#f2577855!important;background:linear-gradient(90deg,#fff5f7,#fff 60%)!important;}
.rk2-ic {flex:0 0 48px;width:48px;height:48px;border-radius:13px;display:flex;align-items:center;justify-content:center;}
.rk2-mid {flex:1;min-width:0;}
.rk2-c {font-size:15px;font-weight:800;color:#1f2333;line-height:1.35;}
.rk2-a {font-size:13.5px;font-weight:700;color:#3f4a60;line-height:1.5;margin-top:4px;}
.rk2-r {flex:0 0 auto;text-align:right;padding-left:16px;border-left:1px solid #eef1f6;}
.rk2-n {font-size:26px;font-weight:800;letter-spacing:-.5px;line-height:1.05;}
.rk2-s {font-size:11.5px;font-weight:600;color:#8a94a6;margin:2px 0 6px;}
.rk2-x {display:inline-block;font-size:11px;font-weight:800;padding:4px 9px;border-radius:20px;white-space:nowrap;}
@media(max-width:1000px){.rk2-grid{grid-template-columns:1fr;}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] [data-testid="stSlider"]) {border:1px solid #edf0f5!important;border-radius:16px!important;background:#fff!important;box-shadow:0 2px 10px #2935500a;padding:18px 20px!important;}
[data-testid="stSlider"] label p, [data-testid="stSelectbox"] label p {font-size:13.5px!important;font-weight:700!important;color:#30385C!important;}
.pr {background:#fff;border:1px solid #edf0f5;border-radius:16px;padding:20px 22px;box-shadow:0 2px 10px #2935500a;height:100%;}
.pr-h {font-size:16px;font-weight:800;color:#1f2333;}
.pr-top {display:flex;align-items:center;gap:22px;margin-top:14px;}
.pr-dn {flex:0 0 150px;width:150px;height:150px;border-radius:50%;display:flex;align-items:center;justify-content:center;}
.pr-dn div {width:108px;height:108px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center;}
.pr-dn b {font-size:28px;font-weight:800;line-height:1;}
.pr-dn span {font-size:12px;font-weight:800;color:#8a94a6;margin-top:4px;}
.pr-st {display:inline-flex;align-items:center;gap:8px;font-size:15px;font-weight:800;padding:8px 14px;border-radius:12px;}
.pr-tx {font-size:14px;font-weight:800;color:#3f4a60;line-height:1.55;margin-top:10px;}
.pr-l {font-size:12px;font-weight:800;color:#8a94a6;letter-spacing:.6px;margin:18px 0 8px;}
.pr-row {display:flex;align-items:center;gap:10px;border:1px solid #edf0f5;border-radius:12px;padding:9px 12px;margin-top:8px;font-size:14px;font-weight:800;color:#26314c;}
.pr-chips {display:flex;gap:8px;flex-wrap:wrap;}
.pr-chip {background:#f5f7fb;border:1px solid #e8ecf3;border-radius:10px;padding:6px 10px;font-size:13px;font-weight:800;color:#30385C;}
.fn {font-size:11px;color:#8b96a8;line-height:1.5;}
.foot {display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;border-top:1px solid #e4e8f0;padding-top:16px;margin-top:30px;font-size:10px;color:#909aad;}
@media(max-width:1150px){.g5{grid-template-columns:repeat(3,minmax(0,1fr));}.g4{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media(max-width:750px){.block-container,[data-testid="stMainBlockContainer"]{padding:0 14px 22px!important;}.hdr{margin:0 -14px 18px;padding:0 14px 19px;}.g5,.g4,.g3{grid-template-columns:repeat(2,minmax(0,1fr));}.sec{align-items:flex-start;flex-direction:column;gap:4px;}}

:root {--navy:#30385C;--navy2:#30385C;--bg:#f6f7fa;--ink:#161923;--muted:#737b8c;--blue:#30385C;}
.stApp {background:#f6f7fa;color:#161923;}
.hdr {background:#fff;}
.brandmark {background:#e9ebf3;color:#30385C;}
.find {border-left-color:#30385C;}
.ttl,.sec .tt,.ch-t {color:#30385C;}
.hdr {padding-bottom:0;margin-bottom:6px;}
.topbar {margin-bottom:0;border-bottom:none;}

/* ---------- collapsible sidebar (pure CSS: checkbox toggle, :has() for layout, :target for active item) */
.sbt {position:fixed;opacity:0;pointer-events:none;}
.sb {position:fixed;top:0;left:0;bottom:0;width:236px;background:#fff;border-right:1px solid #e8ebf1;z-index:999990;
     padding:18px 14px;box-sizing:border-box;transition:width .25s ease;display:flex;flex-direction:column;}
[data-testid="stMain"] {padding-left:236px!important;transition:padding-left .25s ease;}
.sb .logo {display:flex;align-items:center;gap:11px;height:46px;margin:0 2px 22px;white-space:nowrap;overflow:hidden;}
.sb .logo .mk {flex:0 0 44px;height:44px;border-radius:12px;background:#1f2333;display:flex;align-items:center;justify-content:center;}
.sb .logo .mk i {width:15px;height:15px;border-radius:50%;background:#fff;box-shadow:0 0 0 5px #1f2333,0 0 0 9px #fff;transform:scale(.62);}
.sb .logo b {font-size:13.5px;line-height:1.25;font-weight:800;color:#30385C;}
.sb .tog {position:absolute;top:26px;right:-15px;width:30px;height:30px;border-radius:50%;background:#fff;border:1px solid #e8ebf1;
     box-shadow:0 3px 10px #2830441a;display:flex;align-items:center;justify-content:center;cursor:pointer;transition:transform .25s;}
.sb .tog svg {transition:transform .25s;}
.sb .lbl {font-size:9.5px;font-weight:800;letter-spacing:1px;color:#a1aabb;margin:0 12px 8px;white-space:nowrap;overflow:hidden;}
.sb nav {display:flex;flex-direction:column;gap:6px;}
.sb nav a {position:relative;display:flex;align-items:center;gap:13px;height:46px;padding:0 13px;border-radius:12px;text-decoration:none!important;
     color:#737b8c!important;font-size:13px;font-weight:600;white-space:nowrap;transition:background .15s,color .15s;}
.sb nav a svg {flex:0 0 20px;}
.sb nav a span {overflow:hidden;transition:opacity .2s;}
.sb nav a:hover {background:#eef5ff;color:#2D8CFF!important;}
.sb nav a:hover svg {stroke:#2D8CFF;}
.sb .note {margin-top:auto;font-size:10px;line-height:1.5;color:#a1aabb;padding:0 12px;white-space:normal;transition:opacity .2s;}
/* active item: the section in the URL (#id), or Overview when none is chosen */
body:has(#overview:target) .sb a[href="#overview"], body:has(#caught:target) .sb a[href="#caught"],
body:has(#types:target) .sb a[href="#types"], body:has(#where:target) .sb a[href="#where"],
body:has(#combo:target) .sb a[href="#combo"], body:has(#summary:target) .sb a[href="#summary"],
body:has(#predict:target) .sb a[href="#predict"],
body:not(:has(.sec:target)) .sb a[href="#overview"] {background:#2D8CFF;color:#fff!important;font-weight:700;box-shadow:0 6px 14px #2d8cff40;}
body:has(#overview:target) .sb a[href="#overview"] svg, body:has(#caught:target) .sb a[href="#caught"] svg,
body:has(#types:target) .sb a[href="#types"] svg, body:has(#where:target) .sb a[href="#where"] svg,
body:has(#combo:target) .sb a[href="#combo"] svg, body:has(#summary:target) .sb a[href="#summary"] svg,
body:has(#predict:target) .sb a[href="#predict"] svg,
body:not(:has(.sec:target)) .sb a[href="#overview"] svg {stroke:#fff;}
.sec {scroll-margin-top:18px;}
/* collapsed */
body:has(#sbt:checked) .sb {width:76px;}
body:has(#sbt:checked) [data-testid="stMain"] {padding-left:76px!important;}
body:has(#sbt:checked) .sb .tog svg {transform:rotate(180deg);}
body:has(#sbt:checked) .sb nav a span, body:has(#sbt:checked) .sb .note, body:has(#sbt:checked) .sb .logo b {opacity:0;pointer-events:none;}
body:has(#sbt:checked) .sb .lbl {visibility:hidden;}
body:has(#sbt:checked) .sb nav a {width:46px;padding:0 13px;}
body:has(#sbt:checked) .sb nav a:hover::after {content:attr(data-tip);position:absolute;left:58px;top:50%;transform:translateY(-50%);
     background:#1f2333;color:#fff;font-size:12px;font-weight:700;padding:7px 12px;border-radius:8px;white-space:nowrap;box-shadow:0 4px 12px #0000002a;}

/* ---------- restyle inspired by card dashboards */
.stApp {background:#f5f7fb!important;}
.pg {display:flex;justify-content:space-between;align-items:center;gap:16px;background:#fff;border:1px solid #edf0f5;border-radius:16px;padding:18px 22px;margin:18px 0 6px;box-shadow:0 2px 10px #2935500a;}
.pg h1 {font-size:24px!important;font-weight:800!important;color:#1f2333!important;margin:0!important;padding:0!important;letter-spacing:-.4px;}
.pg p {font-size:14px;font-weight:700;color:#5b6478;margin:4px 0 0;}
.chips {display:flex;gap:10px;flex-wrap:wrap;}
.chip {display:inline-flex;align-items:center;gap:8px;background:#f5f7fb;border:1px solid #e8ecf3;border-radius:12px;padding:8px 12px;font-size:12.5px;font-weight:700;color:#30385C;}
.kp {background:#fff;border:1px solid #edf0f5;border-radius:16px;padding:18px 18px 16px;box-shadow:0 2px 10px #2935500a;}
.kp .ico {width:42px;height:42px;border-radius:12px;display:flex;align-items:center;justify-content:center;}
.kp .n {font-size:30px;font-weight:800;color:#1f2333;margin-top:14px;letter-spacing:-.6px;line-height:1.1;}
.kp .t {font-size:14px;font-weight:700;color:#30385C;margin-top:4px;}
.kp .bar {height:6px;border-radius:6px;background:#eef1f6;margin-top:14px;overflow:hidden;}
.kp .bar i {display:block;height:100%;border-radius:6px;}
.kp .ft2 {display:flex;justify-content:space-between;font-size:12.5px;font-weight:600;color:#8a94a6;margin-top:8px;}
.kp .ft2 b {color:#30385C;}
.two {display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:16px;}
.card {background:#fff;border:1px solid #edf0f5;border-radius:16px;padding:18px 20px;box-shadow:0 2px 10px #2935500a;}
.card-h {font-size:16px;font-weight:800;color:#1f2333;margin-bottom:12px;}
.tb2 {width:100%;border-collapse:collapse;}
.tb2 th {text-align:left;font-size:13.5px;font-weight:800;color:#30385C;padding:8px 10px;border-bottom:1px solid #eef1f6;}
.tb2 td {font-size:14px;font-weight:700;color:#26314c;padding:11px 10px;border-bottom:1px solid #f3f5f9;}
.tb2 tr:last-child td {border-bottom:none;}
.tb2,.tb2 tr,.tb2 th,.tb2 td {border-left:none!important;border-right:none!important;border-top:none!important;}
.tb2 thead tr {background:#f8fafc;}
.tb2 .nm {display:flex;align-items:center;gap:12px;}
.tb2 .sq {width:34px;height:34px;border-radius:10px;display:flex;align-items:center;justify-content:center;flex:0 0 34px;}
.tb2 .mb {height:6px;border-radius:6px;background:#eef1f6;overflow:hidden;width:100%;min-width:70px;}
.tb2 .mb i {display:block;height:100%;border-radius:6px;}
.dn {width:190px;height:190px;border-radius:50%;margin:6px auto 14px;display:flex;align-items:center;justify-content:center;}
.dn div {width:132px;height:132px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center;}
.dn b {font-size:34px;font-weight:800;color:#1f2333;line-height:1;}
.dn span {font-size:12.5px;font-weight:600;color:#8a94a6;margin-top:4px;}
.lg {display:flex;align-items:center;gap:12px;border:1px solid #e3ecfb;border-radius:12px;padding:10px 12px;margin-top:10px;}
.lg .sq {width:32px;height:32px;border-radius:9px;display:flex;align-items:center;justify-content:center;}
.lg .tx {flex:1;font-size:13.5px;font-weight:700;color:#26314c;}
.lg .tx small {display:block;font-size:11.5px;font-weight:600;color:#8a94a6;}
.lg .v {font-size:15px;font-weight:800;color:#1f2333;}
.ft .ico {width:40px;height:40px;border-radius:11px;display:flex;align-items:center;justify-content:center;}
.ft {border-radius:16px!important;border-color:#edf0f5!important;box-shadow:0 2px 10px #2935500a!important;}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:16px!important;border-color:#edf0f5!important;}
.rk {border-radius:16px!important;}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] [data-testid="stVegaLiteChart"]) {border:1px solid #edf0f5!important;border-radius:16px!important;background:#fff!important;box-shadow:0 2px 10px #2935500a;padding:16px 18px!important;}
.sec .tt {font-size:17px!important;}
@media(max-width:1150px){.two{grid-template-columns:1fr;}}
@media(max-width:750px){.sb{display:none;}[data-testid="stMain"]{padding-left:0!important;}}
'''

def _svg(paths, size=24, color="#fff"):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
IC = '<path d="M20 7h-9"/><path d="M14 17H5"/><circle cx="17" cy="17" r="3"/><circle cx="7" cy="7" r="3"/>'
ICONS = {"db": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
         "sliders": IC, "copy": '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
         "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
         "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>', "x": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
         "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>', "minus": '<circle cx="12" cy="12" r="10"/><path d="M8 12h8"/>',
         "wrench": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>',
         "thermo": '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>', "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
         "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
         "shuffle": '<path d="M2 18h1.4c1.3 0 2.5-.6 3.3-1.7l6.1-8.6c.7-1.1 2-1.7 3.3-1.7H22"/><path d="m18 2 4 4-4 4"/><path d="M2 6h1.9c1.5 0 2.9.9 3.6 2.2"/><path d="M22 18h-5.9c-1.3 0-2.6-.7-3.3-1.8l-.5-.8"/><path d="m18 14 4 4-4 4"/>'}
ICONS.update({
    "home": '<path d="M3 10.5 12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9.5"/>',
    "bars": '<path d="M3 3v18h18"/><path d="M8 17v-5"/><path d="M13 17V8"/><path d="M18 17v-8"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "text": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8"/><path d="M8 17h5"/>',
    "chev": '<path d="m15 18-6-6 6-6"/>'})
ic = lambda k, size=18, color="#5B6080": _svg(ICONS[k], size, color)


# ---------------------------------------------------------------- loading
@st.cache_data
def load_raw():
    return pd.read_csv(BASE / "data" / "ai4i2020.csv")

def _load(fname):
    try:
        return joblib.load(BASE / "models" / fname)
    except Exception as e:
        st.error("Could not load the saved model (missing, or saved with a different scikit-learn version). "
                 "Fix: re-run 01_AI4I_models.ipynb from top to bottom, then restart the app.")
        st.caption(f"Details: {type(e).__name__}: {str(e)[:150]}")
        st.stop()

@st.cache_resource
def load_model():
    return _load("ai4i_gradient_boosting.joblib")

@st.cache_resource
def load_scaler():
    return _load("ai4i_scaler.joblib")

@st.cache_data
def load_results():
    for folder in ("results", "figures"):
        p = BASE / folder / "all_test_results.csv"
        if p.exists():
            return pd.read_csv(p, index_col=[0, 1])
    return None

def score(frame):
    """Risk score (0 to 1), the model's alert (0/1) and scaled values for rows with the six input columns."""
    X = frame[["Type"] + SENSORS].copy()
    if not pd.api.types.is_numeric_dtype(X["Type"]):
        X["Type"] = X["Type"].map(TYPE_MAP)
    X["Temp gap [K]"] = X["Process temperature [K]"] - X["Air temperature [K]"]
    X["Power [W]"] = X["Torque [Nm]"] * X["Rotational speed [rpm]"] * 2 * np.pi / 60
    X["Wear x torque [min.Nm]"] = X["Tool wear [min]"] * X["Torque [Nm]"]
    Z = load_scaler().transform(X[FEATURES])
    model = load_model()
    prob = model.predict_proba(Z)[:, 1]
    return prob, (prob >= getattr(model, "threshold_", 0.5)).astype(int), Z   # alert uses the threshold tuned on validation

def reading_text(col, z, value):
    label, unit, dec = READ[col]
    v = f"{value:.{dec}f}" if dec else f"{int(round(value))}"
    return f"{label} is unusually {'high' if z > 0 else 'low'} ({v} {unit})"

@st.cache_data(show_spinner="Scoring the test runs...")
def load_test():
    raw = load_raw()
    d = raw.drop(columns=["UDI", "Product ID"] + MODES).copy()
    d["Type"] = d["Type"].map(TYPE_MAP)
    X, y = d.drop(columns="Machine failure"), d["Machine failure"]
    _, X_tmp, _, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    _, X_te, _, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
    X_te = X_te.sort_index()
    t = raw.loc[X_te.index, ["UDI", "Product ID", "Type"] + SENSORS + MODES + ["Machine failure"]].copy()
    prob, pred, Z = score(t)
    zs = Z[:, 1:6]; k = np.abs(zs).argmax(axis=1)   # the five raw sensor readings only
    t["Risk"], t["Alert"], t["Actual"] = prob, pred, t["Machine failure"].astype(int).values
    t["Unusual"] = [reading_text(SENSORS[j], zs[i, j], t.iloc[i][SENSORS[j]]) for i, j in enumerate(k)]
    def what(r):
        if r.Alert == 1 and r.Actual == 1: return "Real failure caught"
        if r.Alert == 1 and r.Actual == 0: return "False alarm"
        if r.Alert == 0 and r.Actual == 1: return "Missed failure"
        return "Correctly left alone"
    t["Result"] = t.apply(what, axis=1)
    def ftype(r):
        if r.Actual == 0: return "-"
        names = [TYPE_NAMES[m] for m in MODES if r[m] == 1]
        return ", ".join(names) if names else "Not recorded"
    t["Failure type"] = t.apply(ftype, axis=1)
    return t.reset_index(drop=True)

def light(chart):
    """Same white chart in light and dark Streamlit themes."""
    return (chart.configure(background="#FFFFFF")
                 .configure_axis(labelColor="#434868", titleColor="#434868", gridColor="#E4E6F4", domainColor="#DDE0F2", tickColor="#DDE0F2")
                 .configure_legend(labelColor="#434868", titleColor="#434868")
                 .configure_view(strokeWidth=0))

def sec(title, anchor=""):
    return f'<div class="sec" id="{anchor}"><div class="tt">{title}</div></div>'

# ---------------------------------------------------------------- page
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)
test = load_test()
tp = int(((test.Alert == 1) & (test.Actual == 1)).sum()); fn = int(((test.Alert == 0) & (test.Actual == 1)).sum())
fp = int(((test.Alert == 1) & (test.Actual == 0)).sum()); tn = int(((test.Alert == 0) & (test.Actual == 0)).sum())
real = tp + fn

NAV = [('overview', 'home', 'Overview'), ('caught', 'check', 'Failures caught'), ('types', 'wrench', 'Failure types'), ('where', 'bars', 'Where failures happen'), ('summary', 'alert', 'Risks & actions'), ('predict', 'sliders', 'Check a machine')]
nav = "".join(f'<a href="#{a}" data-tip="{t}">{ic(i, 20, "#8a91a3")}<span>{t}</span></a>' for a, i, t in NAV)
st.markdown('<input type="checkbox" id="sbt" class="sbt"><div class="sb">'
            f'<label for="sbt" class="tog" title="Collapse or expand">{ic("chev", 16, "#30385C")}</label>'
            '<div class="logo"><div class="mk"><i></i></div><b>CNC Machine<br>Analytics</b></div>'
            f'<div class="lbl">DASHBOARD</div><nav>{nav}</nav>'
            '<div class="note">AI4I 2020 dataset · Gradient Boosting model</div></div>', unsafe_allow_html=True)
st.markdown('<div class="pg"><div><h1>Machine Analytics</h1><p>Failure prediction results and failure insights for CNC milling machines</p></div>'
            f'<div class="chips"><span class="chip">{ic("db", 16, "#2D8CFF")} AI4I 2020 dataset</span>'
            f'<span class="chip">{ic("sliders", 16, "#7a5af8")} Gradient Boosting model</span></div></div>', unsafe_allow_html=True)
tab_res = st.container()   # single page: results first, failure insights below
tab_why = tab_res

# ================================================================ PAGE 1: RESULTS AND FAILURE INSIGHTS
with tab_res:
    st.markdown(sec("Overview", "overview"), unsafe_allow_html=True)
    def kp(n, title, icon, col, share, left, right):
        return (f'<div class="kp"><div class="ico" style="background:{col}1a">{ic(icon, 20, col)}</div>'
                f'<div class="n">{n:,}</div><div class="t">{title}</div>'
                f'<div class="bar"><i style="width:{share:.0f}%;background:{col}"></i></div>'
                f'<div class="ft2"><span>{left}</span><b>{right}</b></div></div>')
    alerts = tp + fp; normal = tn + fp
    st.markdown('<div class="grid g4">' +
                kp(tp, "Real failures caught", "check", "#08bf98", 100 * tp / real, f"of {real} real failures", f"{100 * tp / real:.0f}%") +
                kp(fn, "Real failures missed", "x", "#f25778", 100 * fn / real, "cause unplanned downtime", f"{100 * fn / real:.0f}%") +
                kp(fp, "False alarms", "alert", "#ffa30c", 100 * fp / alerts, f"of {alerts} alerts raised", f"{100 * fp / alerts:.0f}%") +
                kp(tn, "Correctly left alone", "minus", "#2D8CFF", 100 * tn / normal, f"of {normal:,} normal runs", f"{100 * tn / normal:.0f}%") +
                '</div>', unsafe_allow_html=True)

    st.markdown(sec("Which failure types does it catch?", "caught"), unsafe_allow_html=True)
    TCOL = {"TWF": ("wrench", "#ff8a00"), "HDF": ("thermo", "#f25778"), "PWF": ("zap", "#f5b400"), "OSF": ("gauge", "#7a5af8"), "RNF": ("shuffle", "#8a94a6")}
    rows = ""
    for m in MODES:
        n = int((test[m] == 1).sum())
        c = int(((test[m] == 1) & (test.Alert == 1)).sum())
        icn, col = TCOL[m]; pct = 100 * c / n if n else 0
        bcol = "#08bf98" if pct >= 80 else ("#ffa30c" if pct >= 50 else "#f25778")
        miss = f'<span style="color:{RED}">{n - c}</span>' if n - c > 0 else f'<span style="color:#9aa0bf">0</span>'
        rows += (f'<tr><td><div class="nm"><span class="sq" style="background:{col}1a">{ic(icn, 17, col)}</span>{TYPE_NAMES[m]}</div></td>'
                 f'<td>{n}</td><td>{c}</td><td>{miss}</td>'
                 f'<td><div style="display:flex;align-items:center;gap:10px"><div class="mb"><i style="width:{pct:.0f}%;background:{bcol}"></i></div><span style="min-width:46px;white-space:nowrap">{pct:.0f}%</span></div></td></tr>')
    table = ('<div class="card"><div class="card-h">Failures caught by type (test set)</div><table class="tb2"><thead><tr>'
             '<th style="width:30%">Failure type</th><th>In test set</th><th>Caught</th><th>Missed</th><th style="width:30%">Detection</th></tr></thead>'
             f'<tbody>{rows}</tbody></table></div>')
    share = 100 * tp / real
    donut = (f'<div class="card"><div class="card-h">Detection summary</div>'
             f'<div class="dn" style="background:conic-gradient(#08bf98 0 {share:.1f}%, #f25778 {share:.1f}% 100%)"><div><b>{tp}</b><span>of {real} caught</span></div></div>'
             f'<div class="lg"><span class="sq" style="background:#08bf981a">{ic("check", 17, "#08bf98")}</span><div class="tx">Caught<small>alert raised before failure</small></div><div class="v">{tp}</div></div>'
             f'<div class="lg"><span class="sq" style="background:#f257781a">{ic("x", 17, "#f25778")}</span><div class="tx">Missed<small>no alert raised</small></div><div class="v">{fn}</div></div>'
             f'<div class="lg"><span class="sq" style="background:#ffa30c1a">{ic("alert", 17, "#ffa30c")}</span><div class="tx">False alarms<small>alert on a normal run</small></div><div class="v">{fp}</div></div></div>')
    st.markdown(f'<div class="two">{table}{donut}</div>', unsafe_allow_html=True)

# ---- failure insights (same page as the results)
with tab_why:
    raw = load_raw().copy()
    raw["Temp gap"] = raw["Process temperature [K]"] - raw["Air temperature [K]"]
    raw["Power"] = raw["Torque [Nm]"] * raw["Rotational speed [rpm]"] * 2 * np.pi / 60
    raw["Wear x torque"] = raw["Tool wear [min]"] * raw["Torque [Nm]"]
    overall = 100 * raw["Machine failure"].mean()
    st.markdown(sec("What fails, and how often", "types"), unsafe_allow_html=True)
    sub = lambda t: raw[raw[t] == 1]
    twf, hdf, pwf, osf, rnf = sub("TWF"), sub("HDF"), sub("PWF"), sub("OSF"), sub("RNF")
    FCOL = {"wrench": "#ff8a00", "thermo": "#f25778", "zap": "#f5b400", "gauge": "#7a5af8", "shuffle": "#8a94a6"}
    ftype = lambda name, n, cause, data, icon: (f'<div class="ft"><div class="top"><div class="n">{n}</div><span class="ico" style="background:{FCOL[icon]}1a">{ic(icon, 19, FCOL[icon])}</span></div><div class="h">{name}</div><div class="c" style="color:#30385C;font-weight:600">{data}</div></div>')
    st.markdown('<div class="grid g5">' +
                ftype("Tool wear", len(twf), "The cutting tool wears out.", f"Median tool wear {twf['Tool wear [min]'].median():.0f} min", "wrench") +
                ftype("Heat build-up", len(hdf), "The machine cannot shed its heat.", f"Median temperature gap {hdf['Temp gap'].median():.1f} K, median speed {hdf['Rotational speed [rpm]'].median():.0f} rpm", "thermo") +
                ftype("Power", len(pwf), "The power needed is too low or too high.", f"Median power {pwf['Power'].median():,.0f} W", "zap") +
                ftype("Overstrain", len(osf), "The tool is pushed too hard for how worn it is.", f"Median tool wear {osf['Tool wear [min]'].median():.0f} min, torque {osf['Torque [Nm]'].median():.0f} Nm", "gauge") +
                ftype("Random", len(rnf), "Occurs at random.", "No pattern in the readings", "shuffle") + '</div>', unsafe_allow_html=True)

    def band_chart(frame, col, bins, labels, xtitle):
        d = frame.assign(Band=pd.cut(frame[col], bins=bins, labels=labels, right=False))
        t = d.groupby("Band", observed=True).agg(rate=("Machine failure", "mean"), n=("Machine failure", "size")).reset_index()
        t["rate"] *= 100
        top = t.loc[t["rate"].idxmax(), "Band"]; t["Highest"] = t["Band"] == top
        return t, top, xtitle, list(labels)
    def draw(t, xtitle, order):
        ymax = max(float(t["rate"].max()), overall) * 1.15
        bars = alt.Chart(t).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Band:N", sort=order, title=xtitle, axis=alt.Axis(labelAngle=0, labelFontSize=11)),
            y=alt.Y("rate:Q", title="% of runs that failed", scale=alt.Scale(domain=[0, ymax], nice=False), axis=alt.Axis(gridColor="#E4E6F4", domain=False)),
            color=alt.condition("datum.Highest", alt.value("#f25778"), alt.value("#45a8f5")),
            tooltip=[alt.Tooltip("Band:N"), alt.Tooltip("rate:Q", format=".1f", title="% failed"), alt.Tooltip("n:Q", title="runs")])
        rule = alt.Chart(pd.DataFrame({"y": [overall]})).mark_rule(color=NAVY, strokeDash=[5, 4]).encode(y="y:Q")
        t = t.assign(ypos=t["rate"].clip(lower=overall))
        labels = alt.Chart(t).mark_text(dy=-8, fontSize=11, color=NAVY, fontWeight="bold").encode(
            x=alt.X("Band:N", sort=order), y=alt.Y("ypos:Q"), text=alt.Text("rate:Q", format=".1f"))
        return (bars + rule + labels).properties(height=230)
    wear = band_chart(raw, "Tool wear [min]", [0, 50, 100, 150, 200, 300], ["0-49", "50-99", "100-149", "150-199", "200+"], "Minutes the tool has been used")
    torq = band_chart(raw, "Torque [Nm]", [0, 20, 30, 40, 50, 60, 100], ["under 20", "20-29", "30-39", "40-49", "50-59", "60+"], "Torque (Nm)")
    spd = band_chart(raw, "Rotational speed [rpm]", [0, 1300, 1500, 1700, 2000, 4000], ["under 1,300", "1,300-1,499", "1,500-1,699", "1,700-1,999", "2,000+"], "Spindle speed (rpm)")
    gap = band_chart(raw, "Temp gap", [0, 8, 8.6, 9, 10, 11, 20], ["under 8.0", "8.0-8.5", "8.6-8.9", "9.0-9.9", "10.0-10.9", "11.0+"], "Process minus air temperature (K)")
    def card_chart(col, title, chart):
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="ch-t">{title}</div>', unsafe_allow_html=True)
                st.altair_chart(light(chart), width="stretch", theme=None)
    hm = raw.assign(W=pd.cut(raw["Tool wear [min]"], bins=list(range(0, 275, 25)), right=False), T=pd.cut(raw["Torque [Nm]"], bins=list(range(0, 90, 10)), right=False))
    g = hm.groupby(["W", "T"], observed=True).agg(rate=("Machine failure", "mean"), n=("Machine failure", "size")).reset_index(); g["rate"] *= 100
    g["Wear"] = g["W"].apply(lambda b: f"{int(b.left)}-{int(b.right) - 1}"); g["Torque"] = g["T"].apply(lambda b: f"{int(b.left)}-{int(b.right) - 1}")
    g["shown"] = np.where(g["n"] >= 30, g["rate"], np.nan)
    wl = [f"{a}-{a + 24}" for a in range(0, 250, 25)]; tl = [f"{a}-{a + 9}" for a in range(70, -1, -10)]
    solid = g[g["n"] >= 30]; worst = solid.loc[solid["rate"].idxmax()]
    g["Worst"] = (g["Wear"] == worst["Wear"]) & (g["Torque"] == worst["Torque"])
    st.markdown(sec("Where failures happen", "where"), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    card_chart(c1, "By tool wear", draw(wear[0], wear[2], wear[3]))
    card_chart(c2, "By torque", draw(torq[0], torq[2], torq[3]))
    c3, c4 = st.columns(2)
    card_chart(c3, "By spindle speed", draw(spd[0], spd[2], spd[3]))
    card_chart(c4, "By temperature gap", draw(gap[0], gap[2], gap[3]))

    st.markdown(sec("Key Risks and Actions", "summary"), unsafe_allow_html=True)
    top_of = lambda t, b: t.loc[t.Band == b, "rate"].iloc[0]
    def risk_card(icon, rate, cond, action, wide=False):
        times = rate / overall
        col = "#f25778" if times >= 10 else "#ffa30c"
        tx = f"{times:.1f}" if times < 10 else f"{times:.0f}"
        wc = " rk2-wide" if wide else ""
        return (f'<div class="rk2{wc}"><span class="rk2-ic" style="background:{col}1a">{ic(icon, 22, col)}</span>'
                f'<div class="rk2-mid"><div class="rk2-c">{cond}</div><div class="rk2-a">{action}</div></div>'
                f'<div class="rk2-r"><div class="rk2-n" style="color:{col}">{rate:.1f}%</div><div class="rk2-s">failed</div>'
                '</div></div>')
    heat = raw[(raw["Temp gap"] < 8.6) & (raw["Rotational speed [rpm]"] < 1380)]
    heat_rate, heat_n = 100 * heat["Machine failure"].mean(), len(heat)
    w_lim = wear[1].replace("+", "")
    t_lim = torq[1].replace("+", "")
    cards = (risk_card("wrench", top_of(wear[0], wear[1]), f"Tool wear {wear[1]} min",
                       f"Inspect or replace the tool before it reaches {w_lim} minutes.") +
             risk_card("gauge", top_of(torq[0], torq[1]), f"Torque {torq[1]} Nm",
                       f"Avoid running above {t_lim} Nm, or check the tool when torque stays high.") +
             risk_card("zap", top_of(spd[0], spd[1]), f"Spindle speed {spd[1]} rpm",
                       "Check low-speed jobs for power and overstrain problems.") +
             risk_card("alert", float(worst["rate"]), f"Tool wear {worst['Wear']} min + torque {worst['Torque']} Nm",
                       "Inspect worn tools running under high torque first.") +
             risk_card("thermo", heat_rate, "Temperature gap under 8.6 K + spindle speed under 1,380 rpm",
                       "Check cooling and avoid slow-speed jobs when the machine runs hot.", wide=True))
    st.markdown(
                f'<div class="rk2-grid">{cards}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- check a machine (live prediction)
st.markdown(sec("Check a machine", "predict"), unsafe_allow_html=True)
st.markdown('<p class="fn" style="margin:-4px 0 12px">Enter the current readings of a machine to see its failure risk from the Gradient Boosting model.</p>', unsafe_allow_html=True)
pc1, pc2 = st.columns([1, 1])
with pc1:
    with st.container():
        q_type = st.selectbox("Product quality", ["L", "M", "H"], index=0, format_func=lambda v: {"L": "Low (L)", "M": "Medium (M)", "H": "High (H)"}[v])
        q_air = st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1)
        q_proc = st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1)
        q_rpm = st.slider("Spindle speed (rpm)", 1150, 2900, 1500, 10)
        q_tq = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.5)
        q_wear = st.slider("Tool wear (min)", 0, 255, 100, 1)
row = pd.DataFrame([{"Type": q_type, "Air temperature [K]": q_air, "Process temperature [K]": q_proc,
                     "Rotational speed [rpm]": q_rpm, "Torque [Nm]": q_tq, "Tool wear [min]": q_wear}])
p_risk, p_alert, p_z = score(row)
risk, alert = float(p_risk[0]), int(p_alert[0])
thr = getattr(load_model(), "threshold_", 0.5)
zs = p_z[0, 1:6]; j = int(np.abs(zs).argmax())
unusual = reading_text(SENSORS[j], zs[j], row.iloc[0][SENSORS[j]]) if abs(zs[j]) >= 1.5 else "All readings are within the normal range"
gap_v = q_proc - q_air; pw_v = q_tq * q_rpm * 2 * np.pi / 60; wt_v = q_wear * q_tq
osf_lim = {"L": 11000, "M": 12000, "H": 13000}[q_type]
why = []
if q_wear >= 200: why.append(("wrench", "#ff8a00", "Tool wear is in the high-risk range (200+ min)"))
if q_tq >= 60: why.append(("gauge", "#f25778", "Torque is in the high-risk range (60+ Nm)"))
if gap_v < 8.6 and q_rpm < 1380: why.append(("thermo", "#f25778", "Heat build-up conditions: small temperature gap at low speed"))
if pw_v < 3500 or pw_v > 9000: why.append(("zap", "#f5b400", f"Power is outside the safe range ({pw_v:,.0f} W)"))
if wt_v > osf_lim: why.append(("gauge", "#7a5af8", f"Tool wear × torque is above the overstrain limit for this quality ({wt_v:,.0f} min·Nm)"))
if alert:
    col, label, msg = "#f25778", "Alert: inspect this machine", "The model predicts a failure. Schedule an inspection before the next run."
elif risk >= thr / 2:
    col, label, msg = "#ffa30c", "Watch closely", "No alert yet, but the risk is rising. Keep an eye on this machine."
else:
    col, label, msg = "#08bf98", "Normal", "No alert. The readings look like normal operation."
why_html = "".join(f'<div class="pr-row"><span class="sq" style="width:28px;height:28px;border-radius:8px;display:flex;align-items:center;justify-content:center;background:{c}1a">{ic(icn, 15, c)}</span>{t}</div>' for icn, c, t in why) \
           or '<div class="pr-row" style="color:#8a94a6">No known failure condition is met.</div>'
with pc2:
    st.markdown(f'''<div class="pr"><div class="pr-h">Prediction</div>
<div class="pr-top"><div class="pr-dn" style="background:conic-gradient({col} 0 {100 * risk:.1f}%, #eef1f6 {100 * risk:.1f}% 100%)"><div><b style="color:{col}">{100 * risk:.0f}%</b><span>failure risk</span></div></div>
<div><span class="pr-st" style="color:{col};background:{col}14">{ic("alert" if alert else "check", 18, col)} {label}</span>
<div class="pr-tx">{msg}</div><div class="pr-tx" style="color:#6b7487;font-weight:800;margin-top:6px">An alert is raised when the risk reaches {100 * thr:.0f}%.</div></div></div>
<div class="pr-l">MOST UNUSUAL READING</div><div class="pr-row">{ic("sliders", 15, "#2D8CFF")} {unusual}</div>
<div class="pr-l">WARNING SIGNS</div>{why_html}
<div class="pr-l">CALCULATED VALUES</div><div class="pr-chips"><span class="pr-chip">Temperature gap {gap_v:.1f} K</span><span class="pr-chip">Power {pw_v:,.0f} W</span><span class="pr-chip">Wear × torque {wt_v:,.0f} min·Nm</span></div></div>''', unsafe_allow_html=True)
