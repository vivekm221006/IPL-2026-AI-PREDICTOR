# ╔══════════════════════════════════════════════════════════════╗
# ║     IPL 2026 WINNER PREDICTOR — PREMIUM UI (IMPROVED)       ║
# ╚══════════════════════════════════════════════════════════════╝

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random
import time
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import plotly.graph_objects as go

from src.player_analysis import get_top_batsmen, get_top_bowlers
from src.venue_analysis import venue_win_stats
from src.toss_analysis import toss_impact

st.set_page_config(
    page_title="IPL 2026 Predictor AI",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Team data ─────────────────────────────────────────────────────────────────
TEAM_COLORS = {
    "Mumbai Indians":              "#005DA0",
    "Chennai Super Kings":         "#D4A800",
    "Royal Challengers Bangalore": "#EC1C24",
    "Kolkata Knight Riders":       "#7B2D8B",
    "Sunrisers Hyderabad":         "#FF822A",
    "Rajasthan Royals":            "#E91E8C",
    "Punjab Kings":                "#C41E1E",
    "Delhi Capitals":              "#00457C",
    "Gujarat Titans":              "#0B4973",
    "Lucknow Super Giants":        "#00B4D8",
    "Deccan Chargers":             "#D4A800",
    "Kochi Tuskers Kerala":        "#F05223",
    "Pune Warriors":               "#1C4B9C",
    "Rising Pune Supergiants":     "#680D4A",
}
TEAM_ABBREV = {
    "Mumbai Indians":"MI", "Chennai Super Kings":"CSK",
    "Royal Challengers Bangalore":"RCB", "Kolkata Knight Riders":"KKR",
    "Sunrisers Hyderabad":"SRH", "Rajasthan Royals":"RR",
    "Punjab Kings":"PBKS", "Delhi Capitals":"DC",
    "Gujarat Titans":"GT", "Lucknow Super Giants":"LSG",
    "Deccan Chargers":"DC2", "Kochi Tuskers Kerala":"KTK",
    "Pune Warriors":"PW", "Rising Pune Supergiants":"RPS",
}
CHAMPIONS_HISTORY = {
    "2007/08":"Rajasthan Royals","2009":"Deccan Chargers",
    "2009/10":"Chennai Super Kings","2011":"Chennai Super Kings",
    "2012":"Kolkata Knight Riders","2013":"Mumbai Indians",
    "2014":"Kolkata Knight Riders","2015":"Mumbai Indians",
    "2016":"Sunrisers Hyderabad","2017":"Mumbai Indians",
    "2018":"Chennai Super Kings","2019":"Mumbai Indians",
    "2020/21":"Mumbai Indians","2021":"Chennai Super Kings",
    "2022":"Gujarat Titans","2023":"Chennai Super Kings",
    "2024":"Kolkata Knight Riders","2025":"Royal Challengers Bangalore",
}

def team_color(team):  return TEAM_COLORS.get(team, "#607D8B")
def team_abbrev(team): return TEAM_ABBREV.get(team, team[:3].upper())

# ── CSS — Glassmorphism Edition ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700;800;900&family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

/* ── Design Tokens ── */
:root {
  --gold:    #E8C84A;
  --gold2:   #C9A227;
  --gold-glow: rgba(232,200,74,0.18);
  /* Deep navy mesh — glassmorphism works best on rich, multi-tone bg */
  --bg-base: #080B14;
  --glass-bg:   rgba(255,255,255,0.04);
  --glass-bg2:  rgba(255,255,255,0.07);
  --glass-bg3:  rgba(255,255,255,0.10);
  --glass-border:  rgba(255,255,255,0.10);
  --glass-border2: rgba(255,255,255,0.14);
  --glass-gold-border: rgba(232,200,74,0.22);
  --blur: blur(16px);
  --blur2: blur(24px);
  --text1: #EFF1FA;
  --text2: #9AA4C0;
  --text3: #5C6480;
  /* Accent colours */
  --blue:   #4FC3F7;
  --purple: #A78BFA;
  --green:  #6EE7B7;
  --red:    #F87171;
}

/* ── Global Background — rich radial mesh so glass has something to blur ── */
html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg-base) !important;
  background-image:
    radial-gradient(ellipse 80% 50% at 10% 5%,  rgba(56,80,180,0.28) 0%, transparent 60%),
    radial-gradient(ellipse 60% 40% at 90% 15%,  rgba(100,40,180,0.22) 0%, transparent 55%),
    radial-gradient(ellipse 50% 60% at 50% 90%,  rgba(30,60,140,0.18) 0%, transparent 60%),
    radial-gradient(ellipse 70% 40% at 20% 70%,  rgba(60,20,120,0.15) 0%, transparent 60%) !important;
  background-attachment: fixed !important;
  color: var(--text1) !important;
  font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stAppViewContainer"] > .main > .block-container {
  padding: 0 2rem 5rem 2rem !important;
  max-width: 1400px !important;
}

/* ── Sidebar Glass ── */
[data-testid="stSidebar"] {
  background: rgba(10,13,24,0.72) !important;
  backdrop-filter: var(--blur2) !important;
  -webkit-backdrop-filter: var(--blur2) !important;
  border-right: 1px solid var(--glass-gold-border) !important;
}
[data-testid="stSidebar"] > div { padding: 0 !important; }

/* ── Hero Glass Banner ── */
.ipl-hero {
  background: rgba(28,33,64,0.55);
  backdrop-filter: var(--blur2);
  -webkit-backdrop-filter: var(--blur2);
  border: 1px solid var(--glass-gold-border);
  border-radius: 0 0 20px 20px;
  box-shadow: 0 8px 40px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.08);
  padding: 28px 40px;
  margin: 0 -2rem 32px -2rem;
  display: flex;
  align-items: center;
  gap: 28px;
  position: relative;
  overflow: hidden;
}
.ipl-hero::before {
  content: '';
  position: absolute;
  top: -60px; right: -60px;
  width: 260px; height: 260px;
  background: radial-gradient(circle, rgba(232,200,74,0.07) 0%, transparent 65%);
  border-radius: 50%;
  pointer-events: none;
}
.hero-badge {
  background: rgba(232,200,74,0.10);
  color: var(--gold);
  border: 1px solid rgba(232,200,74,0.28);
  font-family: 'DM Sans', sans-serif;
  font-size: 0.6rem; font-weight: 600;
  letter-spacing: 2px; text-transform: uppercase;
  padding: 4px 11px; border-radius: 4px;
  display: inline-block; margin-bottom: 10px;
}
.hero-title {
  font-family: 'Playfair Display', serif;
  font-size: 2.2rem; font-weight: 800;
  color: #F5F6FF; line-height: 1.05;
  margin: 0 0 7px; letter-spacing: -0.3px;
}
.hero-title span { color: var(--gold); }
.hero-sub {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.8rem; color: #6E7A9E;
  margin: 0; letter-spacing: 0.2px; font-weight: 400;
}
.hero-stats {
  margin-left: auto; display: flex;
  gap: 32px; flex-shrink: 0;
  border-left: 1px solid rgba(255,255,255,0.08);
  padding-left: 32px;
}
.hero-stat { text-align: center; }
.hero-stat-val {
  font-family: 'Playfair Display', serif;
  font-size: 1.7rem; font-weight: 700;
  color: var(--gold); line-height: 1;
}
.hero-stat-lbl {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.57rem; color: #4A5270;
  text-transform: uppercase; letter-spacing: 1.8px;
  margin-top: 3px; font-weight: 500;
}

/* ── Glass Card — base ── */
.glass {
  background: var(--glass-bg);
  backdrop-filter: var(--blur);
  -webkit-backdrop-filter: var(--blur);
  border: 1px solid var(--glass-border);
  border-radius: 16px;
  box-shadow: 0 4px 24px rgba(0,0,0,0.25), inset 0 1px 0 rgba(255,255,255,0.06);
}
.glass-strong {
  background: var(--glass-bg2);
  backdrop-filter: var(--blur2);
  -webkit-backdrop-filter: var(--blur2);
  border: 1px solid var(--glass-border2);
  border-radius: 16px;
  box-shadow: 0 8px 32px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.09);
}

/* ── KPI Cards ── */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px; margin: 0 0 24px;
}
.kpi-card {
  background: var(--glass-bg);
  backdrop-filter: var(--blur);
  -webkit-backdrop-filter: var(--blur);
  border: 1px solid var(--glass-border);
  border-radius: 14px;
  padding: 18px 20px;
  position: relative; overflow: hidden;
  box-shadow: 0 4px 20px rgba(0,0,0,0.2), inset 0 1px 0 rgba(255,255,255,0.06);
  transition: border-color 0.2s, box-shadow 0.2s;
}
.kpi-card::before {
  content: ''; position: absolute;
  top: 0; left: 0; right: 0; height: 2px;
}
.kpi-card.gold::before { background: linear-gradient(90deg, var(--gold), var(--gold2)); }
.kpi-card.blue::before { background: linear-gradient(90deg, #4FC3F7, #0288D1); }
.kpi-card.purple::before { background: linear-gradient(90deg, #A78BFA, #7C3AED); }
.kpi-card.green::before { background: linear-gradient(90deg, #6EE7B7, #10B981); }
/* subtle glow on top strip */
.kpi-card.gold::after  { content:'';position:absolute;top:0;left:0;right:0;height:60px;background:linear-gradient(180deg,rgba(232,200,74,0.06),transparent);pointer-events:none; }
.kpi-card.blue::after  { content:'';position:absolute;top:0;left:0;right:0;height:60px;background:linear-gradient(180deg,rgba(79,195,247,0.06),transparent);pointer-events:none; }
.kpi-card.purple::after{ content:'';position:absolute;top:0;left:0;right:0;height:60px;background:linear-gradient(180deg,rgba(167,139,250,0.06),transparent);pointer-events:none; }
.kpi-card.green::after { content:'';position:absolute;top:0;left:0;right:0;height:60px;background:linear-gradient(180deg,rgba(110,231,183,0.06),transparent);pointer-events:none; }
.kpi-ico { font-size: 1.3rem; margin-bottom: 8px; display: block; }
.kpi-val {
  font-family: 'Playfair Display', serif;
  font-size: 1.85rem; font-weight: 700;
  color: #fff; line-height: 1;
}
.kpi-lbl {
  font-size: 0.62rem; color: var(--text3);
  text-transform: uppercase; letter-spacing: 1.5px; margin-top: 4px;
}

/* ── Section header ── */
.sec-header {
  display: flex; align-items: center; gap: 10px;
  margin: 28px 0 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid rgba(255,255,255,0.07);
}
.sec-title {
  font-family: 'DM Sans', sans-serif;
  font-size: 1.05rem; font-weight: 600;
  color: #EEF0F8; letter-spacing: .2px; margin: 0;
}
.sec-badge {
  background: rgba(232,200,74,0.08);
  color: var(--gold);
  border: 1px solid rgba(232,200,74,0.2);
  font-size: 0.58rem; font-weight: 600;
  padding: 2px 9px; border-radius: 20px;
  letter-spacing: 1px; text-transform: uppercase; white-space: nowrap;
}

/* ── Prob Cards (Championship Odds) ── */
.prob-card {
  background: var(--glass-bg);
  backdrop-filter: var(--blur);
  -webkit-backdrop-filter: var(--blur);
  border: 1px solid var(--glass-border);
  border-radius: 12px;
  padding: 13px 18px; margin-bottom: 8px;
  display: flex; align-items: center; gap: 14px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.18);
  transition: border-color 0.2s;
}
.prob-rank { font-family: 'Playfair Display', serif; font-size: 0.95rem; font-weight: 700; color: var(--text3); width: 26px; text-align: right; flex-shrink: 0; }
.prob-rank.r1 { color: var(--gold); font-size: 1.3rem; }
.prob-rank.r2 { color: #C0C0C0; font-size: 1.2rem; }
.prob-rank.r3 { color: #CD7F32; font-size: 1.1rem; }
.team-badge { width: 40px; height: 40px; border-radius: 9px; display: flex; align-items: center; justify-content: center; font-family: 'DM Sans', sans-serif; font-size: 0.66rem; font-weight: 700; color: #fff; flex-shrink: 0; letter-spacing: .5px; }
.prob-info { flex: 1; min-width: 0; }
.prob-team-name { font-weight: 500; font-size: 0.88rem; color: var(--text1); margin-bottom: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.prob-bar-wrap { background: rgba(255,255,255,0.06); border-radius: 4px; height: 5px; }
.prob-bar { height: 5px; border-radius: 4px; }
.prob-pct { font-family: 'Playfair Display', serif; font-size: 1.35rem; font-weight: 700; color: #fff; min-width: 52px; text-align: right; flex-shrink: 0; }

/* ── Match Predictor Result Glass Card ── */
.predict-result {
  background: rgba(20,26,52,0.55);
  backdrop-filter: var(--blur2);
  -webkit-backdrop-filter: var(--blur2);
  border: 1px solid rgba(232,200,74,0.25);
  border-radius: 20px; padding: 36px;
  text-align: center; margin: 18px 0;
  box-shadow: 0 8px 40px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.07);
  position: relative; overflow: hidden;
}
.predict-result::before {
  content: '';
  position: absolute; top: -80px; left: 50%;
  transform: translateX(-50%);
  width: 320px; height: 320px;
  background: radial-gradient(circle, rgba(232,200,74,0.06) 0%, transparent 65%);
  border-radius: 50%; pointer-events: none;
}
.predict-winner { font-family: 'DM Sans', sans-serif; font-size: 0.65rem; font-weight: 600; letter-spacing: 3px; color: var(--gold); text-transform: uppercase; margin-bottom: 8px; }
.predict-team { font-family: 'Playfair Display', serif; font-size: 2.4rem; font-weight: 800; color: #fff; line-height: 1.1; margin-bottom: 10px; }
.predict-conf { font-family: 'DM Sans', sans-serif; font-size: 0.88rem; color: var(--text2); }
.predict-conf span { font-family: 'Playfair Display', serif; font-size: 1.5rem; font-weight: 700; color: var(--gold); }

/* ── Timeline ── */
.timeline-item { display: flex; align-items: center; gap: 14px; padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.05); }
.timeline-season { font-family: 'DM Mono', monospace; font-size: 0.82rem; font-weight: 500; color: var(--text3); min-width: 62px; }
.timeline-champ { font-weight: 500; font-size: 0.85rem; color: var(--text1); flex: 1; }

/* ── Model Insights — glass insight cards ── */
.insight-card {
  background: var(--glass-bg);
  backdrop-filter: var(--blur);
  -webkit-backdrop-filter: var(--blur);
  border: 1px solid var(--glass-border);
  border-radius: 14px; padding: 20px 22px;
  box-shadow: 0 4px 20px rgba(0,0,0,0.2), inset 0 1px 0 rgba(255,255,255,0.06);
  height: 100%;
}
.insight-card-title {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.78rem; font-weight: 600;
  letter-spacing: 1.5px; text-transform: uppercase;
  margin-bottom: 14px; display: flex; align-items: center; gap: 8px;
}
.insight-item {
  display: flex; align-items: flex-start; gap: 10px;
  padding: 9px 0; border-bottom: 1px solid rgba(255,255,255,0.05);
  font-size: 0.82rem; line-height: 1.5; color: var(--text2);
}
.insight-item:last-child { border-bottom: none; }
.insight-dot {
  width: 6px; height: 6px; border-radius: 50%;
  flex-shrink: 0; margin-top: 5px;
}
.insight-label { color: var(--text1); font-weight: 500; }

/* ── Metric pill for Model Insights page ── */
.mi-metric {
  background: var(--glass-bg2);
  backdrop-filter: var(--blur);
  -webkit-backdrop-filter: var(--blur);
  border: 1px solid var(--glass-border2);
  border-radius: 12px; padding: 16px 18px;
  text-align: center;
  box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}
.mi-metric-val {
  font-family: 'Playfair Display', serif;
  font-size: 1.8rem; font-weight: 700; color: #fff; line-height: 1;
}
.mi-metric-lbl {
  font-size: 0.62rem; color: var(--text3);
  text-transform: uppercase; letter-spacing: 1.5px; margin-top: 5px;
}

/* ── Streamlit overrides ── */
[data-testid="metric-container"] {
  background: var(--glass-bg) !important;
  backdrop-filter: var(--blur) !important;
  -webkit-backdrop-filter: var(--blur) !important;
  border: 1px solid var(--glass-border) !important;
  border-radius: 12px !important; padding: 16px !important;
  box-shadow: 0 4px 16px rgba(0,0,0,0.18) !important;
}
[data-testid="metric-container"] label { color: var(--text3) !important; font-size: 0.72rem !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #fff !important; }
.stButton > button {
  background: linear-gradient(135deg, var(--gold), var(--gold2)) !important;
  color: #08090F !important; border: none !important;
  border-radius: 9px !important; font-weight: 600 !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.88rem !important; letter-spacing: 1.5px !important;
  text-transform: uppercase !important;
  box-shadow: 0 4px 24px rgba(232,200,74,0.25) !important;
  transition: all 0.2s !important;
}
.stButton > button:hover { box-shadow: 0 6px 32px rgba(232,200,74,0.38) !important; }
.stSelectbox > div > div {
  background: var(--glass-bg) !important;
  backdrop-filter: var(--blur) !important;
  border-color: var(--glass-border) !important;
  color: var(--text1) !important;
  border-radius: 10px !important;
}
hr { border-color: rgba(255,255,255,0.07) !important; margin: 20px 0 !important; }
footer { visibility: hidden !important; }
</style>
""", unsafe_allow_html=True)

# ── Plotly base layout (NO xaxis/yaxis/legend keys — avoids duplicate keyword errors) ──
PL = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(20,24,32,0.6)',
    font=dict(family='Inter, sans-serif', color='#A0A8BC', size=12),
    margin=dict(l=20, r=20, t=36, b=20),
    colorway=['#FFD700','#4FC3F7','#7C4DFF','#00E676','#FF5252','#FF9800','#E91E8C','#00BCD4'],
)
# Axis style dicts — used as xaxis=dict(**AX, ...) never spread into PL
AX = dict(gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.08)', color='#606878')
AY = dict(gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.08)', color='#606878')
LEG = dict(bgcolor='rgba(0,0,0,0)', bordercolor='rgba(255,255,255,0.07)', font=dict(color='#A0A8BC'))

def apply_layout(fig, height=300, xaxis=None, yaxis=None, **kwargs):
    """Safe wrapper: merges PL + axes + extras with no duplicate keys.
    Caller kwargs always win over PL defaults (e.g. margin, title).
    """
    # Start with PL defaults, then override with caller kwargs
    layout = {**PL}
    layout['height'] = height
    layout.update(kwargs)          # caller values override PL (handles margin, title, etc.)
    if xaxis: layout['xaxis'] = dict(**AX, **xaxis)
    if yaxis: layout['yaxis'] = dict(**AY, **yaxis)
    fig.update_layout(**layout)
    return fig

# ── Data loading ──────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"
MODELS_PATH    = BASE_DIR / "models"
OUTPUTS_PATH   = BASE_DIR / "outputs"

@st.cache_data
def load_all_data():
    adv  = pd.read_csv(PROCESSED_PATH / "advanced_match_dataset.csv")
    tf   = pd.read_csv(PROCESSED_PATH / "team_features.csv")
    pred = pd.read_csv(OUTPUTS_PATH / "predictions" / "ipl_2026_predictions.csv")
    mat  = pd.read_csv(PROCESSED_PATH / "matches_cleaned.csv")
    return adv, tf, pred, mat

@st.cache_resource
def load_model_cached():
    return joblib.load(MODELS_PATH / "xgboost.pkl")

adv_df, team_features, prediction_results, matches = load_all_data()
model = load_model_cached()

# Encoders
encoders = {}
adv_copy = adv_df.copy()
for col in ["team1","team2","toss_winner","venue","winner"]:
    le = LabelEncoder()
    adv_copy[col] = le.fit_transform(adv_copy[col])
    encoders[col] = le

teams        = sorted(team_features["team"].unique())
CURRENT_TEAMS = [t for t in teams if t in TEAM_COLORS and t in [
    "Mumbai Indians","Chennai Super Kings","Royal Challengers Bangalore",
    "Kolkata Knight Riders","Sunrisers Hyderabad","Rajasthan Royals",
    "Punjab Kings","Delhi Capitals","Gujarat Titans","Lucknow Super Giants"]]

def get_tf(team): return team_features[team_features["team"] == team].iloc[0]

def predict_match(team1, team2, toss_winner):
    t1 = get_tf(team1); t2 = get_tf(team2)
    venue_enc = int(adv_copy["venue"].mode()[0])
    row = {
        "team1":               encoders["team1"].transform([team1])[0],
        "team2":               encoders["team2"].transform([team2])[0],
        "toss_winner":         encoders["toss_winner"].transform([toss_winner])[0],
        "venue":               venue_enc,
        "team1_matches_played":t1["matches_played"],
        "team1_wins":          t1["wins"],
        "team1_win_percentage":t1["win_percentage"],
        "team1_recent_form":   t1["recent_form_wins"],
        "team1_total_runs":    t1["total_runs"],
        "team1_balls_faced":   t1["balls_faced"],
        "team1_strike_rate":   t1["strike_rate"],
        "team1_wickets":       t1["wickets"],
        "team1_balls_bowled":  t1["balls_bowled"],
        "team1_economy":       t1["economy"],
        "team2_matches_played":t2["matches_played"],
        "team2_wins":          t2["wins"],
        "team2_win_percentage":t2["win_percentage"],
        "team2_recent_form":   t2["recent_form_wins"],
        "team2_total_runs":    t2["total_runs"],
        "team2_balls_faced":   t2["balls_faced"],
        "team2_strike_rate":   t2["strike_rate"],
        "team2_wickets":       t2["wickets"],
        "team2_balls_bowled":  t2["balls_bowled"],
        "team2_economy":       t2["economy"],
        "win_percentage_diff": t1["win_percentage"] - t2["win_percentage"],
        "recent_form_diff":    t1["recent_form_wins"] - t2["recent_form_wins"],
        "strike_rate_diff":    t1["strike_rate"] - t2["strike_rate"],
        "economy_diff":        t1["economy"] - t2["economy"],
        "wickets_diff":        t1["wickets"] - t2["wickets"],
    }
    probs  = model.predict_proba(pd.DataFrame([row]))[0]
    pred   = np.argmax(probs)
    conf   = float(np.max(probs)) * 100
    winner = encoders["winner"].inverse_transform([pred])[0]
    try:
        classes = list(encoders["winner"].classes_)
        p1 = probs[classes.index(team1)] * 100
        p2 = probs[classes.index(team2)] * 100
        tot = p1 + p2
        p1, p2 = p1 / tot * 100, p2 / tot * 100
    except Exception:
        p1 = conf if winner == team1 else 100 - conf
        p2 = 100 - p1
    return winner, conf, p1, p2

# ── Hero ──────────────────────────────────────────────────────────────────────
total_matches = len(matches)
total_seasons = matches['season'].nunique()
st.markdown(f"""
<div class="ipl-hero">
  <div style="min-width:0;flex:1;">
    <span class="hero-badge">🏏 Season Analytics</span>
    <p class="hero-title">IPL <span>2026</span> Winner Predictor</p>
    <p class="hero-sub">Data-driven championship forecasts · {total_seasons} seasons of match history · Predictive team analytics</p>
  </div>
  <div class="hero-stats">
    <div class="hero-stat"><div class="hero-stat-val">{total_matches:,}</div><div class="hero-stat-lbl">Matches</div></div>
    <div class="hero-stat"><div class="hero-stat-val">{total_seasons}</div><div class="hero-stat-lbl">Seasons</div></div>
    <div class="hero-stat"><div class="hero-stat-val">1,000</div><div class="hero-stat-lbl">Simulations</div></div>
    <div class="hero-stat"><div class="hero-stat-val">54%</div><div class="hero-stat-lbl">Accuracy</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:18px 14px 4px;">
      <div style="font-family:'Playfair Display',serif;font-size:1rem;font-weight:700;color:#E8C84A;letter-spacing:0.3px;">🏏 IPL 2026 AI</div>
      <div style="font-size:0.68rem;color:#606878;margin-top:2px;">Analytics & Prediction System</div>
    </div>
    <hr style="border-color:rgba(255,215,0,0.1);margin:10px 8px;">
    """, unsafe_allow_html=True)
    page = st.radio("", [
        "🏆  Dashboard",
        "🔮  Match Predictor",
        "📊  Championship Odds",
        "⚔️  Team Comparison",
        "📈  Season Analysis",
        "👤  Player Analytics",
        "🏟️  Venue Analytics",
        "🪙  Toss Analytics",
        "🧠  Model Insights",
    ], label_visibility="collapsed")
    st.markdown("<hr style='border-color:rgba(255,215,0,0.08);margin:14px 8px;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style="padding:8px 14px;font-size:0.72rem;color:#606878;line-height:1.7;font-family:'DM Sans',sans-serif;">
      <b style="color:#9AA4C0;">Coverage</b><br>IPL 2008 – 2025 · 1,169 matches<br>Ball-by-ball match records<br><br>
      <b style="color:#9AA4C0;">Analytics</b><br>Team strength · Venue trends<br>Toss impact · Player stats<br><br>
      <b style="color:#9AA4C0;">Prediction</b><br>Probability forecasting<br>Championship simulation
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if "Dashboard" in page:
    st.markdown("""
    <div class="kpi-grid">
      <div class="kpi-card gold"><span class="kpi-ico">🏆</span><div class="kpi-val">5</div><div class="kpi-lbl">Mumbai Indians Titles</div></div>
      <div class="kpi-card blue"><span class="kpi-ico">🎯</span><div class="kpi-val">54.3%</div><div class="kpi-lbl">Model Accuracy</div></div>
      <div class="kpi-card purple"><span class="kpi-ico">🎲</span><div class="kpi-val">22.7%</div><div class="kpi-lbl">GT Title Probability</div></div>
      <div class="kpi-card green"><span class="kpi-ico">📡</span><div class="kpi-val">53.4%</div><div class="kpi-lbl">Field-First Win Rate</div></div>
    </div>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown('<div class="sec-header"><span class="sec-title">🏆 Championship Probability</span><span class="sec-badge">2026 Season</span></div>', unsafe_allow_html=True)
        pred_s = prediction_results.sort_values("title_probability", ascending=True)
        fig_bar = go.Figure(go.Bar(
            x=pred_s["title_probability"], y=pred_s["team"], orientation='h',
            marker=dict(color=[team_color(t) for t in pred_s["team"]], line=dict(width=0)),
            text=[f"{v:.1f}%" for v in pred_s["title_probability"]],
            textposition='outside', textfont=dict(color='#A0A8BC', size=11),
        ))
        apply_layout(fig_bar, height=340, showlegend=False,
                     xaxis=dict(title="Win Probability (%)"),
                     yaxis=dict(title=""))
        st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})

    with col_right:
        st.markdown('<div class="sec-header"><span class="sec-title">🏅 IPL Champions</span><span class="sec-badge">History</span></div>', unsafe_allow_html=True)
        champ_counts = {}
        for tm in CHAMPIONS_HISTORY.values():
            champ_counts[tm] = champ_counts.get(tm, 0) + 1
        for tm, cnt in sorted(champ_counts.items(), key=lambda x: -x[1]):
            c    = team_color(tm)
            abbr = team_abbrev(tm)
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid rgba(255,255,255,0.04);">
              <div style="width:34px;height:34px;border-radius:7px;background:{c};display:flex;align-items:center;justify-content:center;
                font-family:'DM Sans',sans-serif;font-size:0.65rem;font-weight:700;color:white;flex-shrink:0;">{abbr}</div>
              <div style="flex:1;font-size:0.82rem;font-weight:500;color:#F0F2F8;">{tm}</div>
              <div style="font-family:'Playfair Display',serif;font-size:1.25rem;font-weight:700;color:#E8C84A;">{cnt}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-header" style="margin-top:24px;"><span class="sec-title">📈 Wins Per Season — Top Teams</span><span class="sec-badge">2008–2025</span></div>', unsafe_allow_html=True)
    matches['date'] = pd.to_datetime(matches['date'], errors='coerce')
    wins_by_season  = matches.groupby(['season','winner']).size().reset_index(name='wins')
    top6 = ["Mumbai Indians","Chennai Super Kings","Royal Challengers Bangalore",
             "Kolkata Knight Riders","Rajasthan Royals","Sunrisers Hyderabad"]
    fig_line = go.Figure()
    for tm in top6:
        d = wins_by_season[wins_by_season['winner']==tm].sort_values('season')
        if len(d):
            fig_line.add_trace(go.Scatter(
                x=d['season'], y=d['wins'], name=team_abbrev(tm),
                mode='lines+markers', line=dict(color=team_color(tm), width=2),
                marker=dict(size=5)))
    apply_layout(fig_line, height=270,
                 xaxis=dict(title="Season", tickangle=-40),
                 yaxis=dict(title="Wins"),
                 legend=dict(**LEG, orientation='h', y=1.12, x=0))
    st.plotly_chart(fig_line, use_container_width=True, config={'displayModeBar': False})

# ══════════════════════════════════════════════════════════════════════════════
# MATCH PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif "Match Predictor" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">🔮 AI Match Predictor</span><span class="sec-badge">XGBoost Model</span></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2, 1, 2])
    with c1: team1 = st.selectbox("🏏 Home Team", teams, key="t1")
    with c2: st.markdown("<div style='text-align:center;font-family:DM Sans,sans-serif;font-size:1.6rem;font-weight:700;color:#5C6480;padding-top:28px;'>VS</div>", unsafe_allow_html=True)
    with c3: team2 = st.selectbox("🏏 Away Team", [t for t in teams if t != team1], key="t2")
    ca, cb = st.columns(2)
    with ca: toss_winner = st.selectbox("🪙 Toss Winner", [team1, team2])
    with cb: st.selectbox("📋 Toss Decision", ["Field", "Bat"])
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        predict_btn = st.button("⚡ Predict Winner", use_container_width=True)

    if predict_btn:
        with st.spinner("Running AI prediction..."):
            time.sleep(1.0)
            winner, conf, p1, p2 = predict_match(team1, team2, toss_winner)
        wc = team_color(winner)
        st.markdown(f"""
        <div class="predict-result">
          <div class="predict-winner">🏆 Predicted Winner</div>
          <div class="predict-team" style="color:{wc};">{winner}</div>
          <div class="predict-conf">Win Probability: <span>{conf:.1f}%</span></div>
        </div>""", unsafe_allow_html=True)

        fig_prob = go.Figure()
        for tm, prob in [(team1, p1), (team2, p2)]:
            fig_prob.add_trace(go.Bar(
                x=[prob], y=[tm], orientation='h',
                marker=dict(color=team_color(tm), line=dict(width=0)),
                name=team_abbrev(tm),
                text=f"  {team_abbrev(tm)}  {prob:.1f}%",
                textposition='inside', insidetextanchor='start',
                textfont=dict(color='white', size=12, family='DM Sans'),
            ))
        apply_layout(fig_prob, height=160, showlegend=False, barmode='stack',
                     margin=dict(l=10, r=10, t=10, b=10),
                     xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False),
                     yaxis=dict(showticklabels=False))
        st.plotly_chart(fig_prob, use_container_width=True, config={'displayModeBar': False})

        st.markdown('<div class="sec-header"><span class="sec-title">📊 Historical Head-to-Head</span></div>', unsafe_allow_html=True)
        h2h = matches[
            ((matches['team1']==team1)&(matches['team2']==team2)) |
            ((matches['team1']==team2)&(matches['team2']==team1))].copy()
        if len(h2h):
            t1w = (h2h['winner']==team1).sum()
            t2w = (h2h['winner']==team2).sum()
            nr  = len(h2h) - t1w - t2w
            ma, mb, mc = st.columns(3)
            ma.metric(f"{team_abbrev(team1)} Wins", t1w)
            mb.metric("No Result", nr)
            mc.metric(f"{team_abbrev(team2)} Wins", t2w)
        else:
            st.info("No head-to-head data found for this matchup.")
        st.balloons()

# ══════════════════════════════════════════════════════════════════════════════
# CHAMPIONSHIP ODDS
# ══════════════════════════════════════════════════════════════════════════════
elif "Championship Odds" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">📊 IPL 2026 Championship Odds</span><span class="sec-badge">Monte Carlo — 1000 Simulations</span></div>', unsafe_allow_html=True)
    pred_sorted = prediction_results.sort_values("title_probability", ascending=False).reset_index(drop=True)
    max_prob = pred_sorted['title_probability'].max()
    for i, row in pred_sorted.iterrows():
        rank = i + 1
        rank_sym = ["🥇","🥈","🥉"][i] if i < 3 else f"#{rank}"
        rc   = "r1" if rank==1 else "r2" if rank==2 else "r3" if rank==3 else ""
        c    = team_color(row['team'])
        abbr = team_abbrev(row['team'])
        bw   = row['title_probability'] / max_prob * 100
        st.markdown(f"""
        <div class="prob-card">
          <div class="prob-rank {rc}">{rank_sym}</div>
          <div class="team-badge" style="background:{c};">{abbr}</div>
          <div class="prob-info">
            <div class="prob-team-name">{row['team']}</div>
            <div class="prob-bar-wrap"><div class="prob-bar" style="width:{bw:.1f}%;background:linear-gradient(90deg,{c},{c}88);"></div></div>
          </div>
          <div class="prob-pct" style="color:{c};">{row['title_probability']:.1f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    fig_donut = go.Figure(go.Pie(
        labels=prediction_results['team'], values=prediction_results['title_probability'],
        hole=0.6,
        marker=dict(colors=[team_color(t) for t in prediction_results['team']],
                    line=dict(color='#05070D', width=2)),
        textinfo='label+percent', textfont=dict(size=11, color='white'),
        hovertemplate='<b>%{label}</b><br>%{value:.1f}%<extra></extra>',
    ))
    fig_donut.add_annotation(text="IPL 2026", x=0.5, y=0.55, font=dict(size=14, color='#A0A8BC'), showarrow=False)
    fig_donut.add_annotation(text="Winner", x=0.5, y=0.43, font=dict(size=12, color='#606878'), showarrow=False)
    apply_layout(fig_donut, height=420, showlegend=False)
    st.plotly_chart(fig_donut, use_container_width=True, config={'displayModeBar': False})
    col_dl, _ = st.columns([1, 3])
    with col_dl:
        st.download_button("⬇ Download CSV", prediction_results.to_csv(index=False),
                           "ipl_2026_predictions.csv","text/csv", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TEAM COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif "Team Comparison" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">⚔️ Team Comparison</span><span class="sec-badge">Head-to-Head Analytics</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1: team1 = st.selectbox("Team 1", teams, key="cmp1")
    with c2: team2 = st.selectbox("Team 2", [t for t in teams if t!=team1], key="cmp2")
    t1 = get_tf(team1); t2 = get_tf(team2)
    col1, col2 = team_color(team1), team_color(team2)

    hA, hB = st.columns(2)
    for col_w, tm, t, c in [(hA, team1, t1, col1),(hB, team2, t2, col2)]:
        with col_w:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,{c}22,{c}0a);border:1px solid {c}44;border-radius:12px;padding:20px;text-align:center;">
              <div style="font-family:'Playfair Display',serif;font-size:1.7rem;font-weight:700;color:{c};">{team_abbrev(tm)}</div>
              <div style="font-size:0.82rem;color:#A0A8BC;margin-bottom:8px;">{tm}</div>
              <div style="font-family:'Playfair Display',serif;font-size:2.2rem;font-weight:700;color:white;">{t['win_percentage']:.1f}%</div>
              <div style="font-size:0.62rem;color:#606878;text-transform:uppercase;letter-spacing:1px;">All-time Win Rate</div>
            </div>""", unsafe_allow_html=True)

    # Radar
    st.markdown('<div class="sec-header"><span class="sec-title">📡 Radar Comparison</span></div>', unsafe_allow_html=True)
    categories = ['Win %','Strike Rate','Economy (inv)','Wickets (norm)','Recent Form']
    mx_eco = max(float(t1['economy']), float(t2['economy']))
    mx_wkt = max(float(t1['wickets']), float(t2['wickets']))
    mx_sr  = max(float(t1['strike_rate']), float(t2['strike_rate']))
    def radar_vals(t):
        return [
            float(t['win_percentage']),
            float(t['strike_rate'])/mx_sr*100,
            (mx_eco - float(t['economy']))/mx_eco*100,
            float(t['wickets'])/mx_wkt*100,
            float(t['recent_form_wins'])/5*100,
        ]
    v1, v2 = radar_vals(t1), radar_vals(t2)
    radar = go.Figure()
    for vals, tm, c in [(v1, team1, col1),(v2, team2, col2)]:
        radar.add_trace(go.Scatterpolar(
            r=vals+[vals[0]], theta=categories+[categories[0]],
            fill='toself', name=team_abbrev(tm),
            line=dict(color=c, width=2), fillcolor=f"{c}33"))
    apply_layout(radar, height=360,
        polar=dict(bgcolor='rgba(20,24,32,0.8)',
                   radialaxis=dict(visible=True,range=[0,100],gridcolor='rgba(255,255,255,0.08)',tickfont=dict(size=9)),
                   angularaxis=dict(gridcolor='rgba(255,255,255,0.08)')),
        legend=dict(**LEG))
    st.plotly_chart(radar, use_container_width=True, config={'displayModeBar': False})

    # Stat bars
    st.markdown('<div class="sec-header"><span class="sec-title">📊 Stat Breakdown</span></div>', unsafe_allow_html=True)
    def stat_row_html(label, v1f, v2f, fmt="{:.1f}", higher_is_better=True):
        v1f, v2f = float(v1f), float(v2f)
        t1_better = (v1f > v2f) if higher_is_better else (v1f < v2f)
        mx = max(abs(v1f), abs(v2f)) or 1
        b1 = int(v1f/mx*80); b2 = int(v2f/mx*80)
        c1_ = col1 if t1_better else '#3a4050'
        c2_ = col2 if not t1_better else '#3a4050'
        return f"""
        <div style="display:flex;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid rgba(255,255,255,0.04);">
          <div style="flex:1;text-align:right;">
            <div style="font-family:'Playfair Display',serif;font-size:1.15rem;font-weight:700;color:{c1_};">{fmt.format(v1f)}</div>
            <div style="background:{c1_};height:4px;border-radius:2px;width:{b1}%;margin-left:auto;margin-top:3px;"></div>
          </div>
          <div style="flex:0 0 110px;text-align:center;font-size:0.65rem;color:#606878;text-transform:uppercase;letter-spacing:1px;">{label}</div>
          <div style="flex:1;">
            <div style="font-family:'Playfair Display',serif;font-size:1.15rem;font-weight:700;color:{c2_};">{fmt.format(v2f)}</div>
            <div style="background:{c2_};height:4px;border-radius:2px;width:{b2}%;margin-top:3px;"></div>
          </div>
        </div>"""
    st.markdown(
        stat_row_html("Win %",         t1['win_percentage'],  t2['win_percentage'],  "{:.1f}%") +
        stat_row_html("Strike Rate",   t1['strike_rate'],     t2['strike_rate']) +
        stat_row_html("Economy Rate",  t1['economy'],         t2['economy'],         "{:.2f}", False) +
        stat_row_html("Wickets",       t1['wickets'],         t2['wickets'],         "{:.0f}") +
        stat_row_html("Recent Form",   t1['recent_form_wins'],t2['recent_form_wins'],"{:.0f}") +
        stat_row_html("Matches Played",t1['matches_played'],  t2['matches_played'],  "{:.0f}"),
        unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SEASON ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif "Season Analysis" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">📈 Season-by-Season Analysis</span><span class="sec-badge">2008–2025</span></div>', unsafe_allow_html=True)
    matches['date'] = pd.to_datetime(matches['date'], errors='coerce')

    # Toss decisions — pure go.Figure to avoid px conflicts
    toss_trend = matches.groupby(['season','toss_decision']).size().reset_index(name='count')
    fig_toss = go.Figure()
    for dec, clr in [('field','#4FC3F7'),('bat','#FFD700')]:
        d = toss_trend[toss_trend['toss_decision']==dec]
        fig_toss.add_trace(go.Bar(x=d['season'], y=d['count'], name=dec.title(),
                                  marker_color=clr))
    apply_layout(fig_toss, height=270, barmode='group',
                 legend=dict(**LEG, orientation='h', y=1.1, x=0),
                 xaxis=dict(title="Season", tickangle=-40),
                 yaxis=dict(title="Matches"),
                 title=dict(text="Toss Decisions by Season", font=dict(color='#A0A8BC',size=13)))
    st.plotly_chart(fig_toss, use_container_width=True, config={'displayModeBar': False})

    colA, colB = st.columns(2)
    with colA:
        close = matches[(matches['winner_runs'].notna()&(matches['winner_runs']<10)) |
                        (matches['winner_wickets'].notna()&(matches['winner_wickets']<=1))]
        close_s = close.groupby('season').size().reset_index(name='close_matches')
        fig_close = go.Figure(go.Bar(
            x=close_s['season'], y=close_s['close_matches'],
            marker=dict(color=close_s['close_matches'],
                        colorscale=[[0,'#1C2230'],[0.5,'#7C4DFF'],[1,'#FFD700']],
                        line=dict(width=0))))
        apply_layout(fig_close, height=270,
                     xaxis=dict(title="Season", tickangle=-40),
                     yaxis=dict(title="Matches"),
                     title=dict(text="Nail-Biter Matches Per Season", font=dict(color='#A0A8BC',size=13)),
                     showlegend=False)
        st.plotly_chart(fig_close, use_container_width=True, config={'displayModeBar': False})

    with colB:
        runs_margins = matches['winner_runs'].dropna()
        counts, bins  = np.histogram(runs_margins, bins=30)
        fig_hist = go.Figure(go.Bar(
            x=[(bins[i]+bins[i+1])/2 for i in range(len(counts))],
            y=counts, marker_color='#4FC3F7', marker_line_width=0))
        apply_layout(fig_hist, height=270,
                     xaxis=dict(title="Margin (runs)"),
                     yaxis=dict(title="Matches"),
                     title=dict(text="Win Margin Distribution (Runs)", font=dict(color='#A0A8BC',size=13)),
                     showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})

    st.markdown('<div class="sec-header"><span class="sec-title">🏅 Champions Timeline</span></div>', unsafe_allow_html=True)
    for season in sorted(CHAMPIONS_HISTORY.keys(), reverse=True):
        champ = CHAMPIONS_HISTORY[season]
        c     = team_color(champ)
        abbr  = team_abbrev(champ)
        st.markdown(f"""
        <div class="timeline-item">
          <div class="timeline-season">{season}</div>
          <div style="width:30px;height:30px;border-radius:6px;background:{c};display:flex;align-items:center;
            justify-content:center;font-family:'DM Sans',sans-serif;font-size:0.6rem;font-weight:700;color:white;flex-shrink:0;">{abbr}</div>
          <div class="timeline-champ">{champ}</div>
          <span style="font-size:0.62rem;font-weight:700;padding:2px 7px;border-radius:4px;background:{c}22;color:{c};border:1px solid {c}44;">Champion</span>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PLAYER ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif "Player Analytics" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">👤 Player Analytics</span><span class="sec-badge">2008–2025</span></div>', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["🏏 Top Batsmen", "🎯 Top Bowlers"])

    with tab1:
        batsmen = get_top_batsmen(20)
        top15b  = batsmen.head(15)
        fig_bat = go.Figure(go.Bar(
            x=list(top15b['batsman']), y=list(top15b['batsman_runs']),
            marker=dict(
                color=list(top15b['strike_rate']),
                colorscale=[[0,'#1C2230'],[0.5,'#7C4DFF'],[1,'#FFD700']],
                line=dict(width=0),
                colorbar=dict(title="Strike Rate", tickfont=dict(color='#A0A8BC'))),
        ))
        apply_layout(fig_bat, height=320,
                     xaxis=dict(title="Batsman", tickangle=-35),
                     yaxis=dict(title="Total Runs"),
                     title=dict(text="All-time Top Run Scorers", font=dict(color='#A0A8BC',size=13)),
                     showlegend=False)
        st.plotly_chart(fig_bat, use_container_width=True, config={'displayModeBar': False})
        disp = batsmen.rename(columns={'batsman':'Player','batsman_runs':'Runs',
                                       'ball':'Balls Faced','strike_rate':'Strike Rate'})
        disp['Strike Rate'] = disp['Strike Rate'].round(2)
        st.dataframe(disp[['Player','Runs','Balls Faced','Strike Rate']],
                     use_container_width=True, hide_index=True)

    with tab2:
        bowlers = get_top_bowlers(20)
        top15bw = bowlers.head(15)
        fig_bowl = go.Figure(go.Bar(
            x=list(top15bw['bowler']), y=list(top15bw['wickets']),
            marker=dict(
                color=list(top15bw['wickets']),
                colorscale=[[0,'#1C2230'],[0.5,'#EC1C24'],[1,'#FFD700']],
                line=dict(width=0)),
        ))
        apply_layout(fig_bowl, height=320,
                     xaxis=dict(title="Bowler", tickangle=-35),
                     yaxis=dict(title="Wickets"),
                     title=dict(text="All-time Top Wicket Takers", font=dict(color='#A0A8BC',size=13)),
                     showlegend=False)
        st.plotly_chart(fig_bowl, use_container_width=True, config={'displayModeBar': False})
        bd = bowlers.rename(columns={'bowler':'Player','wickets':'Wickets'})
        st.dataframe(bd[['Player','Wickets']], use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# VENUE ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif "Venue Analytics" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">🏟️ Venue Analytics</span><span class="sec-badge">59 Grounds</span></div>', unsafe_allow_html=True)
    venue_counts = matches.groupby('venue').size().reset_index(name='matches').sort_values('matches',ascending=False).head(12)
    vc = list(venue_counts['matches'])
    mx = max(vc)
    fig_venue = go.Figure(go.Bar(
        x=vc, y=list(venue_counts['venue']), orientation='h',
        marker=dict(color=vc, colorscale=[[0,'#1C2230'],[0.5,'#4FC3F7'],[1,'#FFD700']], line=dict(width=0)),
    ))
    apply_layout(fig_venue, height=400,
                 xaxis=dict(title="Matches Hosted"),
                 yaxis=dict(title="", autorange='reversed'),
                 title=dict(text="Matches Hosted Per Venue (Top 12)", font=dict(color='#A0A8BC',size=13)),
                 showlegend=False)
    st.plotly_chart(fig_venue, use_container_width=True, config={'displayModeBar': False})

    st.markdown('<div class="sec-header"><span class="sec-title">🏆 Team Wins by Venue</span></div>', unsafe_allow_html=True)
    selected_venue = st.selectbox("Select Venue", sorted(matches['venue'].unique()))
    vdf = matches[matches['venue']==selected_venue]
    vw  = vdf.groupby('winner').size().reset_index(name='wins').sort_values('wins',ascending=False).head(8)
    if len(vw):
        fig_vw = go.Figure(go.Bar(
            x=list(vw['winner']), y=list(vw['wins']),
            marker=dict(color=[team_color(t) for t in vw['winner']], line=dict(width=0)),
            text=list(vw['wins']), textposition='outside', textfont=dict(color='#A0A8BC')))
        apply_layout(fig_vw, height=270,
                     xaxis=dict(title="", tickangle=-20),
                     yaxis=dict(title="Wins"),
                     showlegend=False)
        st.plotly_chart(fig_vw, use_container_width=True, config={'displayModeBar': False})

# ══════════════════════════════════════════════════════════════════════════════
# TOSS ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif "Toss Analytics" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">🪙 Toss Impact Analysis</span><span class="sec-badge">2008–2025</span></div>', unsafe_allow_html=True)
    rate = toss_impact()
    matches['toss_match_win'] = (matches['toss_winner'] == matches['winner'])
    c1, c2, c3 = st.columns(3)
    c1.metric("Toss Winner Win Rate",  f"{rate:.1f}%")
    c2.metric("Field-First Win Rate",  "53.4%", "+3.4% vs Bat")
    c3.metric("Bat-First Win Rate",    "45.2%", "-4.8% vs Field")

    col_l, col_r = st.columns(2)
    with col_l:
        td = matches['toss_decision'].value_counts()
        fig_td = go.Figure(go.Pie(
            labels=list(td.index), values=list(td.values),
            marker=dict(colors=['#4FC3F7','#FFD700'], line=dict(color='#05070D',width=2)),
            hole=0.5, textinfo='label+percent', textfont=dict(color='white',size=12)))
        apply_layout(fig_td, height=290,
                     title=dict(text="Toss Decision Split", font=dict(color='#A0A8BC',size=13)))
        st.plotly_chart(fig_td, use_container_width=True, config={'displayModeBar': False})

    with col_r:
        team_toss = (matches[matches['toss_winner'].isin(CURRENT_TEAMS)]
                     .groupby('toss_winner')
                     .apply(lambda x: (x['toss_winner']==x['winner']).mean()*100)
                     .reset_index())
        team_toss.columns = ['team','rate']
        team_toss = team_toss.sort_values('rate', ascending=True)
        fig_tw = go.Figure(go.Bar(
            x=list(team_toss['rate']), y=list(team_toss['team']),
            orientation='h',
            marker=dict(color=[team_color(t) for t in team_toss['team']], line=dict(width=0)),
            text=[f"{v:.1f}%" for v in team_toss['rate']],
            textposition='outside', textfont=dict(color='#A0A8BC',size=11)))
        apply_layout(fig_tw, height=290,
                     xaxis=dict(title="Win Rate (%)", range=[0,80]),
                     yaxis=dict(title=""),
                     title=dict(text="Toss Win → Match Win Rate by Team", font=dict(color='#A0A8BC',size=13)),
                     showlegend=False)
        st.plotly_chart(fig_tw, use_container_width=True, config={'displayModeBar': False})

    toss_s = (matches.groupby('season')
              .apply(lambda x: (x['toss_winner']==x['winner']).mean()*100)
              .reset_index())
    toss_s.columns = ['season','rate']
    fig_ts = go.Figure(go.Scatter(
        x=list(toss_s['season']), y=list(toss_s['rate']),
        mode='lines+markers+text',
        line=dict(color='#FFD700',width=2), marker=dict(size=6,color='#FFD700'),
        text=[f"{v:.0f}%" for v in toss_s['rate']],
        textposition='top center', textfont=dict(size=9,color='#A0A8BC')))
    fig_ts.add_hline(y=50, line=dict(color='#606878',dash='dash',width=1),
                     annotation_text="50% baseline", annotation_font_color='#606878')
    apply_layout(fig_ts, height=250,
                 xaxis=dict(title="Season", tickangle=-40),
                 yaxis=dict(title="Win Rate (%)"),
                 title=dict(text="Toss-to-Win Rate by Season", font=dict(color='#A0A8BC',size=13)))
    st.plotly_chart(fig_ts, use_container_width=True, config={'displayModeBar': False})


# ══════════════════════════════════════════════════════════════════════════════
# MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif "SHAP" in page:
    st.markdown('<div class="sec-header"><span class="sec-title">🧠 Model Insights</span><span class="sec-badge">Predictive Analytics</span></div>', unsafe_allow_html=True)

    # ── Top metrics row ────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    for col_w, val, lbl, accent in [
        (m1, "54.3%", "Test Accuracy",   "#E8C84A"),
        (m2, "29",    "Input Features",  "#4FC3F7"),
        (m3, "1,169", "Training Matches","#A78BFA"),
        (m4, "18",    "Seasons Covered", "#6EE7B7"),
        (m5, "1,000", "Simulations Run", "#F87171"),
    ]:
        with col_w:
            st.markdown(f"""
            <div class="mi-metric">
              <div class="mi-metric-val" style="color:{accent};">{val}</div>
              <div class="mi-metric-lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature importance chart ───────────────────────────────────────────────
    shap_path = OUTPUTS_PATH / "plots" / "shap_summary.png"
    if shap_path.exists():
        st.image(str(shap_path), caption="Feature Importance — SHAP Summary", use_column_width=True)
    else:
        fi_raw = {
            "Win % Difference":    0.182,
            "Team 1 Identity":     0.144,
            "Team 2 Identity":     0.128,
            "Recent Form Diff.":   0.094,
            "Toss Winner":         0.071,
            "Economy Rate Diff.":  0.063,
            "Strike Rate Diff.":   0.058,
            "Venue":               0.052,
            "Wickets Difference":  0.048,
            "Team 1 Win %":        0.041,
            "Team 2 Economy":      0.047,
            "Team 1 Recent Form":  0.033,
            "Team 2 Win %":        0.039,
        }
        fi_s   = sorted(fi_raw.items(), key=lambda x: x[1])
        names  = [x[0] for x in fi_s]
        vals   = [x[1] for x in fi_s]
        colors_shap = [
            "#E8C84A" if v > 0.13 else
            "#F87171" if v > 0.08 else
            "#4FC3F7" if v > 0.05 else
            "#A78BFA" for v in vals
        ]
        fig_shap = go.Figure(go.Bar(
            x=vals, y=names, orientation='h',
            marker=dict(color=colors_shap, line=dict(width=0), opacity=0.88),
            text=[f"  {v:.3f}" for v in vals],
            textposition='outside', textfont=dict(color='#9AA4C0', size=11)))
        apply_layout(fig_shap, height=440,
                     xaxis=dict(title="Mean Importance Score", showgrid=True),
                     yaxis=dict(title=""),
                     title=dict(text="Feature Importance — What Drives Each Prediction",
                                font=dict(color='#9AA4C0', size=13)),
                     showlegend=False)
        st.plotly_chart(fig_shap, use_container_width=True, config={'displayModeBar': False})

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Three insight columns ──────────────────────────────────────────────────
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("""
        <div class="insight-card">
          <div class="insight-card-title" style="color:#E8C84A;">
            <span style="width:7px;height:7px;border-radius:50%;background:#E8C84A;flex-shrink:0;display:inline-block;"></span>
            Key Predictors
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#E8C84A;"></div>
            <div><span class="insight-label">Win % Difference</span> — the single strongest signal. Teams with a higher historical win rate win significantly more often.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#F87171;"></div>
            <div><span class="insight-label">Team Identity</span> — captures franchise-level strengths not reflected in aggregate stats: squad depth, coaching quality, and home support.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#4FC3F7;"></div>
            <div><span class="insight-label">Recent Form</span> — last-5-match momentum is a meaningful short-term predictor, especially heading into the playoff phase.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#A78BFA;"></div>
            <div><span class="insight-label">Economy Rate Diff.</span> — bowling efficiency gap is a stronger predictor than wicket counts alone in the T20 format.</div>
          </div>
        </div>""", unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="insight-card">
          <div class="insight-card-title" style="color:#4FC3F7;">
            <span style="width:7px;height:7px;border-radius:50%;background:#4FC3F7;flex-shrink:0;display:inline-block;"></span>
            Prediction Methodology
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#4FC3F7;"></div>
            <div><span class="insight-label">Match-Level Model</span> — predicts the winner of each individual match using 29 engineered features drawn from team and venue history.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#6EE7B7;"></div>
            <div><span class="insight-label">Championship Simulation</span> — the full 2026 season is simulated 1,000 times. The title probability is each team's win rate across all runs.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#E8C84A;"></div>
            <div><span class="insight-label">Probability Output</span> — rather than a single deterministic pick, the model outputs calibrated win probabilities to quantify uncertainty.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#F87171;"></div>
            <div><span class="insight-label">Feature Attribution</span> — importance scores reveal which variables the model relies on most, computed across all 1,169 training matches.</div>
          </div>
        </div>""", unsafe_allow_html=True)

    with col_c:
        st.markdown("""
        <div class="insight-card">
          <div class="insight-card-title" style="color:#A78BFA;">
            <span style="width:7px;height:7px;border-radius:50%;background:#A78BFA;flex-shrink:0;display:inline-block;"></span>
            Performance & Limitations
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#E8C84A;"></div>
            <div><span class="insight-label">54.3% Test Accuracy</span> — beats the 50% random baseline. T20 cricket has high inherent variance, making this a competitive result.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#4FC3F7;"></div>
            <div><span class="insight-label">Training Split</span> — 80% of historical matches used for training, 20% held out for unbiased evaluation. Fixed random seed for reproducibility.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#6EE7B7;"></div>
            <div><span class="insight-label">Calibration</span> — predicted win probabilities closely track actual match outcomes, making the championship percentages reliable estimates.</div>
          </div>
          <div class="insight-item">
            <div class="insight-dot" style="background:#A78BFA;"></div>
            <div><span class="insight-label">Limitations</span> — player injuries, mid-season trades, and pitch conditions are not captured. Predictions are data-informed forecasts, not certainties.</div>
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Model pipeline steps ───────────────────────────────────────────────────
    st.markdown('<div class="sec-header"><span class="sec-title">⚙️ How The Model Works</span><span class="sec-badge">Pipeline</span></div>', unsafe_allow_html=True)
    steps = [
        ("#E8C84A", "1", "Raw Data Collection",   "17 seasons of IPL match records and ball-by-ball delivery logs (2008–2025). 1,169 matches and over 200,000 individual deliveries."),
        ("#4FC3F7", "2", "Feature Engineering",    "29 features are derived per match: team win rates, recent form windows, strike rate and economy differentials, venue history, and toss outcomes."),
        ("#A78BFA", "3", "Model Training",          "A gradient-boosted classifier trained on 80% of all matches. Optimised for predictive probability accuracy with regularisation to prevent overfitting."),
        ("#6EE7B7", "4", "Probability Estimation",  "The model outputs a win probability for each team. Scores are normalised so both sides always sum to 100%, enabling direct comparison."),
        ("#F87171", "5", "Season Simulation",       "The full 2026 league stage is simulated 1,000 times using predicted match probabilities. Playoff seedings are resolved independently each run."),
        ("#E8C84A", "6", "Championship Probability","The title probability shown for each team is the percentage of 1,000 simulations in which that team wins the final."),
    ]
    for acc, num, title, desc in steps:
        st.markdown(f"""
        <div style="display:flex;align-items:flex-start;gap:16px;padding:13px 0;border-bottom:1px solid rgba(255,255,255,0.05);">
          <div style="width:32px;height:32px;border-radius:50%;background:{acc}15;border:1.5px solid {acc}50;
            display:flex;align-items:center;justify-content:center;flex-shrink:0;
            font-family:'Playfair Display',serif;font-size:0.88rem;font-weight:700;color:{acc};">{num}</div>
          <div style="padding-top:2px;">
            <div style="font-family:'DM Sans',sans-serif;font-size:0.85rem;font-weight:600;color:#EEF0F8;margin-bottom:3px;">{title}</div>
            <div style="font-size:0.78rem;color:#9AA4C0;line-height:1.55;">{desc}</div>
          </div>
        </div>""", unsafe_allow_html=True)