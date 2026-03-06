import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Educational Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    :root {
        --bg-primary:    #ffffff;
        --bg-secondary:  #f8f9fa;
        --bg-card:       #ffffff;
        --text-primary:  #1a1a2e;
        --text-muted:    #6C757D;
        --border-color:  #e0e0e0;
        --accent-blue:   #4A90E2;
        --accent-teal:   #50E3C2;
        --accent-green:  #28A745;
        --accent-red:    #FF6B6B;
        --accent-yellow: #FFC107;
        --accent-orange: #F5A623;
        --accent-purple: #6F42C1;
        --header-bg:     linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        --shadow:        0 4px 20px rgba(0,0,0,0.08);
        --shadow-hover:  0 8px 32px rgba(0,0,0,0.15);
    }
    @media (prefers-color-scheme: dark) {
        :root {
            --bg-primary:    #0e1117;
            --bg-secondary:  #1a1d27;
            --bg-card:       #1e2130;
            --text-primary:  #f0f2f6;
            --text-muted:    #a0aec0;
            --border-color:  #2d3748;
            --accent-blue:   #63b3ed;
            --accent-teal:   #4fd1c5;
            --accent-green:  #48bb78;
            --accent-red:    #fc8181;
            --accent-yellow: #f6e05e;
            --accent-orange: #f6ad55;
            --accent-purple: #b794f4;
            --header-bg:     linear-gradient(135deg, #0a0a1a 0%, #0d1020 50%, #091a33 100%);
            --shadow:        0 4px 20px rgba(0,0,0,0.4);
            --shadow-hover:  0 8px 32px rgba(0,0,0,0.6);
        }
    }
    .stApp { background-color: var(--bg-primary) !important; color: var(--text-primary) !important; }
    .block-container { background-color: var(--bg-primary) !important; }
    .main-header {
        text-align: center; padding: 2.5rem 1rem;
        background: var(--header-bg);
        border-radius: 16px; margin-bottom: 2rem;
        box-shadow: var(--shadow-hover);
    }
    .main-header h1 { color: #ffffff !important; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: var(--accent-teal) !important; margin: 0.5rem 0 0; font-size: 1rem; }
    .kpi-card {
        background: var(--bg-card);
        border-radius: 14px; padding: 1.4rem; text-align: center;
        box-shadow: var(--shadow); border-top: 4px solid var(--accent-blue);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .kpi-card:hover { transform: translateY(-4px); box-shadow: var(--shadow-hover); }
    .kpi-value { font-size: 2rem; font-weight: 800; color: var(--text-primary); }
    .kpi-label { font-size: 0.82rem; color: var(--text-muted); margin-top: 4px; font-weight: 500; }
    .alert-critical {
        background: var(--bg-card); border-left: 5px solid var(--accent-red);
        border-radius: 8px; padding: 12px 16px; margin: 8px 0; color: var(--accent-red);
    }
    .alert-warning {
        background: var(--bg-card); border-left: 5px solid var(--accent-yellow);
        border-radius: 8px; padding: 12px 16px; margin: 8px 0; color: var(--accent-yellow);
    }
    .alert-success {
        background: var(--bg-card); border-left: 5px solid var(--accent-green);
        border-radius: 8px; padding: 12px 16px; margin: 8px 0; color: var(--accent-green);
    }
    .stButton > button {
        background: linear-gradient(135deg, var(--accent-blue), var(--accent-teal)) !important;
        color: #ffffff !important; border: none !important; border-radius: 10px !important;
        padding: 12px 28px !important; font-weight: 700 !important; transition: all 0.3s !important;
    }
    .stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 6px 18px rgba(74,144,226,0.4) !important; }
    [data-testid="stSidebar"] { background-color: var(--bg-secondary) !important; border-right: 1px solid var(--border-color); }
    [data-testid="stSidebar"] * { color: var(--text-primary) !important; }
    [data-testid="stExpander"] { background-color: var(--bg-card) !important; border: 1px solid var(--border-color) !important; border-radius: 10px !important; }
    [data-testid="stMetric"] { background-color: var(--bg-card) !important; border-radius: 10px !important; padding: 12px !important; border: 1px solid var(--border-color) !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: var(--text-primary) !important; }
    .stTabs [data-baseweb="tab-list"] { background-color: var(--bg-secondary) !important; border-radius: 10px !important; gap: 4px; }
    .stTabs [data-baseweb="tab"] { background-color: transparent !important; color: var(--text-muted) !important; border-radius: 8px !important; font-weight: 600 !important; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, var(--accent-blue), var(--accent-teal)) !important; color: #ffffff !important; }
    ::-webkit-scrollbar { width: 7px; }
    ::-webkit-scrollbar-track { background: var(--bg-secondary); }
    ::-webkit-scrollbar-thumb { background: var(--accent-blue); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Session State ──────────────────────────────────────────────────────────────
for key, default in [
    ('alerts', []),
    ('prediction_history', []),
    ('policy_thresholds', {'attendance': 80, 'study_hours': 3.0, 'social_media': 4.0, 'sleep_hours': 7.0}),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Plotly template ────────────────────────────────────────────────────────────
def PT():
    try:
        theme = st.get_option("theme.base")
        return "plotly_dark" if theme == "dark" else "plotly_white"
    except:
        return "plotly_white"

# ── Helpers ────────────────────────────────────────────────────────────────────
def get_grade(score):
    if score >= 90:   return "A+", "#48BB78"
    elif score >= 80: return "A",  "#4FD1C5"
    elif score >= 70: return "B",  "#63B3ED"
    elif score >= 60: return "C",  "#F6AD55"
    elif score >= 50: return "D",  "#FC8181"
    else:             return "F",  "#FC8181"

def check_alerts(df):
    alerts = []
    avg_score = df['exam_score'].mean()
    avg_att   = df['attendance'].mean()
    avg_study = df['study_hours'].mean()
    low_pct   = (df['exam_score'] < 60).mean() * 100
    if avg_score < 65:
        alerts.append({'type': 'critical', 'icon': '🔴', 'msg': "Avg exam score critically low: {:.1f}".format(avg_score), 'rec': 'Immediate academic support needed'})
    elif avg_score < 75:
        alerts.append({'type': 'warning',  'icon': '🟡', 'msg': "Avg exam score below target: {:.1f}".format(avg_score),   'rec': 'Consider additional study resources'})
    if avg_att < 75:
        alerts.append({'type': 'critical', 'icon': '🔴', 'msg': "Avg attendance below 75%: {:.1f}%".format(avg_att),       'rec': 'Implement attendance improvement program'})
    if avg_study < 2.5:
        alerts.append({'type': 'warning',  'icon': '🟡', 'msg': "Low avg study hours: {:.1f} hrs/day".format(avg_study),   'rec': 'Encourage structured study plans'})
    if low_pct > 20:
        alerts.append({'type': 'critical', 'icon': '🔴', 'msg': "{:.1f}% students scoring below 60".format(low_pct),       'rec': 'Prioritise at-risk student interventions'})
    if not alerts:
        alerts.append({'type': 'success',  'icon': '🟢', 'msg': "All key metrics within healthy ranges",                    'rec': 'Continue current academic strategies'})
    return alerts

def render_alert(a):
    html = '<div class="alert-{}">{} <strong>{}</strong> — {}</div>'.format(
        a['type'], a['icon'], a['msg'], a['rec'])
    st.markdown(html, unsafe_allow_html=True)

def detect_bias(df):
    report = {}
    cats = [c for c in ['gender','major','part_time_job','learning_style','family_income_range'] if c in df.columns]
    for col in cats:
        vc  = df[col].value_counts(normalize=True)
        mr  = vc.max()
        gm  = df.groupby(col)['exam_score'].mean()
        std = gm.std()
        report[col] = {
            'rep_severity':   'High' if mr  > 0.7 else 'Medium' if mr  > 0.5 else 'Low',
            'dominant_group': vc.idxmax(),
            'dominant_pct':   mr * 100,
            'out_severity':   'High' if std > 10  else 'Medium' if std > 5  else 'Low',
            'score_std':      std,
        }
    return report

def render_bias_card(col, v, bias_type):
    sev_color = {'High': '#FC8181', 'Medium': '#F6AD55', 'Low': '#48BB78'}
    if bias_type == 'rep':
        sev   = v['rep_severity']
        color = sev_color[sev]
        html  = (
            '<div style="border-left:4px solid {c};padding:10px;margin:8px 0;'
            'background:var(--bg-card);border-radius:6px;border:1px solid var(--border-color);border-left:4px solid {c};">'
            '<strong style="color:var(--text-primary);">{l}</strong> — '
            '<span style="color:{c};">{s}</span><br>'
            '<span style="color:var(--text-muted);">Dominant: {d} ({p:.1f}%)</span></div>'
        ).format(c=color, l=col.replace('_',' ').title(), s=sev, d=v['dominant_group'], p=v['dominant_pct'])
    else:
        sev   = v['out_severity']
        color = sev_color[sev]
        html  = (
            '<div style="border-left:4px solid {c};padding:10px;margin:8px 0;'
            'background:var(--bg-card);border-radius:6px;border:1px solid var(--border-color);border-left:4px solid {c};">'
            '<strong style="color:var(--text-primary);">{l}</strong> — '
            '<span style="color:{c};">{s}</span><br>'
            '<span style="color:var(--text-muted);">Score std: {st:.2f} pts</span></div>'
        ).format(c=color, l=col.replace('_',' ').title(), s=sev, st=v['score_std'])
    st.markdown(html, unsafe_allow_html=True)

def info_card(title, rows, border_color="#48BB78"):
    inner = ''.join([
        '<p style="color:var(--text-primary);margin:6px 0;">{}</p>'.format(r)
        for r in rows
    ])
    html = (
        '<div style="background:var(--bg-card);border:2px solid {bc};'
        'border-radius:14px;padding:20px;">'
        '<h4 style="color:var(--text-primary);margin:0 0 12px 0;">{t}</h4>'
        '{i}</div>'
    ).format(bc=border_color, t=title, i=inner)
    st.markdown(html, unsafe_allow_html=True)

def predict_card(score, grade, color):
    html = (
        '<div style="background:var(--bg-card);border:2px solid {c};'
        'border-radius:14px;padding:24px;text-align:center;margin:16px 0;">'
        '<h2 style="color:{c};margin:0;">Predicted Score</h2>'
        '<h1 style="color:{c};font-size:4rem;margin:10px 0;">{s:.1f}'
        '<span style="font-size:1.5rem;">/100</span></h1>'
        '<h3 style="color:{c};margin:0;">Grade: {g}</h3>'
        '</div>'
    ).format(c=color, s=score, g=grade)
    st.markdown(html, unsafe_allow_html=True)

# ── ML Model ───────────────────────────────────────────────────────────────────
@st.cache_resource
def build_model(_df):
    df = _df.copy()
    cat_cols = [c for c in ['gender','major','part_time_job','diet_quality','study_environment',
                             'internet_quality','learning_style','family_income_range',
                             'parental_support_level','motivation_level','parental_education_level',
                             'extracurricular_participation','access_to_tutoring','dropout_risk'] if c in df.columns]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    df['study_sleep']   = df['study_hours'] * df['sleep_hours']
    df['study_att']     = df['study_hours'] * df['attendance'] / 100
    df['high_study']    = (df['study_hours'] > df['study_hours'].quantile(0.75)).astype(int)
    df['optimal_sleep'] = ((df['sleep_hours'] >= 7) & (df['sleep_hours'] <= 9)).astype(int)
    df['high_att']      = (df['attendance'] > 90).astype(int)
    df['zero_study']    = (df['study_hours'] == 0).astype(int)
    df['low_att']       = (df['attendance'] < 60).astype(int)
    if 'netflix_hours' in df.columns:
        df['total_screen'] = df.get('social_media_hours', 0) + df['netflix_hours']
    if 'previous_gpa' in df.columns:
        df['high_gpa']    = (df['previous_gpa'] >= 3.5).astype(int)
    if 'stress_level' in df.columns:
        df['high_stress'] = (df['stress_level'] >= 7).astype(int)
    if 'mental_health_rating' in df.columns:
        df['good_mental'] = (df['mental_health_rating'] >= 7).astype(int)

    base_feats = ['study_hours','sleep_hours','attendance','social_media_hours',
                  'study_sleep','study_att','high_study','optimal_sleep','high_att','zero_study','low_att']
    enc_feats  = [c + '_enc' for c in cat_cols]
    num_extras = [c for c in ['age','netflix_hours','exercise_frequency','previous_gpa',
                               'stress_level','mental_health_rating','exam_anxiety_score',
                               'time_management_score','screen_time','social_activity',
                               'total_screen','high_gpa','high_stress','good_mental'] if c in df.columns]
    feat_cols  = [f for f in base_feats + enc_feats + num_extras if f in df.columns]

    X = df[feat_cols].fillna(0)
    y = df['exam_score']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    models = {
        'Random Forest':     RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
        'Linear Regression': LinearRegression()
    }
    best_model, best_score, best_name = None, -np.inf, ""
    results = {}
    for name, m in models.items():
        Xtr_u = X_tr_s if name == 'Linear Regression' else X_tr
        Xte_u = X_te_s if name == 'Linear Regression' else X_te
        m.fit(Xtr_u, y_tr)
        yp = m.predict(Xte_u)
        r2 = r2_score(y_te, yp)
        results[name] = {
            'model': m, 'r2': r2,
            'mae':   mean_absolute_error(y_te, yp),
            'rmse':  np.sqrt(mean_squared_error(y_te, yp)),
        }
        if r2 > best_score:
            best_score, best_model, best_name = r2, m, name

    rf_imp = results['Random Forest']['model'].feature_importances_
    importance_df = pd.DataFrame({'Feature': feat_cols, 'Importance': rf_imp}).sort_values('Importance', ascending=False).head(15)

    return {
        'results': results, 'best_model': best_model, 'best_name': best_name,
        'feat_cols': feat_cols, 'encoders': encoders, 'scaler': scaler,
        'X_test': X_te, 'y_test': y_te, 'importance_df': importance_df, 'cat_cols': cat_cols
    }

def predict_score(mi, row):
    df_r = pd.DataFrame([row])
    for col, le in mi['encoders'].items():
        if col in df_r.columns:
            try:    df_r[col + '_enc'] = le.transform(df_r[col].astype(str))
            except: df_r[col + '_enc'] = 0
    sh = row.get('study_hours', 0)
    sl = row.get('sleep_hours', 7)
    at = row.get('attendance', 75)
    sm = row.get('social_media_hours', 2)
    nf = row.get('netflix_hours', 1)
    df_r['study_sleep']   = sh * sl
    df_r['study_att']     = sh * at / 100
    df_r['high_study']    = 1 if sh > 6        else 0
    df_r['optimal_sleep'] = 1 if 7 <= sl <= 9  else 0
    df_r['high_att']      = 1 if at > 90       else 0
    df_r['zero_study']    = 1 if sh == 0       else 0
    df_r['low_att']       = 1 if at < 60       else 0
    df_r['total_screen']  = sm + nf
    df_r['high_gpa']      = 1 if row.get('previous_gpa', 3.5)       >= 3.5 else 0
    df_r['high_stress']   = 1 if row.get('stress_level', 5)         >= 7   else 0
    df_r['good_mental']   = 1 if row.get('mental_health_rating', 7) >= 7   else 0
    X = df_r.reindex(columns=mi['feat_cols'], fill_value=0)
    if mi['best_name'] == 'Linear Regression':
        X = mi['scaler'].transform(X)
    pred = mi['best_model'].predict(X)[0]
    if sh == 0: pred = min(pred, 40)
    if at < 50: pred *= 0.75
    return float(np.clip(pred, 0, 100))

# ── Sample Data ────────────────────────────────────────────────────────────────
@st.cache_data
def generate_sample(n=1000):
    np.random.seed(42)
    majors  = ['Computer Science','Mathematics','Physics','Chemistry','Biology',
               'Engineering','Psychology','Literature','Economics','Art']
    genders = ['Male','Female','Other']
    data = []
    for i in range(n):
        sh  = max(0, np.random.gamma(2, 2))
        sl  = float(np.clip(np.random.normal(7, 1.2), 4, 12))
        att = float(np.clip(np.random.beta(8, 2) * 100, 30, 100))
        sm  = float(np.clip(np.random.gamma(1.5, 1.5), 0, 10))
        nf  = float(np.clip(np.random.gamma(1, 1), 0, 6))
        gpa = float(np.clip(np.random.normal(3.3, 0.5), 1, 4))
        score = float(np.clip(
            50 + min(25, sh*3.5) + max(0, 15 - abs(sl-7.5)*2) +
            (att-50)*0.3 - min(15, sm*2) - min(8, nf*1.5) +
            (gpa-2)*5 + np.random.normal(0, 3), 20, 100))
        data.append({
            'student_id': 100000+i, 'age': int(np.random.randint(16, 29)),
            'gender': np.random.choice(genders), 'major': np.random.choice(majors),
            'study_hours': round(sh, 1), 'social_media_hours': round(sm, 1),
            'netflix_hours': round(nf, 1),
            'part_time_job': np.random.choice(['Yes','No'], p=[0.4, 0.6]),
            'attendance': round(att, 1), 'sleep_hours': round(sl, 1),
            'diet_quality': np.random.choice(['Poor','Fair','Good']),
            'exercise_frequency': int(np.random.randint(0, 8)),
            'parental_education_level': np.random.choice(['High School','Some College','Bachelor','Master','PhD']),
            'internet_quality': np.random.choice(['Low','Medium','High']),
            'mental_health_rating': round(float(np.clip(np.random.normal(6, 2), 1, 10)), 1),
            'extracurricular_participation': np.random.choice(['Yes','No']),
            'previous_gpa': round(gpa, 2), 'semester': int(np.random.randint(1, 9)),
            'stress_level': round(float(np.clip(np.random.normal(5, 2), 1, 10)), 1),
            'dropout_risk': np.random.choice(['Yes','No'], p=[0.1, 0.9]),
            'social_activity': int(np.random.randint(0, 6)),
            'screen_time': round(sm + nf, 1),
            'study_environment': np.random.choice(['Quiet Room','Library','Dorm','Cafe','Co-Learning Group']),
            'access_to_tutoring': np.random.choice(['Yes','No']),
            'family_income_range': np.random.choice(['Low','Medium','High']),
            'parental_support_level': np.random.choice(['Low','Medium','High']),
            'motivation_level': int(np.random.randint(1, 11)),
            'exam_anxiety_score': int(np.random.randint(1, 11)),
            'learning_style': np.random.choice(['Visual','Auditory','Reading','Kinesthetic']),
            'time_management_score': round(float(np.clip(np.random.normal(5, 2), 1, 10)), 1),
            'exam_score': round(score, 1)
        })
    return pd.DataFrame(data)

# ── HEADER ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📊 Educational Performance Analytics</h1>
    <p>AI-Driven Insights · 31-Feature Analysis · Smart Alerts · Policy Simulator</p>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Controls")
    st.markdown("---")
    st.subheader("📂 Data Source")
    uploaded_file = st.file_uploader("Upload Dataset (CSV / Excel / JSON)", type=['csv','xlsx','json'])
    use_sample = st.button("▶ Use Built-in Sample Data", use_container_width=True)
    if use_sample:
        st.session_state['use_sample'] = True
    st.markdown("---")
    st.subheader("🎨 Options")
    chart_points = st.slider("Max scatter points", 200, 2000, 800, 100)
    st.markdown("---")
    st.caption("Educational Analytics v2.1  |  31 Features")

# ── LOAD DATA ──────────────────────────────────────────────────────────────────
df = None
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):    df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.json'): df = pd.read_json(uploaded_file)
        else:                                      df = pd.read_excel(uploaded_file)
        st.success("Loaded {:,} records · {} columns".format(len(df), df.shape[1]))
    except Exception as e:
        st.error("Error: {}".format(e))
elif st.session_state.get('use_sample', False):
    df = generate_sample(1000)
    st.info("Using built-in sample dataset (1,000 students)")

if df is None:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;background:var(--bg-secondary);border-radius:16px;margin-top:2rem;">
        <h2 style="color:var(--text-primary);">👋 Welcome to Educational Performance Analytics</h2>
        <p style="color:var(--text-muted);font-size:1.1rem;">
            Upload <strong>enhanced_student_habits_performance_dataset.csv</strong><br>
            or click <strong>Use Built-in Sample Data</strong> from the sidebar.
        </p>
    </div>""", unsafe_allow_html=True)
    st.stop()

required = ['exam_score','study_hours','sleep_hours','attendance','social_media_hours','gender','major','part_time_job']
missing  = [c for c in required if c not in df.columns]
if missing:
    st.error("Missing required columns: {}".format(missing))
    st.stop()

# ── TABS ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📋 Overview", "📈 Explorer", "🔬 Deep Analysis",
    "🧠 Wellbeing & Socio", "🏛️ Policy Sim", "🤖 ML Models", "🎯 Predict"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    alerts = check_alerts(df)
    st.subheader("🔔 Smart Alerts")
    for a in alerts:
        render_alert(a)

    st.markdown("---")
    st.subheader("📌 Key Performance Indicators")
    avg_score = df['exam_score'].mean()
    avg_att   = df['attendance'].mean()
    avg_study = df['study_hours'].mean()
    pass_rate = (df['exam_score'] >= 60).mean() * 100
    high_perf = int((df['exam_score'] >= 80).sum())
    at_risk   = int((df['exam_score'] <  60).sum())

    cols = st.columns(6)
    kpis = [
        ("{:.1f}".format(avg_score),  "Avg Score",           "var(--accent-blue)"),
        ("{:.1f}%".format(avg_att),   "Avg Attendance",      "var(--accent-teal)"),
        ("{:.1f}h".format(avg_study), "Avg Study Hrs",       "var(--accent-orange)"),
        (str(high_perf),              "High Performers ≥80", "var(--accent-green)"),
        (str(at_risk),                "At-Risk <60",         "var(--accent-red)"),
        ("{:.1f}%".format(pass_rate), "Pass Rate ≥60",       "var(--accent-purple)"),
    ]
    for col, (val, label, color) in zip(cols, kpis):
        with col:
            html = (
                '<div class="kpi-card" style="border-top-color:{};">'
                '<div class="kpi-value" style="color:{};">{}</div>'
                '<div class="kpi-label">{}</div></div>'
            ).format(color, color, val, label)
            st.markdown(html, unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📊 Score Distribution")
        fig = px.histogram(df, x='exam_score', nbins=30,
                           color_discrete_sequence=['#63B3ED'], template=PT())
        fig.add_vline(x=avg_score, line_dash="dash", line_color="#FC8181",
                      annotation_text="Mean: {:.1f}".format(avg_score))
        fig.update_layout(height=340, margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("🎓 Grade Distribution")
        bins     = [0, 50, 60, 70, 80, 90, 100]
        labels_g = ['F','D','C','B','A','A+']
        df['grade'] = pd.cut(df['exam_score'], bins=bins, labels=labels_g)
        gc = df['grade'].value_counts().sort_index()
        fig2 = px.pie(values=gc.values, names=gc.index, hole=0.4,
                      color_discrete_sequence=px.colors.sequential.Viridis, template=PT())
        fig2.update_layout(height=340, margin=dict(t=20, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    if 'previous_gpa' in df.columns:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("📚 GPA vs Exam Score")
            fig3 = px.scatter(df.sample(min(500, len(df)), random_state=42),
                              x='previous_gpa', y='exam_score', color='exam_score',
                              color_continuous_scale='Viridis', opacity=0.6, template=PT())
            fig3.update_layout(height=320, margin=dict(t=20, b=10))
            st.plotly_chart(fig3, use_container_width=True)
        with c2:
            if 'semester' in df.columns:
                st.subheader("📅 Semester Trend")
                sem = df.groupby('semester')['exam_score'].mean().reset_index()
                fig4 = px.line(sem, x='semester', y='exam_score', markers=True,
                               template=PT(), color_discrete_sequence=['#63B3ED'])
                fig4.update_layout(height=320, margin=dict(t=20, b=10))
                st.plotly_chart(fig4, use_container_width=True)

    with st.expander("🗃️ Raw Dataset Preview"):
        st.dataframe(df.drop(columns=['grade'], errors='ignore').head(200), use_container_width=True)
        csv = df.to_csv(index=False).encode()
        st.download_button("⬇️ Download Full Dataset", csv, "student_data.csv", "text/csv")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🔍 Interactive Data Explorer")
    with st.expander("⚙️ Filters", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:  att_r    = st.slider("Attendance (%)",   float(df['attendance'].min()),         float(df['attendance'].max()),         (float(df['attendance'].min()),         float(df['attendance'].max())),         1.0, key='fa')
        with c2:  study_r  = st.slider("Study Hours",      float(df['study_hours'].min()),        float(df['study_hours'].max()),        (float(df['study_hours'].min()),        float(df['study_hours'].max())),        0.1, key='fs')
        with c3:  social_r = st.slider("Social Media",     float(df['social_media_hours'].min()), float(df['social_media_hours'].max()), (float(df['social_media_hours'].min()), float(df['social_media_hours'].max())), 0.1, key='fsm')
        with c4:  sleep_r  = st.slider("Sleep Hours",      float(df['sleep_hours'].min()),        float(df['sleep_hours'].max()),        (float(df['sleep_hours'].min()),        float(df['sleep_hours'].max())),        0.1, key='fsl')
        c1, c2, c3 = st.columns(3)
        with c1: sel_g = st.multiselect("Gender",        df['gender'].unique(),              default=list(df['gender'].unique()),        key='fg')
        with c2: sel_m = st.multiselect("Major",         sorted(df['major'].unique()),       default=list(df['major'].unique()),         key='fm')
        with c3: sel_j = st.multiselect("Part-time Job", df['part_time_job'].unique(),       default=list(df['part_time_job'].unique()), key='fj')

    fdf = df[
        df['attendance'].between(*att_r) & df['study_hours'].between(*study_r) &
        df['social_media_hours'].between(*social_r) & df['sleep_hours'].between(*sleep_r) &
        df['gender'].isin(sel_g) & df['major'].isin(sel_m) & df['part_time_job'].isin(sel_j)
    ]
    st.info("Showing {:,} of {:,} students".format(len(fdf), len(df)))

    num_cols  = [c for c in ['study_hours','sleep_hours','attendance','social_media_hours',
                              'netflix_hours','exercise_frequency','previous_gpa','stress_level',
                              'mental_health_rating','time_management_score','screen_time'] if c in df.columns]
    cat_color = [c for c in ['exam_score','gender','major','part_time_job','learning_style','diet_quality','family_income_range'] if c in df.columns]
    c1, c2, c3 = st.columns(3)
    with c1: xv = st.selectbox("X-axis",   num_cols,                key='xv')
    with c2: yv = st.selectbox("Y-axis",   ['exam_score']+num_cols, key='yv')
    with c3: cv = st.selectbox("Color by", cat_color,               key='cv')

    plot_df = fdf.sample(min(chart_points, len(fdf)), random_state=42)
    fig = px.scatter(plot_df, x=xv, y=yv, color=cv, opacity=0.7,
                     hover_data=[c for c in ['student_id','gender','major','exam_score','previous_gpa'] if c in plot_df.columns],
                     color_continuous_scale='Viridis' if cv == 'exam_score' else None,
                     labels={col: col.replace('_',' ').title() for col in plot_df.columns},
                     template=PT())
    fig.update_layout(height=480)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔗 Pair Plot")
    pair_cols = [c for c in ['study_hours','sleep_hours','attendance','social_media_hours','exam_score','previous_gpa'] if c in fdf.columns]
    pfig = px.scatter_matrix(fdf[pair_cols].sample(min(400, len(fdf)), random_state=42),
                              dimensions=pair_cols, color='exam_score',
                              color_continuous_scale='Viridis', template=PT())
    pfig.update_traces(diagonal_visible=True, marker=dict(size=3, opacity=0.5))
    pfig.update_layout(height=700)
    st.plotly_chart(pfig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DEEP ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📊 Group Performance Analysis")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(df, x='gender', y='exam_score', color='gender', template=PT(),
                     title="Score by Gender", color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        ma = df.groupby('major')['exam_score'].mean().sort_values(ascending=True).reset_index()
        fig2 = px.bar(ma, x='exam_score', y='major', orientation='h', color='exam_score',
                      color_continuous_scale='Blues', template=PT(), title="Avg Score by Major")
        fig2.update_layout(height=340)
        st.plotly_chart(fig2, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig3 = px.box(df, x='part_time_job', y='exam_score', color='part_time_job',
                      template=PT(), title="Part-time Job Impact",
                      color_discrete_map={'Yes':'#FC8181','No':'#48BB78'})
        fig3.update_layout(height=320)
        st.plotly_chart(fig3, use_container_width=True)
    with c2:
        corr_cols = [c for c in ['study_hours','sleep_hours','attendance','social_media_hours',
                                  'netflix_hours','previous_gpa','mental_health_rating',
                                  'stress_level','exercise_frequency','time_management_score','exam_score'] if c in df.columns]
        corr = df[corr_cols].corr()
        hfig = px.imshow(corr, text_auto=".2f", color_continuous_scale='RdBu_r',
                         template=PT(), aspect='auto', title="Correlation Heatmap")
        hfig.update_layout(height=320)
        st.plotly_chart(hfig, use_container_width=True)

    extra_cats = [c for c in ['learning_style','study_environment','diet_quality','family_income_range'] if c in df.columns]
    if extra_cats:
        st.markdown("---")
        st.subheader("🎯 Extended Group Analysis")
        sel_cat = st.selectbox("Analyse by:", extra_cats, key='ext_cat')
        c1, c2 = st.columns(2)
        with c1:
            fig5 = px.box(df, x=sel_cat, y='exam_score', color=sel_cat, template=PT(),
                          title="Score by {}".format(sel_cat.replace('_',' ').title()))
            fig5.update_layout(height=350)
            st.plotly_chart(fig5, use_container_width=True)
        with c2:
            avg_g = df.groupby(sel_cat)['exam_score'].mean().sort_values(ascending=False).reset_index()
            fig6  = px.bar(avg_g, x=sel_cat, y='exam_score', color='exam_score',
                           color_continuous_scale='Viridis', template=PT(),
                           title="Avg Score by {}".format(sel_cat.replace('_',' ').title()))
            fig6.update_layout(height=350)
            st.plotly_chart(fig6, use_container_width=True)

    st.markdown("---")
    st.subheader("🔎 Bias Detection")
    bias = detect_bias(df)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Representation Bias**")
        for col, v in bias.items():
            render_bias_card(col, v, 'rep')
    with c2:
        st.markdown("**Outcome Bias**")
        for col, v in bias.items():
            render_bias_card(col, v, 'out')

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — WELLBEING & SOCIOECONOMIC
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🧠 Mental Health & Wellbeing")
    mh_available = [c for c in ['stress_level','mental_health_rating','diet_quality','exercise_frequency'] if c in df.columns]
    if len(mh_available) >= 1:
        c1, c2 = st.columns(2)
        with c1:
            if 'stress_level' in df.columns:
                fig = px.scatter(df.sample(min(500, len(df)), random_state=42),
                                 x='stress_level', y='exam_score', color='exam_score',
                                 color_continuous_scale='RdYlGn', opacity=0.6,
                                 template=PT(), title="Stress Level vs Exam Score")
                fig.update_layout(height=340)
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            if 'mental_health_rating' in df.columns:
                fig2 = px.scatter(df.sample(min(500, len(df)), random_state=42),
                                  x='mental_health_rating', y='exam_score', color='exam_score',
                                  color_continuous_scale='Viridis', opacity=0.6,
                                  template=PT(), title="Mental Health vs Exam Score")
                fig2.update_layout(height=340)
                st.plotly_chart(fig2, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            if 'diet_quality' in df.columns:
                fig3 = px.box(df, x='diet_quality', y='exam_score', color='diet_quality',
                              template=PT(), title="Diet Quality vs Score",
                              category_orders={'diet_quality': ['Poor','Fair','Good']},
                              color_discrete_map={'Poor':'#FC8181','Fair':'#F6AD55','Good':'#48BB78'})
                fig3.update_layout(height=340)
                st.plotly_chart(fig3, use_container_width=True)
        with c2:
            if 'exercise_frequency' in df.columns:
                ex = df.groupby('exercise_frequency')['exam_score'].mean().reset_index()
                fig4 = px.bar(ex, x='exercise_frequency', y='exam_score', color='exam_score',
                              color_continuous_scale='Greens', template=PT(),
                              title="Exercise Frequency vs Avg Score")
                fig4.update_layout(height=340)
                st.plotly_chart(fig4, use_container_width=True)
    else:
        st.info("Wellbeing columns not found in this dataset.")

    st.markdown("---")
    st.subheader("💰 Socioeconomic Factors")
    soc_cols = [c for c in ['family_income_range','parental_education_level','parental_support_level','access_to_tutoring'] if c in df.columns]
    if soc_cols:
        sel_s = st.selectbox("Socioeconomic factor:", soc_cols, key='soc_sel')
        c1, c2 = st.columns(2)
        with c1:
            fig5 = px.box(df, x=sel_s, y='exam_score', color=sel_s, template=PT(),
                          title="{} vs Score".format(sel_s.replace('_',' ').title()))
            fig5.update_layout(height=340)
            st.plotly_chart(fig5, use_container_width=True)
        with c2:
            dist = df.groupby(sel_s)['exam_score'].mean().sort_values(ascending=False).reset_index()
            fig6  = px.bar(dist, x=sel_s, y='exam_score', color='exam_score',
                           color_continuous_scale='Oranges', template=PT(),
                           title="Avg Score by {}".format(sel_s.replace('_',' ').title()))
            fig6.update_layout(height=340)
            st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Socioeconomic columns not found in this dataset.")

    if 'dropout_risk' in df.columns:
        st.markdown("---")
        st.subheader("⚠️ Dropout Risk")
        c1, c2 = st.columns(2)
        with c1:
            dr = df['dropout_risk'].value_counts()
            fig7 = px.pie(values=dr.values, names=dr.index, hole=0.4,
                          title="Dropout Risk Distribution",
                          color_discrete_map={'Yes':'#FC8181','No':'#48BB78'}, template=PT())
            fig7.update_layout(height=320)
            st.plotly_chart(fig7, use_container_width=True)
        with c2:
            fig8 = px.box(df, x='dropout_risk', y='exam_score', color='dropout_risk',
                          template=PT(), title="Score by Dropout Risk",
                          color_discrete_map={'Yes':'#FC8181','No':'#48BB78'})
            fig8.update_layout(height=320)
            st.plotly_chart(fig8, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — POLICY SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🏛️ Policy Impact Simulator")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Set Policy Thresholds**")
        p_att    = st.slider("Min Attendance (%)",       40,  100, st.session_state['policy_thresholds']['attendance'],   5,   key='p_att')
        p_study  = st.slider("Min Study Hours/day",      0.0, 8.0, st.session_state['policy_thresholds']['study_hours'],  0.5, key='p_study')
        p_social = st.slider("Max Social Media Hrs/day", 1.0, 8.0, st.session_state['policy_thresholds']['social_media'], 0.5, key='p_social')
        p_sleep  = st.slider("Min Sleep Hours/night",    5.0, 9.0, st.session_state['policy_thresholds']['sleep_hours'],  0.5, key='p_sleep')
        p_netflix = None
        if 'netflix_hours' in df.columns:
            p_netflix = st.slider("Max Netflix Hrs/day", 0.0, 6.0, 2.0, 0.5, key='p_nf')

    mask = ((df['attendance'] >= p_att) & (df['study_hours'] >= p_study) &
            (df['social_media_hours'] <= p_social) & (df['sleep_hours'] >= p_sleep))
    if p_netflix is not None and 'netflix_hours' in df.columns:
        mask = mask & (df['netflix_hours'] <= p_netflix)
    pol_df = df[mask]

    with c2:
        st.markdown("**Predicted Impact**")
        if len(pol_df) > 0:
            improvement = pol_df['exam_score'].mean() - df['exam_score'].mean()
            retention   = len(pol_df) / len(df) * 100
            imp_color   = "#48BB78" if improvement >= 0 else "#FC8181"
            ret_color   = "#48BB78" if retention > 70   else "#F6AD55"
            info_card(
                "📋 Policy Summary",
                [
                    '📈 Score change: <strong style="color:{};">{:+.2f} pts</strong>'.format(imp_color, improvement),
                    '👥 Students retained: <strong style="color:{};">{:.1f}% ({:,} of {:,})</strong>'.format(ret_color, retention, len(pol_df), len(df)),
                    '⚠️ Affected: <strong style="color:#FC8181;">{:,}</strong> students need habit changes'.format(len(df)-len(pol_df)),
                ],
                border_color="#48BB78"
            )
        else:
            st.error("No students meet all criteria — thresholds too strict!")

    if len(pol_df) > 0:
        st.markdown("---")
        st.subheader("Before vs After Policy")
        c1, c2 = st.columns(2)
        metrics = [
            ("Avg Score",           "{:.1f}".format(df['exam_score'].mean()),    "{:.1f}".format(pol_df['exam_score'].mean())),
            ("High Performers ≥80", str(int((df['exam_score'] >= 80).sum())),     str(int((pol_df['exam_score'] >= 80).sum()))),
            ("At-Risk <60",         str(int((df['exam_score'] < 60).sum())),       str(int((pol_df['exam_score'] < 60).sum()))),
            ("Avg Attendance",      "{:.1f}%".format(df['attendance'].mean()),    "{:.1f}%".format(pol_df['attendance'].mean())),
        ]
        with c1:
            st.markdown("**Before Policy**")
            for m, b, _ in metrics:
                st.metric(m, b)
        with c2:
            st.markdown("**After Policy**")
            for m, b, a in metrics:
                try:    delta = round(float(a.replace('%','')) - float(b.replace('%','')), 2)
                except: delta = None
                st.metric(m, a, delta=delta)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — ML MODELS
# ═══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.subheader("🤖 ML Model Training & Evaluation")
    with st.spinner("Training models on all features... (cached after first run)"):
        mi = build_model(df)

    comp = pd.DataFrame([
        {'Model': n, 'R² Score': round(r['r2'], 4), 'MAE': round(r['mae'], 3), 'RMSE': round(r['rmse'], 3)}
        for n, r in mi['results'].items()
    ])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Model Comparison**")
        st.dataframe(comp, use_container_width=True)
        st.success("Best: {} — R² = {:.4f}".format(mi['best_name'], mi['results'][mi['best_name']]['r2']))
    with c2:
        fig = px.bar(comp, x='Model', y='R² Score', color='R² Score',
                     color_continuous_scale='Viridis', template=PT(), title='R² by Model')
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📈 Actual vs Predicted")
        bm    = mi['best_model']
        Xte   = mi['X_test']
        yte   = mi['y_test']
        Xte_u = mi['scaler'].transform(Xte) if mi['best_name'] == 'Linear Regression' else Xte
        yp    = bm.predict(Xte_u)
        pdf   = pd.DataFrame({'Actual': yte.values, 'Predicted': yp})
        sf    = px.scatter(pdf, x='Actual', y='Predicted', opacity=0.4,
                           template=PT(), color_discrete_sequence=['#63B3ED'],
                           title="Actual vs Predicted ({})".format(mi['best_name']))
        z  = np.polyfit(pdf['Actual'], pdf['Predicted'], 1)
        xl = np.linspace(pdf['Actual'].min(), pdf['Actual'].max(), 100)
        sf.add_trace(go.Scatter(x=xl, y=np.poly1d(z)(xl), mode='lines',
                                 name='Trend', line=dict(color='#4FD1C5', width=2)))
        sf.add_shape(type='line',
                     x0=float(pdf['Actual'].min()), y0=float(pdf['Actual'].min()),
                     x1=float(pdf['Actual'].max()), y1=float(pdf['Actual'].max()),
                     line=dict(color='#FC8181', dash='dash'))
        sf.update_layout(height=380)
        st.plotly_chart(sf, use_container_width=True)
    with c2:
        st.subheader("🏅 Top Feature Importances")
        imp_df = mi['importance_df']
        fi = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                    color='Importance', color_continuous_scale='Viridis',
                    template=PT(), title='Top 15 Features (Random Forest)')
        fi.update_layout(height=380, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fi, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
with tab7:
    st.subheader("🎯 Student Score Predictor")
    if 'mi' not in dir():
        with st.spinner("Loading model..."):
            mi = build_model(df)

    c1, c2 = st.columns([1, 1])
    row = {}
    with c1:
        st.markdown("**📋 Core Details**")
        row['study_hours']        = st.slider("📚 Study Hours/day",      0.0, 15.0, 4.0,  0.1, key='ps')
        row['sleep_hours']        = st.slider("😴 Sleep Hours/night",    4.0, 12.0, 7.0,  0.1, key='psl')
        row['attendance']         = st.slider("🏫 Attendance (%)",       0.0,100.0, 85.0, 1.0, key='pa')
        row['social_media_hours'] = st.slider("📱 Social Media Hrs/day", 0.0, 10.0, 3.0,  0.1, key='psm')
        if 'netflix_hours' in df.columns:
            row['netflix_hours']  = st.slider("🎬 Netflix Hrs/day",      0.0,  6.0, 1.0,  0.1, key='pnf')
        row['gender']        = st.selectbox("⚧ Gender",        df['gender'].unique(),        key='pg')
        row['major']         = st.selectbox("🎓 Major",         sorted(df['major'].unique()), key='pm')
        row['part_time_job'] = st.selectbox("💼 Part-time Job", df['part_time_job'].unique(), key='pj')

        st.markdown("**🧠 Wellbeing**")
        if 'stress_level' in df.columns:
            row['stress_level']          = st.slider("😰 Stress Level (1-10)",    1.0,10.0,5.0,0.5,key='pst')
        if 'mental_health_rating' in df.columns:
            row['mental_health_rating']  = st.slider("🧘 Mental Health (1-10)",   1.0,10.0,7.0,0.5,key='pmh')
        if 'exam_anxiety_score' in df.columns:
            row['exam_anxiety_score']    = st.slider("😬 Exam Anxiety (1-10)",    1.0,10.0,5.0,0.5,key='pea')
        if 'previous_gpa' in df.columns:
            row['previous_gpa']          = st.slider("📝 Previous GPA",           1.0, 4.0,3.2,0.01,key='pgpa')
        if 'time_management_score' in df.columns:
            row['time_management_score'] = st.slider("⏰ Time Management (1-10)", 1.0,10.0,6.0,0.5,key='ptm')
        if 'exercise_frequency' in df.columns:
            row['exercise_frequency']    = st.slider("🏃 Exercise (days/week)",   0,  7,  3,  1,   key='pex')

        st.markdown("**🌍 Background**")
        if 'learning_style' in df.columns:
            row['learning_style']         = st.selectbox("📖 Learning Style",      df['learning_style'].unique(),         key='pls')
        if 'study_environment' in df.columns:
            row['study_environment']      = st.selectbox("🏠 Study Environment",   df['study_environment'].unique(),      key='pse')
        if 'family_income_range' in df.columns:
            row['family_income_range']    = st.selectbox("💰 Family Income",       df['family_income_range'].unique(),    key='pfi')
        if 'parental_support_level' in df.columns:
            row['parental_support_level'] = st.selectbox("👨‍👩‍👧 Parental Support", df['parental_support_level'].unique(), key='pps')
        if 'access_to_tutoring' in df.columns:
            row['access_to_tutoring']     = st.selectbox("📐 Access to Tutoring",  df['access_to_tutoring'].unique(),     key='pat')
        if 'diet_quality' in df.columns:
            row['diet_quality']           = st.selectbox("🥗 Diet Quality",        df['diet_quality'].unique(),           key='pdq')

        if row['study_hours'] == 0: st.warning("⚠️ 0 study hrs — score capped at 40")
        if row['attendance']  < 50: st.warning("⚠️ Very low attendance — score penalised")

    with c2:
        st.markdown("**🔮 Result**")
        if st.button("Predict Score", type="primary", use_container_width=True):
            score        = predict_score(mi, row)
            grade, color = get_grade(score)
            predict_card(score, grade, color)

            recs = []
            if row['study_hours']        <  3:     recs.append("📚 Increase study hours to 3-4 hrs/day")
            if row['attendance']         < 80:     recs.append("🏫 Improve attendance above 80%")
            if row['social_media_hours'] >  4:     recs.append("📱 Reduce social media below 4 hrs/day")
            if not (7 <= row['sleep_hours'] <= 9): recs.append("😴 Aim for 7-9 hours of sleep")
            if row.get('stress_level', 5)        > 7: recs.append("🧘 Consider stress management techniques")
            if row.get('exercise_frequency', 3)  < 2: recs.append("🏃 Exercise at least 2-3 times/week")
            if row.get('netflix_hours', 1)       > 2: recs.append("🎬 Limit Netflix to under 2 hrs/day")
            if row.get('time_management_score',6)< 5: recs.append("⏰ Improve time management skills")

            if recs:
                st.markdown("**💡 Personalised Recommendations:**")
                for r in recs:
                    st.markdown("- " + r)
            else:
                st.success("✅ Excellent habits! Keep it up.")

            entry = {'Score': round(score,1), 'Grade': grade}
            for k in ['study_hours','attendance','sleep_hours','social_media_hours','major','gender']:
                if k in row:
                    entry[k] = row[k]
            st.session_state['prediction_history'].append(entry)

        if st.session_state['prediction_history']:
            st.markdown("---")
            st.markdown("**📜 Session History**")
            st.dataframe(pd.DataFrame(st.session_state['prediction_history']), use_container_width=True)
            if st.button("🗑️ Clear History"):
                st.session_state['prediction_history'] = []
                st.rerun()
