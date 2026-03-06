import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
import warnings
import json
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Enhanced Educational Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    :root {
        --primary-color: #4A90E2;
        --secondary-color: #50E3C2;
        --accent-color: #F5A623;
        --warning-color: #FF6B6B;
        --success-color: #28A745;
        --background-light: #F8F9FA;
        --card-bg: #FFFFFF;
        --text-dark: #343A40;
        --text-light: #6C757D;
    }

    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    
    .main-header h1 {
        color: white !important;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.5);
        margin: 0;
    }
    
    .main-header p {
        color: #e0e0e0 !important;
        margin: 0.5rem 0 0 0;
    }
    
    .policy-impact-card {
        background: linear-gradient(135deg, #e8f5e8 0%, #f0f8f0 100%);
        border: 2px solid #28a745;
        border-radius: 15px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 15px rgba(40, 167, 69, 0.2);
    }
    
    .comparison-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        transition: all 0.3s ease;
    }
    
    .comparison-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    
    .metric-comparison {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 8px 0;
        padding: 5px 0;
        border-bottom: 1px solid #e9ecef;
    }
    
    .filter-panel {
        background: white;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
        border: 1px solid #e9ecef;
    }
    
    .chart-container-enhanced {
        background: white;
        border-radius: 15px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        border: 1px solid #e9ecef;
        transition: all 0.3s ease;
    }
    
    .chart-container-enhanced:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.12);
    }
    
    .accuracy-improvement {
        background: #D4EDDA;
        border: 2px solid var(--success-color);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        color: var(--success-color);
    }
    
    .metric-card {
        background: var(--card-bg);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #DEE2E6;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
        margin: 10px 0;
    }
    
    .metric-card:hover {
        transform: translateY(-3px);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--primary-color);
        margin-bottom: 5px;
    }
    
    .metric-label {
        color: var(--text-light);
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    .prediction-container {
        background: linear-gradient(135deg, #e8f5e8 0%, #f0f8f0 100%);
        border-radius: 15px;
        padding: 25px;
        margin: 20px 0;
        border: 2px solid var(--success-color);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(74, 144, 226, 0.3);
    }
    
    .summary-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 15px;
        margin: 20px 0;
    }
    
    .summary-item {
        background: white;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
        border-left: 4px solid var(--primary-color);
    }
    
    @media (max-width: 768px) {
        .summary-container {
            grid-template-columns: 1fr;
        }
    }
    
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--primary-color);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #357abd;
    }
</style>
""", unsafe_allow_html=True)

if 'alerts' not in st.session_state:
    st.session_state.alerts = []
if 'show_comparison' not in st.session_state:
    st.session_state.show_comparison = False
if 'policy_thresholds' not in st.session_state:
    st.session_state.policy_thresholds = {
        'attendance': 80,
        'study_hours': 3.0,
        'social_media': 4.0,
        'sleep_hours': 7.0
    }

@st.cache_data
def generate_enhanced_sample_data(n_students=1000):
    np.random.seed(42)
    
    genders = ['Male', 'Female', 'Non-binary']
    gender_weights = [0.45, 0.45, 0.10]
    
    majors = ['Computer Science', 'Mathematics', 'Physics', 'Chemistry', 'Biology', 
              'Engineering', 'Psychology', 'Literature', 'Economics', 'Art']
    
    job_status = ['Yes', 'No']
    
    data = []
    for i in range(n_students):
        gender = np.random.choice(genders, p=gender_weights)
        major = np.random.choice(majors)
        part_time_job = np.random.choice(job_status, p=[0.4, 0.6])
        
        study_hours = max(0, np.random.gamma(2, 2))
        if np.random.random() < 0.05:
            study_hours = np.random.uniform(0, 0.5)
        
        sleep_hours = np.random.normal(7, 1.2)
        sleep_hours = max(4, min(12, sleep_hours))
        
        attendance = np.random.beta(8, 2) * 100
        attendance = max(30, min(100, attendance))
        
        social_media_hours = np.random.gamma(1.5, 1.5)
        social_media_hours = max(0, min(10, social_media_hours))
        
        base_score = 50
        study_impact = min(25, study_hours * 3.5) if study_hours > 0 else 0
        sleep_impact = max(0, 15 - abs(sleep_hours - 7.5) * 2)
        attendance_impact = (attendance - 50) * 0.3
        social_media_impact = -min(15, social_media_hours * 2)
        job_impact = -3 if part_time_job == 'Yes' else 0
        
        final_score = base_score + study_impact + sleep_impact + attendance_impact + social_media_impact + job_impact
        final_score += np.random.normal(0, 3)
        
        if study_hours == 0 and attendance < 50:
            final_score = min(final_score, 40)
        
        final_score = max(20, min(100, final_score))
        
        data.append({
            'student_id': i + 1,
            'gender': gender,
            'major': major,
            'part_time_job': part_time_job,
            'study_hours': round(study_hours, 1),
            'sleep_hours': round(sleep_hours, 1),
            'attendance': round(attendance, 1),
            'social_media_hours': round(social_media_hours, 1),
            'exam_score': round(final_score, 1)
        })
    
    return pd.DataFrame(data)

def detect_data_bias(df):
    bias_report = {}
    
    categorical_cols = ['gender', 'major', 'part_time_job']
    for col in categorical_cols:
        if col in df.columns:
            value_counts = df[col].value_counts(normalize=True)
            max_representation = value_counts.max()
            bias_report[f'{col}_representation_bias'] = {
                'severity': 'High' if max_representation > 0.7 else 'Medium' if max_representation > 0.5 else 'Low',
                'dominant_group': value_counts.idxmax(),
                'percentage': max_representation * 100,
                'distribution': value_counts.to_dict()
            }
    
    for col in categorical_cols:
        if col in df.columns:
            group_means = df.groupby(col)['exam_score'].mean()
            score_std = group_means.std()
            bias_report[f'{col}_outcome_bias'] = {
                'severity': 'High' if score_std > 10 else 'Medium' if score_std > 5 else 'Low',
                'score_difference': score_std,
                'group_scores': group_means.to_dict()
            }
    
    logical_issues = []
    zero_study_high_score = df[(df['study_hours'] == 0) & (df['exam_score'] > 70)]
    if len(zero_study_high_score) > 0:
        logical_issues.append(f"{len(zero_study_high_score)} students with 0 study hours but >70 score")
    
    low_attendance_high_score = df[(df['attendance'] < 50) & (df['exam_score'] > 80)]
    if len(low_attendance_high_score) > 0:
        logical_issues.append(f"{len(low_attendance_high_score)} students with <50% attendance but >80 score")
    
    bias_report['logical_consistency'] = {
        'issues': logical_issues,
        'severity': 'High' if len(logical_issues) > 0 else 'Low'
    }
    
    return bias_report

def create_enhanced_model(df):
    df_model = df.copy()
    
    df_model['study_sleep_interaction'] = df_model['study_hours'] * df_model['sleep_hours']
    df_model['study_attendance_interaction'] = df_model['study_hours'] * df_model['attendance'] / 100
    
    df_model['high_study'] = (df_model['study_hours'] > df_model['study_hours'].quantile(0.75)).astype(int)
    df_model['optimal_sleep'] = ((df_model['sleep_hours'] >= 7) & (df_model['sleep_hours'] <= 8)).astype(int)
    df_model['high_attendance'] = (df_model['attendance'] > 90).astype(int)
    
    df_model['zero_study_penalty'] = (df_model['study_hours'] == 0).astype(int)
    df_model['low_attendance_penalty'] = (df_model['attendance'] < 60).astype(int)
    
    le_gender = LabelEncoder()
    le_major = LabelEncoder()
    le_job = LabelEncoder()
    
    df_model['gender_encoded'] = le_gender.fit_transform(df_model['gender'])
    df_model['major_encoded'] = le_major.fit_transform(df_model['major'])
    df_model['job_encoded'] = le_job.fit_transform(df_model['part_time_job'])
    
    feature_cols = [
        'study_hours', 'sleep_hours', 'attendance', 'social_media_hours',
        'gender_encoded', 'major_encoded', 'job_encoded',
        'study_sleep_interaction', 'study_attendance_interaction',
        'high_study', 'optimal_sleep', 'high_attendance',
        'zero_study_penalty', 'low_attendance_penalty'
    ]
    
    X = df_model[feature_cols]
    y = df_model['exam_score']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=pd.cut(y, bins=5))
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
        'Linear Regression': LinearRegression()
    }
    
    best_model = None
    best_score = -np.inf
    best_model_name = ""
    model_results = {}
    
    for name, model in models.items():
        if name == 'Linear Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        model_results[name] = {
            'model': model,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'use_scaling': name == 'Linear Regression'
        }
        
        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = name
    
    return {
        'models': model_results,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'feature_columns': feature_cols,
        'encoders': {'gender': le_gender, 'major': le_major, 'job': le_job},
        'scaler': scaler,
        'X_test': X_test,
        'y_test': y_test
    }

def predict_with_enhanced_model(model_info, study_hours, sleep_hours, attendance, social_media_hours, gender, major, part_time_job):
    features = {
        'study_hours': study_hours,
        'sleep_hours': sleep_hours,
        'attendance': attendance,
        'social_media_hours': social_media_hours,
        'study_sleep_interaction': study_hours * sleep_hours,
        'study_attendance_interaction': study_hours * attendance / 100,
        'high_study': 1 if study_hours > 6 else 0,
        'optimal_sleep': 1 if 7 <= sleep_hours <= 8 else 0,
        'high_attendance': 1 if attendance > 90 else 0,
        'zero_study_penalty': 1 if study_hours == 0 else 0,
        'low_attendance_penalty': 1 if attendance < 60 else 0
    }
    
    try:
        features['gender_encoded'] = model_info['encoders']['gender'].transform([gender])[0]
        features['major_encoded'] = model_info['encoders']['major'].transform([major])[0]
        features['job_encoded'] = model_info['encoders']['job'].transform([part_time_job])[0]
    except ValueError:
        features['gender_encoded'] = 0
        features['major_encoded'] = 0
        features['job_encoded'] = 0
    
    feature_array = np.array([[features[col] for col in model_info['feature_columns']]])
    
    best_model = model_info['best_model']
    if model_info['best_model_name'] == 'Linear Regression':
        feature_array = model_info['scaler'].transform(feature_array)
    
    prediction = best_model.predict(feature_array)[0]
    
    if study_hours == 0:
        prediction = min(prediction, 40)
    
    if attendance < 50:
        prediction = min(prediction, prediction * 0.7)

    return max(0, min(100, prediction))

def create_pairplot(df_filtered):
    numeric_cols = ['study_hours', 'sleep_hours', 'attendance', 'social_media_hours', 'exam_score']
    df_plot = df_filtered[numeric_cols].sample(min(200, len(df_filtered)), random_state=42)
    
    fig = px.scatter_matrix(
        df_plot,
        dimensions=numeric_cols,
        title="Pair Plot: Relationships Between Variables",
        labels={col: col.replace('_', ' ').title() for col in numeric_cols},
        color='exam_score',
        color_continuous_scale='Viridis',
        hover_data={'exam_score': ':.1f'},
        template='plotly_white'
    )
    
    fig.update_traces(diagonal_visible=True, marker=dict(size=4, opacity=0.6))
    fig.update_layout(height=900, font=dict(size=9))
    
    return fig

def create_interactive_selector():
    col1, col2, col3 = st.columns(3)
    
    with col1:
        x_var = st.selectbox(
            "X-axis variable:",
            ['study_hours', 'sleep_hours', 'attendance', 'social_media_hours'],
            index=0,
            key='x_variable'
        )
    
    with col2:
        y_var = st.selectbox(
            "Y-axis variable:",
            ['exam_score', 'study_hours', 'sleep_hours', 'attendance', 'social_media_hours'],
            index=0,
            key='y_variable'
        )
    
    with col3:
        show_comparison = st.toggle(
            "Compare Original vs Filtered",
            value=st.session_state.show_comparison,
            key='comparison_toggle'
        )
    
    return x_var, y_var, show_comparison

def create_interactive_plotly_chart(df, df_filtered, x_var, y_var, show_comparison=False):
    fig = make_subplots(
        rows=1, cols=2 if show_comparison else 1,
        subplot_titles=["Filtered Data", "Original Data"] if show_comparison else ["Interactive Analysis"],
        horizontal_spacing=0.12
    )
    
    hover_template = (
        f"<b>Student {{customdata[0]}}</b><br>"
        f"{x_var.replace('_', ' ').title()}: {{x:.2f}}<br>"
        f"{y_var.replace('_', ' ').title()}: {{y:.2f}}<br>"
        f"Gender: {{customdata[1]}}<br>"
        f"Major: {{customdata[2]}}<br>"
        f"Attendance: {{customdata[3]:.1f}}%<br>"
        "<extra></extra>"
    )
    
    fig.add_trace(
        go.Scatter(
            x=df_filtered[x_var],
            y=df_filtered[y_var],
            mode='markers',
            name='Filtered Data',
            marker=dict(
                size=8,
                color=df_filtered['exam_score'],
                colorscale='Viridis',
                colorbar=dict(title="Exam Score", x=1.02 if show_comparison else 1.12),
                opacity=0.7,
                line=dict(width=0.5, color='white')
            ),
            customdata=np.column_stack((
                df_filtered.index,
                df_filtered['gender'],
                df_filtered['major'],
                df_filtered['attendance']
            )),
            hovertemplate=hover_template
        ),
        row=1, col=1
    )
    
    if show_comparison:
        fig.add_trace(
            go.Scatter(
                x=df[x_var],
                y=df[y_var],
                mode='markers',
                name='Original Data',
                marker=dict(
                    size=6,
                    color=df['exam_score'],
                    colorscale='Plasma',
                    opacity=0.4,
                    line=dict(width=0)
                ),
                customdata=np.column_stack((
                    df.index,
                    df['gender'],
                    df['major'],
                    df['attendance']
                )),
                hovertemplate=hover_template
            ),
            row=1, col=2
        )
    
    fig.update_layout(
        height=500,
        title_text=f"Interactive Analysis: {x_var.replace('_', ' ').title()} vs {y_var.replace('_', ' ').title()}",
        hovermode='closest',
        showlegend=True
    )
    
    fig.update_xaxes(title_text=x_var.replace('_', ' ').title())
    fig.update_yaxes(title_text=y_var.replace('_', ' ').title())
    
    return fig

def check_alerts_and_notifications(df):
    alerts = []
    
    avg_score = df['exam_score'].mean()
    avg_attendance = df['attendance'].mean()
    avg_study = df['study_hours'].mean()
    low_performers = len(df[df['exam_score'] < 60])
    
    alert_conditions = [
        {
            'condition': avg_score < 70,
            'type': 'critical',
            'message': f"Average Exam Score critically low: {avg_score:.1f}",
            'recommendation': "Immediate intervention needed for academic support"
        },
        {
            'condition': avg_attendance < 75,
            'type': 'warning',
            'message': f"Average Attendance below threshold: {avg_attendance:.1f}%",
            'recommendation': "Implement attendance improvement strategies"
        },
        {
            'condition': avg_study < 3,
            'type': 'warning',
            'message': f"Low average study hours: {avg_study:.1f} hrs/day",
            'recommendation': "Encourage increased study time"
        },
        {
            'condition': low_performers > len(df) * 0.2,
            'type': 'critical',
            'message': f"{low_performers} students scoring below 60",
            'recommendation': "Prioritize support for at-risk students"
        }
    ]
    
    for alert in alert_conditions:
        if alert['condition']:
            alerts.append({
                'type': alert['type'],
                'message': alert['message'],
                'recommendation': alert['recommendation']
            })
    
    return alerts

def display_notification_panel(alerts):
    if not alerts:
        st.success("All KPIs are within normal ranges")
        return
    
    for alert in alerts:
        if alert['type'] == 'critical':
            st.error(f"**{alert['message']}** - {alert['recommendation']}")
        else:
            st.warning(f"**{alert['message']}** - {alert['recommendation']}")

def create_enhanced_filters(df):
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        attendance_range = st.slider(
            "Attendance Range (%)",
            float(df['attendance'].min()),
            float(df['attendance'].max()),
            (float(df['attendance'].min()), float(df['attendance'].max())),
            step=1.0,
            key='filter_attendance'
        )
    
    with col2:
        study_range = st.slider(
            "Study Hours Range",
            float(df['study_hours'].min()),
            float(df['study_hours'].max()),
            (float(df['study_hours'].min()), float(df['study_hours'].max())),
            step=0.1,
            key='filter_study'
        )
    
    with col3:
        social_range = st.slider(
            "Social Media Hours Range",
            float(df['social_media_hours'].min()),
            float(df['social_media_hours'].max()),
            (float(df['social_media_hours'].min()), float(df['social_media_hours'].max())),
            step=0.1,
            key='filter_social'
        )
    
    with col4:
        sleep_range = st.slider(
            "Sleep Hours Range",
            float(df['sleep_hours'].min()),
            float(df['sleep_hours'].max()),
            (float(df['sleep_hours'].min()), float(df['sleep_hours'].max())),
            step=0.1,
            key='filter_sleep'
        )
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        selected_genders = st.multiselect(
            "Select Genders",
            df['gender'].unique(),
            default=list(df['gender'].unique()),
            key='filter_genders'
        )
    
    with col2:
        selected_majors = st.multiselect(
            "Select Majors",
            df['major'].unique(),
            default=list(df['major'].unique()),
            key='filter_majors'
        )
    
    with col3:
        selected_jobs = st.multiselect(
            "Part-time Job Status",
            df['part_time_job'].unique(),
            default=list(df['part_time_job'].unique()),
            key='filter_jobs'
        )
    
    filtered_df = df[
        (df['attendance'].between(attendance_range[0], attendance_range[1])) &
        (df['study_hours'].between(study_range[0], study_range[1])) &
        (df['social_media_hours'].between(social_range[0], social_range[1])) &
        (df['sleep_hours'].between(sleep_range[0], sleep_range[1])) &
        (df['gender'].isin(selected_genders)) &
        (df['major'].isin(selected_majors)) &
        (df['part_time_job'].isin(selected_jobs))
    ]
    
    st.info(f"Filtered dataset: {len(filtered_df)} students (from {len(df)} original)")
    
    return filtered_df

st.markdown("""
<div class="main-header">
    <h1>Enhanced Educational Performance Analytics</h1>
    <p>AI-Driven Insights with Interactive Policy Analysis & Smart Alerts</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Data Input")
    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=['csv', 'json', 'xlsx'],
        help="Supported formats: CSV, JSON, Excel"
    )
    
    if st.button("Use Enhanced Sample Data"):
        st.session_state['use_sample'] = True
        uploaded_file = None

df = None
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.json'):
            df = pd.read_json(uploaded_file)
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        st.success("Data loaded successfully!")
    except Exception as e:
        st.error(f"Error loading file: {e}")

elif st.session_state.get('use_sample', False):
    df = generate_enhanced_sample_data(1000)
    st.info("Using enhanced sample educational performance dataset")

if df is not None:
    required_cols = ['exam_score', 'study_hours', 'sleep_hours', 'attendance', 'social_media_hours', 'gender', 'major', 'part_time_job']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
        st.stop()
    
    alerts = check_alerts_and_notifications(df)
    display_notification_panel(alerts)
    
    st.header("Interactive Chart Controls")
    x_var, y_var, show_comparison = create_interactive_selector()
    
    st.header("Enhanced Filtering System")
    filtered_df = create_enhanced_filters(df)
    
    st.header("Interactive Data Visualization")
    interactive_fig = create_interactive_plotly_chart(df, filtered_df, x_var, y_var, show_comparison)
    st.plotly_chart(interactive_fig, use_container_width=True, key="interactive_chart")
    
    st.header("Variable Relationships (Pair Plot)")
    st.write("Explore correlations between all numerical variables. Diagonal shows distribution.")
    pairplot_fig = create_pairplot(filtered_df)
    st.plotly_chart(pairplot_fig, use_container_width=True)
    
    st.header("Policy Impact Analysis")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Policy Scenario Settings")
        
        attendance_threshold = st.slider(
            "Minimum Attendance Requirement (%)",
            40, 100, st.session_state.policy_thresholds['attendance'], 5,
            help="What if we require minimum attendance?",
            key='policy_attendance'
        )
        
        study_hours_threshold = st.slider(
            "Minimum Study Hours Requirement",
            0.0, 8.0, st.session_state.policy_thresholds['study_hours'], 0.5,
            help="What if we require minimum study hours?",
            key='policy_study'
        )
        
        social_media_limit = st.slider(
            "Maximum Social Media Hours Allowed",
            1.0, 8.0, st.session_state.policy_thresholds['social_media'], 0.5,
            help="What if we limit social media usage?",
            key='policy_social'
        )
        
        sleep_hours_min = st.slider(
            "Minimum Sleep Hours Requirement",
            5.0, 9.0, st.session_state.policy_thresholds['sleep_hours'], 0.5,
            help="What if we require minimum sleep?",
            key='policy_sleep'
        )
    
    with col2:
        st.subheader("Impact Prediction")
        
        baseline_score = filtered_df['exam_score'].mean()
        baseline_count = len(filtered_df)
        
        policy_filtered = filtered_df[
            (filtered_df['attendance'] >= attendance_threshold) &
            (filtered_df['study_hours'] >= study_hours_threshold) &
            (filtered_df['social_media_hours'] <= social_media_limit) &
            (filtered_df['sleep_hours'] >= sleep_hours_min)
        ]
        
        if len(policy_filtered) > 0:
            policy_score = policy_filtered['exam_score'].mean()
            policy_count = len(policy_filtered)
            score_improvement = policy_score - baseline_score
            student_retention = (policy_count / baseline_count) * 100
            
            st.markdown(f"""
            <div class="policy-impact-card">
                <h4>Policy Impact Summary</h4>
                <div class="metric-comparison">
                    <span><strong>Score Improvement:</strong></span>
                    <span style="color: {'green' if score_improvement > 0 else 'red'};">
                        {score_improvement:+.2f} points
                    </span>
                </div>
                <div class="metric-comparison">
                    <span><strong>Student Retention:</strong></span>
                    <span style="color: {'green' if student_retention > 70 else 'orange' if student_retention > 50 else 'red'};">
                        {student_retention:.1f}%
                    </span>
                </div>
                <div class="metric-comparison">
                    <span><strong>Students Affected:</strong></span>
                    <span>{baseline_count - policy_count} students filtered out</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("No students meet the specified policy criteria!")
    
    st.subheader("Before vs After Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="comparison-card"><h5>BEFORE Policy</h5></div>', unsafe_allow_html=True)
        
        before_metrics = {
            "Average Score": f"{baseline_score:.2f}",
            "Total Students": baseline_count,
            "High Performers (>80)": len(filtered_df[filtered_df['exam_score'] > 80]),
            "At Risk (<60)": len(filtered_df[filtered_df['exam_score'] < 60])
        }
        
        for metric, value in before_metrics.items():
            st.metric(metric, value)
    
    with col2:
        st.markdown('<div class="comparison-card"><h5>AFTER Policy</h5></div>', unsafe_allow_html=True)
        
        if len(policy_filtered) > 0:
            after_metrics = {
                "Average Score": f"{policy_score:.2f}",
                "Total Students": policy_count,
                "High Performers (>80)": len(policy_filtered[policy_filtered['exam_score'] > 80]),
                "At Risk (<60)": len(policy_filtered[policy_filtered['exam_score'] < 60])
            }
            
            for metric, value in after_metrics.items():
                change = None
                if metric == "Average Score":
                    change = score_improvement
                elif metric == "Total Students":
                    change = policy_count - baseline_count
                elif metric == "High Performers (>80)":
                    change = value - before_metrics[metric]
                elif metric == "At Risk (<60)":
                    change = value - before_metrics[metric]
                
                st.metric(metric, value, delta=change)
        else:
            st.error("No students remain after policy application!")
    
    st.header("Bias Detection & Data Quality Analysis")
    bias_report = detect_data_bias(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Representation Bias")
        for key, value in bias_report.items():
            if 'representation_bias' in key:
                col_name = key.replace('_representation_bias', '').title()
                severity = value['severity']
                color = '#FF6B6B' if severity == 'High' else '#FFC107' if severity == 'Medium' else '#28A745'
                
                st.markdown(f"""
                <div style="border-left: 4px solid {color}; padding: 10px; margin: 10px 0; background: #f8f9fa;">
                    <strong>{col_name}</strong><br>
                    Severity: <span style="color: {color};">{severity}</span><br>
                    Dominant group: {value['dominant_group']} ({value['percentage']:.1f}%)
                </div>
                """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("Outcome Bias")
        for key, value in bias_report.items():
            if 'outcome_bias' in key:
                col_name = key.replace('_outcome_bias', '').title()
                severity = value['severity']
                color = '#FF6B6B' if severity == 'High' else '#FFC107' if severity == 'Medium' else '#28A745'
                
                st.markdown(f"""
                <div style="border-left: 4px solid {color}; padding: 10px; margin: 10px 0; background: #f8f9fa;">
                    <strong>{col_name}</strong><br>
                    Severity: <span style="color: {color};">{severity}</span><br>
                    Score variation: {value['score_difference']:.2f} points
                </div>
                """, unsafe_allow_html=True)
    
    st.header("ML Model Training")
    
    with st.spinner("Training enhanced models..."):
        model_info = create_enhanced_model(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Performance Comparison")
        model_comparison = []
        for name, results in model_info['models'].items():
            model_comparison.append({
                'Model': name,
                'R² Score': results['r2'],
                'MAE': results['mae'],
                'RMSE': results['rmse']
            })
        
        comparison_df = pd.DataFrame(model_comparison)
        st.dataframe(comparison_df, use_container_width=True)
        
        best_model_name = model_info['best_model_name']
        st.markdown(f"""
        <div class="accuracy-improvement">
            Best Model: <strong>{best_model_name}</strong><br>
            R² Score: {model_info['models'][best_model_name]['r2']:.4f}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("Model Accuracy Visualization")
        fig = px.bar(comparison_df, x='Model', y='R² Score', 
                     title='Model R² Score Comparison',
                     color='R² Score',
                     color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    
    st.header("Score Prediction Interface")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Parameters")
        
        pred_study = st.slider("Study Hours per Day", 0.0, 15.0, 4.0, 0.1)
        pred_sleep = st.slider("Sleep Hours per Night", 4.0, 12.0, 7.0, 0.1)
        pred_attendance = st.slider("Attendance Percentage", 0.0, 100.0, 85.0, 1.0)
        pred_social = st.slider("Social Media Hours per Day", 0.0, 10.0, 3.0, 0.1)
        
        pred_gender = st.selectbox("Gender", df['gender'].unique())
        pred_major = st.selectbox("Major", df['major'].unique())
        pred_job = st.selectbox("Part-time Job", df['part_time_job'].unique())
    
    with col2:
        st.subheader("Prediction Results")
        
        if st.button("Predict Score", type="primary"):
            prediction = predict_with_enhanced_model(
                model_info, pred_study, pred_sleep, pred_attendance, 
                pred_social, pred_gender, pred_major, pred_job
            )
            
            if pred_study == 0:
                quality = "Very Low (No effort detected)"
                color = "#FF6B6B"
            elif prediction > 90:
                quality = "Excellent"
                color = "#28A745"
            elif prediction > 75:
                quality = "Good"
                color = "#17A2B8"
            elif prediction > 50:
                quality = "Average"
                color = "#FFC107"
            else:
                quality = "Needs Improvement"
                color = "#FF6B6B"
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {color}20, {color}10); 
                                 border: 2px solid {color}; border-radius: 15px; 
                                 padding: 20px; text-align: center; margin: 20px 0;">
                <h2 style="color: {color}; margin: 10px 0;">Predicted Score</h2>
                <h1 style="color: {color}; font-size: 3rem; margin: 10px 0;">{prediction:.1f}/100</h1>
                <p style="color: {color}; font-weight: bold;">{quality}</p>
            </div>
            """, unsafe_allow_html=True)
            
            if pred_study == 0:
                st.warning("With 0 study hours, the score is capped at a realistic low level.")
            
            if pred_attendance < 50:
                st.warning("Very low attendance significantly impacts the predicted score.")
    
    st.header("Dashboard Features Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        **INTERACTIVITY**
        - Dynamic X/Y selectors
        - Hover tooltips
        - Original vs Filtered comparison
        - Real-time updates
        """)
    
    with col2:
        st.markdown("""
        **PAIR PLOT**
        - Multi-variable scatter matrix
        - Correlation visualization
        - Color-coded by exam score
        - Interactive exploration
        """)
    
    with col3:
        st.markdown("""
        **ENHANCED FILTERS**
        - Range sliders
        - Multi-select dropdowns
        - Real-time filtering
        - Filter statistics
        """)
    
    with col4:
        st.markdown("""
        **POLICY ANALYSIS**
        - What-if scenarios
        - Before/after comparison
        - Student retention tracking
        - Score impact prediction
        """)

else:
    st.info("Upload a dataset or use enhanced sample data to get started")