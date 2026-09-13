import os
import pandas as pd
import streamlit as st
from src.preprocessing import load_cleaned_data
from src.train import load_model
from src.predict import load_label_encoders, prepare_input, predict_esg_risk
from src.visualization import (
    correlation_heatmap,
    esg_score_distribution,
    sector_esg_comparison,
    governance_environment_scatter,
    top_companies_by_esg,
    controversy_level_analysis,
    feature_importance_plot,
)
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title='ESG Risk Analytics Dashboard',
    layout='wide',
    initial_sidebar_state='expanded',
    menu_items={
        'Get Help': 'https://github.com',
        'Report a bug': 'https://github.com',
        'About': 'ESG Risk Analytics Dashboard v1.0',
    }
)


def load_data() -> pd.DataFrame:
    return load_cleaned_data()


def load_custom_css() -> None:
    """Load premium modern CSS styling for enterprise dashboard."""
    css_path = os.path.join(os.path.dirname(__file__), 'assets', 'styles.css')
    if os.path.exists(css_path):
        with open(css_path, 'r') as f:
            st.markdown(
                f'<style>{f.read()}</style>',
                unsafe_allow_html=True,
            )
    else:
        # Fallback inline styles
        st.markdown(
            """
            <style>
            @keyframes cardEnter {
              0% { opacity: 0; transform: translateY(30px) scale(0.95); }
              100% { opacity: 1; transform: translateY(0) scale(1); }
            }
            @keyframes countUp {
              from { opacity: 0.5; transform: scale(0.8); }
              to { opacity: 1; transform: scale(1); }
            }
            @keyframes shimmer {
              0% { left: -100%; }
              100% { left: 100%; }
            }
            @keyframes glowPulse {
              0%, 100% { box-shadow: 0 0 20px rgba(0, 229, 168, 0.2), 0 8px 32px rgba(0, 0, 0, 0.3); }
              50% { box-shadow: 0 0 40px rgba(0, 229, 168, 0.4), 0 12px 48px rgba(0, 229, 168, 0.15); }
            }
            @keyframes slideUp {
              from { opacity: 0; transform: translateY(20px); }
              to { opacity: 1; transform: translateY(0); }
            }
            :root {
                --primary-bg: #0B1020;
                --secondary-bg: #111827;
                --card-bg: #1A202C;
                --accent-primary: #00E5A8;
                --accent-secondary: #3B82F6;
                --text-primary: #F9FAFB;
                --text-muted: #9CA3AF;
                --border-color: #374151;
            }
            .stApp {
                background-color: #0B1020;
                color: #F9FAFB;
            }
            .stMarkdown h1 {
                background: linear-gradient(135deg, #00E5A8, #3B82F6);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-size: 2.5rem;
                font-weight: 800;
            }
            [data-testid="stMetricContainer"] > div:first-child {
                background: linear-gradient(135deg, rgba(26, 32, 44, 0.7), rgba(31, 41, 55, 0.5));
                backdrop-filter: blur(20px);
                border: 1.5px solid rgba(0, 229, 168, 0.25);
                border-radius: 16px;
                padding: 1.5rem;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.1);
                animation: cardEnter 0.6s ease-out;
                position: relative;
                overflow: hidden;
            }
            [data-testid="stMetricContainer"] > div:first-child:hover {
                border-color: rgba(0, 229, 168, 0.6);
                background: linear-gradient(135deg, rgba(26, 32, 44, 0.85), rgba(59, 130, 246, 0.15));
                box-shadow: 0 12px 48px rgba(0, 229, 168, 0.25), 0 0 40px rgba(59, 130, 246, 0.15), inset 0 1px 0 rgba(255, 255, 255, 0.2);
                transform: translateY(-6px);
                animation: glowPulse 2s ease-in-out;
            }
            [data-testid="stMetricLabel"] {
                color: #9CA3AF !important;
                font-size: 0.875rem !important;
                font-weight: 500 !important;
                text-transform: uppercase !important;
                letter-spacing: 0.05em !important;
            }
            [data-testid="stMetricValue"] {
                background: linear-gradient(135deg, #00E5A8, #3B82F6);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-size: 2.25rem !important;
                font-weight: 900 !important;
                animation: countUp 0.8s ease-out !important;
            }
            .stButton > button {
                background: linear-gradient(135deg, #00E5A8, #00d499);
                color: #000;
                border: none;
                border-radius: 10px;
                font-weight: 700;
                padding: 0.75rem 1.5rem;
                box-shadow: 0 4px 16px rgba(0, 229, 168, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.2);
                transition: all 0.4s cubic-bezier(0.23, 1, 0.320, 1);
                overflow: hidden;
            }
            .stButton > button:hover {
                box-shadow: 0 12px 32px rgba(0, 229, 168, 0.5), 0 0 40px rgba(0, 229, 168, 0.2);
                transform: translateY(-4px) scale(1.02);
            }
            .section-divider {
                height: 2px;
                background: linear-gradient(90deg, transparent, #00E5A8, transparent);
                margin: 2rem 0;
                border-radius: 1px;
                animation: slideUp 0.8s ease-out;
            }
            .glass-card {
                background: linear-gradient(135deg, rgba(26, 32, 44, 0.7), rgba(31, 41, 55, 0.5));
                backdrop-filter: blur(20px);
                border: 1.5px solid rgba(0, 229, 168, 0.25);
                border-radius: 16px;
                padding: 1.5rem;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.1);
                animation: cardEnter 0.6s ease-out;
                position: relative;
                overflow: hidden;
            }
            .glass-card:hover {
                border-color: rgba(0, 229, 168, 0.6);
                background: linear-gradient(135deg, rgba(26, 32, 44, 0.85), rgba(59, 130, 246, 0.15));
                box-shadow: 0 12px 48px rgba(0, 229, 168, 0.25), 0 0 40px rgba(59, 130, 246, 0.15), inset 0 1px 0 rgba(255, 255, 255, 0.2);
                transform: translateY(-6px);
            }
            .glass-card-glow {
                background: linear-gradient(135deg, rgba(26, 32, 44, 0.7), rgba(59, 130, 246, 0.2));
                backdrop-filter: blur(20px);
                border: 2px solid rgba(0, 229, 168, 0.3);
                border-radius: 16px;
                padding: 2rem;
                box-shadow: 0 0 30px rgba(0, 229, 168, 0.2), 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.1);
                animation: glowPulse 3s ease-in-out;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


def get_filter_values(df: pd.DataFrame) -> dict:
    """Extract unique filter values from dataframe."""
    return {
        'sector': sorted(df['Sector'].dropna().unique()),
        'industry': sorted(df['Industry'].dropna().unique()),
        'esg_level': sorted(df['ESG Risk Level'].dropna().unique()),
        'controversy_level': sorted(df['Controversy Level'].dropna().unique()),
    }


def filter_dataframe(df: pd.DataFrame, sector, industry, esg_level, controversy_level, risk_min, risk_max):
    """Apply filters to dataframe based on user selections."""
    filtered = df.copy()
    if sector:
        filtered = filtered[filtered['Sector'].isin(sector)]
    if industry:
        filtered = filtered[filtered['Industry'].isin(industry)]
    if esg_level:
        filtered = filtered[filtered['ESG Risk Level'].isin(esg_level)]
    if controversy_level:
        filtered = filtered[filtered['Controversy Level'].isin(controversy_level)]
    filtered = filtered[(filtered['Total ESG Risk score'] >= risk_min) & (filtered['Total ESG Risk score'] <= risk_max)]
    return filtered


def render_overview(df: pd.DataFrame):
    """Render premium KPI cards and overview metrics."""
    total_companies = len(df)
    avg_risk = df['Total ESG Risk score'].mean()
    avg_controversy = df['Controversy Score'].mean()
    high_risk_count = df[df['ESG Risk Level'] == 'High'].shape[0]
    low_risk_count = df[df['ESG Risk Level'] == 'Low'].shape[0]

    st.markdown('''
    <div style="margin-bottom: 2rem;">
        <h2 style="margin: 0; font-size: 1.75rem; font-weight: 700;">
            <span style="font-size: 2rem; margin-right: 0.5rem;">📊</span>Dashboard Overview
        </h2>
        <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 0.95rem;">Real-time ESG risk analytics for S&P 500 companies</p>
    </div>
    ''', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label='📈 Total Companies',
            value=f'{total_companies:,}',
        )
    
    with col2:
        st.metric(
            label='⚠️ Avg ESG Risk',
            value=f'{avg_risk:.2f}',
        )
    
    with col3:
        st.metric(
            label='🔥 Controversy Score',
            value=f'{avg_controversy:.2f}',
        )
    
    with col4:
        st.metric(
            label='🚨 High Risk',
            value=f'{high_risk_count}',
        )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Advanced glassmorphic summary cards
    col5, col6 = st.columns(2)
    
    with col5:
        st.markdown(f'''
        <div class="glass-card" style="text-align: center;">
            <div style="display: flex; align-items: center; justify-content: center; margin-bottom: 1rem;">
                <span style="font-size: 2.5rem;">✅</span>
            </div>
            <h4 style="color: #10B981; margin: 0 0 0.5rem 0; font-size: 1rem; font-weight: 600;">Low Risk Companies</h4>
            <p style="color: #00E5A8; font-size: 2.5rem; font-weight: 900; margin: 0.5rem 0; letter-spacing: -0.02em;">{low_risk_count}</p>
            <p style="color: #9CA3AF; font-size: 0.875rem; margin: 0.5rem 0 0 0;">Companies with sustainable ESG practices</p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col6:
        st.markdown(f'''
        <div class="glass-card" style="text-align: center; animation: cardEnter 0.6s ease-out 0.2s both;">
            <div style="display: flex; align-items: center; justify-content: center; margin-bottom: 1rem;">
                <span style="font-size: 2.5rem;">🚨</span>
            </div>
            <h4 style="color: #EF4444; margin: 0 0 0.5rem 0; font-size: 1rem; font-weight: 600;">High Risk Companies</h4>
            <p style="color: #F87171; font-size: 2.5rem; font-weight: 900; margin: 0.5rem 0; letter-spacing: -0.02em;">{high_risk_count}</p>
            <p style="color: #9CA3AF; font-size: 0.875rem; margin: 0.5rem 0 0 0;">Companies requiring ESG improvement</p>
        </div>
        ''', unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Risk distribution cards
    col7, col8, col9 = st.columns(3)
    
    low_pct = (low_risk_count / total_companies * 100) if total_companies > 0 else 0
    high_pct = (high_risk_count / total_companies * 100) if total_companies > 0 else 0
    med_pct = 100 - low_pct - high_pct
    
    with col7:
        st.markdown(f'''
        <div class="glass-card-minimal" style="animation: cardEnter 0.6s ease-out 0.3s both;">
            <p style="color: #9CA3AF; margin: 0 0 0.5rem 0; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em;">Low Risk %</p>
            <p style="color: #10B981; font-size: 1.75rem; font-weight: 800; margin: 0;">{low_pct:.1f}%</p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col8:
        st.markdown(f'''
        <div class="glass-card-minimal" style="animation: cardEnter 0.6s ease-out 0.4s both;">
            <p style="color: #9CA3AF; margin: 0 0 0.5rem 0; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em;">Medium Risk %</p>
            <p style="color: #F59E0B; font-size: 1.75rem; font-weight: 800; margin: 0;">{med_pct:.1f}%</p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col9:
        st.markdown(f'''
        <div class="glass-card-minimal" style="animation: cardEnter 0.6s ease-out 0.5s both;">
            <p style="color: #9CA3AF; margin: 0 0 0.5rem 0; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em;">High Risk %</p>
            <p style="color: #EF4444; font-size: 1.75rem; font-weight: 800; margin: 0;">{high_pct:.1f}%</p>
        </div>
        ''', unsafe_allow_html=True)


def render_analytics(df: pd.DataFrame):
    """Render advanced analytics visualizations with modern styling."""
    st.markdown('''
    <div style="margin-bottom: 2rem;">
        <h2 style="margin: 0; font-size: 1.75rem; font-weight: 700;">
            <span style="font-size: 2rem; margin-right: 0.5rem;">📈</span>Advanced Analytics
        </h2>
        <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 0.95rem;">Comprehensive ESG metrics and correlations</p>
    </div>
    ''', unsafe_allow_html=True)

    # Correlation Heatmap
    st.markdown('<div style="margin-bottom: 1.5rem; animation: slideUp 0.6s ease-out;"><h3 style="margin: 0; color: #00E5A8; font-size: 1.1rem;">🔗 Feature Correlations</h3><p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.25rem;">Analyze relationships between ESG factors</p></div>', unsafe_allow_html=True)
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Distribution and Comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div style="margin-bottom: 1rem; animation: slideUp 0.6s ease-out 0.1s both;"><h3 style="margin: 0; color: #00E5A8; font-size: 1.1rem;">📊 Score Distribution</h3><p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.25rem;">ESG risk score frequency analysis</p></div>', unsafe_allow_html=True)
        st.plotly_chart(esg_score_distribution(df), use_container_width=True)
    
    with col2:
        st.markdown('<div style="margin-bottom: 1rem; animation: slideUp 0.6s ease-out 0.2s both;"><h3 style="margin: 0; color: #00E5A8; font-size: 1.1rem;">🏢 Sector Comparison</h3><p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.25rem;">ESG risk across different sectors</p></div>', unsafe_allow_html=True)
        st.plotly_chart(sector_esg_comparison(df), use_container_width=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Governance vs Environment
    st.markdown('<div style="margin-bottom: 1rem; animation: slideUp 0.6s ease-out 0.3s both;"><h3 style="margin: 0; color: #00E5A8; font-size: 1.1rem;">⚖️ Governance vs Environment</h3><p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.25rem;">Relationship between governance and environmental risks</p></div>', unsafe_allow_html=True)
    st.plotly_chart(governance_environment_scatter(df), use_container_width=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Top Companies and Controversy
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown('<div style="margin-bottom: 1rem; animation: slideUp 0.6s ease-out 0.4s both;"><h3 style="margin: 0; color: #00E5A8; font-size: 1.1rem;">🔴 Highest Risk Companies</h3><p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.25rem;">Top 10 companies with highest ESG risk scores</p></div>', unsafe_allow_html=True)
        st.plotly_chart(top_companies_by_esg(df), use_container_width=True)
    
    with col4:
        st.markdown('<div style="margin-bottom: 1rem; animation: slideUp 0.6s ease-out 0.5s both;"><h3 style="margin: 0; color: #00E5A8; font-size: 1.1rem;">⚠️ Controversy Levels</h3><p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.25rem;">Distribution of company controversies</p></div>', unsafe_allow_html=True)
        st.plotly_chart(controversy_level_analysis(df), use_container_width=True)


def render_feature_importance(model, df: pd.DataFrame):
    """Render feature importance and SHAP explainability analysis."""
    if model is not None:
        feature_cols = [
            'Environment Risk Score',
            'Governance Risk Score',
            'Social Risk Score',
            'Controversy Score',
            'ESG Risk Percentile',
            'Full Time Employees',
            'Sector_encoded',
            'Industry_encoded',
            'Controversy Level_encoded',
            'ESG Risk Level_encoded',
        ]
        feature_cols = [col for col in feature_cols if col in df.columns]

        st.markdown('''
        <div style="margin-bottom: 1.5rem;">
            <h3 style="margin: 0; color: #00E5A8; font-size: 1.25rem; font-weight: 600;">🔍 Feature Importance Analysis</h3>
            <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 0.875rem;">Which factors have the most impact on ESG risk predictions</p>
        </div>
        ''', unsafe_allow_html=True)
        
        st.plotly_chart(feature_importance_plot(model, feature_cols), use_container_width=True)

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        st.markdown('''
        <div style="margin-bottom: 1.5rem;">
            <h3 style="margin: 0; color: #00E5A8; font-size: 1.25rem; font-weight: 600;">⚙️ SHAP Explainability</h3>
            <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 0.875rem;">Deep dive into how machine learning model interprets ESG factors</p>
        </div>
        ''', unsafe_allow_html=True)
        
        with st.spinner('🔮 Computing SHAP values...'):
            explainer = shap.TreeExplainer(model)
            sample = df[feature_cols].sample(min(len(df), 200), random_state=42)
            shap_values = explainer.shap_values(sample)
            fig, ax = plt.subplots(figsize=(12, 6))
            plt.style.use('dark_background')
            shap.summary_plot(shap_values, sample, show=False)
            st.pyplot(fig, use_container_width=True)


def render_company_table(df: pd.DataFrame):
    """Render searchable company data table with modern styling."""
    st.markdown('''
    <div style="margin-bottom: 1.5rem;">
        <h3 style="margin: 0; color: #00E5A8; font-size: 1.25rem; font-weight: 600;">🔎 Company Search & Explorer</h3>
        <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 0.875rem;">Explore detailed ESG profiles for all S&P 500 companies</p>
    </div>
    ''', unsafe_allow_html=True)
    
    search_term = st.text_input(
        'Search companies',
        placeholder='🔍 Enter symbol or company name...',
        label_visibility='collapsed'
    )
    
    if search_term:
        mask = df['Symbol'].str.contains(search_term, case=False, na=False)
        if 'Name' in df.columns:
            mask |= df['Name'].str.contains(search_term, case=False, na=False)
        df = df[mask]

    display_cols = ['Symbol']
    if 'Name' in df.columns:
        display_cols.append('Name')
    display_cols += ['Sector', 'Industry', 'Total ESG Risk score', 'ESG Risk Level', 'Controversy Level']
    
    st.dataframe(
        df[display_cols].reset_index(drop=True),
        use_container_width=True,
        height=400,
    )


def render_prediction_interface(model):
    """Render premium prediction interface with modern input styling."""
    st.markdown('''
    <div style="margin-bottom: 1.5rem;">
        <h3 style="margin: 0; color: #00E5A8; font-size: 1.25rem; font-weight: 600;">🎯 ESG Risk Prediction</h3>
        <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 0.875rem;">Predict ESG risk score for any company profile</p>
    </div>
    ''', unsafe_allow_html=True)
    
    with st.form('prediction_form', border=False):
        st.markdown('''
        <div style="background: linear-gradient(135deg, rgba(26, 32, 44, 0.8), rgba(31, 41, 55, 0.6)); 
                    border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem;">
        ''', unsafe_allow_html=True)
        
        st.markdown('<div style="margin-bottom: 1rem;"><h4 style="color: #00E5A8; margin: 0;">Company Profile</h4></div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            sector = st.selectbox(
                'Sector',
                get_filter_values(data)['sector'],
                help='Select the company sector'
            )
            industry = st.selectbox(
                'Industry',
                get_filter_values(data)['industry'],
                help='Select the industry'
            )
        
        with col2:
            esg_level = st.selectbox(
                'ESG Risk Level',
                get_filter_values(data)['esg_level'],
                help='Current ESG risk classification'
            )
            controversy_level = st.selectbox(
                'Controversy Level',
                get_filter_values(data)['controversy_level'],
                help='Level of controversies'
            )

        st.markdown('<div style="margin: 1rem 0;"><h4 style="color: #00E5A8; margin: 0;">Risk Scores</h4></div>', unsafe_allow_html=True)
        
        col3, col4 = st.columns(2)
        with col3:
            env_score = st.number_input(
                'Environment Risk Score',
                min_value=0.0,
                max_value=100.0,
                value=10.0,
                step=0.1,
            )
            gov_score = st.number_input(
                'Governance Risk Score',
                min_value=0.0,
                max_value=100.0,
                value=6.0,
                step=0.1,
            )
            social_score = st.number_input(
                'Social Risk Score',
                min_value=0.0,
                max_value=100.0,
                value=8.0,
                step=0.1,
            )
        
        with col4:
            controversy_score = st.number_input(
                'Controversy Score',
                min_value=0.0,
                max_value=10.0,
                value=2.0,
                step=0.1,
            )
            percentile = st.number_input(
                'ESG Risk Percentile',
                min_value=0.0,
                max_value=100.0,
                value=50.0,
                step=1.0,
            )
            employees = st.number_input(
                'Full Time Employees',
                min_value=0,
                value=10000,
                step=100,
            )
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
        with col_btn1:
            submit = st.form_submit_button(
                '🚀 Predict Risk Score',
                use_container_width=True,
            )

    if submit:
        inputs = {
            'Sector': sector,
            'Industry': industry,
            'ESG Risk Level': esg_level,
            'Controversy Level': controversy_level,
            'Environment Risk Score': env_score,
            'Governance Risk Score': gov_score,
            'Social Risk Score': social_score,
            'Controversy Score': controversy_score,
            'ESG Risk Percentile': percentile,
            'Full Time Employees': employees,
        }
        
        with st.spinner('🔮 Generating prediction...'):
            prediction = predict_esg_risk(inputs)
        
        # Premium glowing result card with animation
        st.markdown(f'''
        <div class="glass-card-glow" style="text-align: center;">
            <p style="color: #9CA3AF; margin: 0 0 0.5rem 0; font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.05em; animation: slideUp 0.6s ease-out;">Predicted ESG Risk Score</p>
            <h2 style="margin: 0.5rem 0 0 0; font-size: 3.5rem; font-weight: 900; letter-spacing: -0.02em; animation: countUp 0.8s ease-out;">
                <span class="metric-accent">{prediction:.2f}</span>
            </h2>
            <p style="color: #9CA3AF; margin-top: 0.75rem; font-size: 0.875rem; animation: slideUp 0.8s ease-out 0.2s both;">Based on company profile and risk indicators</p>
        </div>
        ''', unsafe_allow_html=True)


def main():
    global data
    
    # Load custom CSS styling
    load_custom_css()
    
    # Load data and model
    data = load_data()
    model = load_model()

    # Main header
    st.markdown('''
    <div style="margin-bottom: 0.5rem;">
        <h1 style="margin: 0; font-size: 2.5rem; font-weight: 800; letter-spacing: -0.02em;">
            ESG Risk Analytics
        </h1>
        <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 1rem;">
            Premium enterprise dashboard for S&P 500 ESG intelligence
        </p>
    </div>
    ''', unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Sidebar filters
    st.sidebar.markdown('''
    <div style="margin-bottom: 1.5rem;">
        <h2 style="margin: 0; color: #00E5A8; font-size: 1.25rem; font-weight: 700;">🎚️ Dashboard Filters</h2>
    </div>
    ''', unsafe_allow_html=True)

    st.sidebar.markdown('<div style="margin-bottom: 1rem; padding-bottom: 1rem; border-bottom: 1px solid #374151;"><p style="color: #9CA3AF; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; margin: 0;">Company Classification</p></div>', unsafe_allow_html=True)
    
    sidebar_values = get_filter_values(data)
    selected_sector = st.sidebar.multiselect(
        'Sector',
        sidebar_values['sector'],
        help='Filter by company sector'
    )
    selected_industry = st.sidebar.multiselect(
        'Industry',
        sidebar_values['industry'],
        help='Filter by industry type'
    )

    st.sidebar.markdown('<div style="margin: 1.5rem 0; padding: 1rem 0; border-bottom: 1px solid #374151;"><p style="color: #9CA3AF; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; margin: 0;">ESG Metrics</p></div>', unsafe_allow_html=True)
    
    selected_esg_level = st.sidebar.multiselect(
        'ESG Risk Level',
        sidebar_values['esg_level'],
        help='Filter by ESG risk classification'
    )
    selected_controversy = st.sidebar.multiselect(
        'Controversy Level',
        sidebar_values['controversy_level'],
        help='Filter by controversy level'
    )

    st.sidebar.markdown('<div style="margin: 1.5rem 0; padding: 1rem 0; border-bottom: 1px solid #374151;"><p style="color: #9CA3AF; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; margin: 0;">Risk Score Range</p></div>', unsafe_allow_html=True)
    
    risk_min, risk_max = st.sidebar.slider(
        'Total ESG Risk Score',
        min_value=float(data['Total ESG Risk score'].min()),
        max_value=float(data['Total ESG Risk score'].max()),
        value=(float(data['Total ESG Risk score'].min()), float(data['Total ESG Risk score'].max())),
        help='Select the range of ESG risk scores to display'
    )

    # Apply filters
    filtered = filter_dataframe(data, selected_sector, selected_industry, selected_esg_level, selected_controversy, risk_min, risk_max)

    # Create tabs for different sections
    tabs = st.tabs([
        '📊 Overview',
        '📈 Analytics',
        '🏢 Companies',
        '🎯 Prediction',
        '⚙️ Explainability',
        '📋 Dataset',
    ])

    with tabs[0]:
        render_overview(filtered)

    with tabs[1]:
        render_analytics(filtered)

    with tabs[2]:
        render_company_table(filtered)

    with tabs[3]:
        render_prediction_interface(model)

    with tabs[4]:
        render_feature_importance(model, filtered)

    with tabs[5]:
        st.markdown('''
        <div style="margin-bottom: 1.5rem;">
            <h3 style="margin: 0; color: #00E5A8; font-size: 1.25rem; font-weight: 600;">📊 Dataset Information</h3>
            <p style="color: #9CA3AF; margin-top: 0.5rem; font-size: 0.875rem;">Raw ESG data from S&P 500 companies</p>
        </div>
        ''', unsafe_allow_html=True)
        
        st.markdown(f'''
        <div style="background: linear-gradient(135deg, rgba(26, 32, 44, 0.8), rgba(31, 41, 55, 0.6)); 
                    border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem;">
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
                <div>
                    <p style="color: #9CA3AF; margin: 0; font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.05em;">Total Records</p>
                    <p style="color: #00E5A8; margin: 0.5rem 0 0 0; font-size: 1.75rem; font-weight: 800;">{len(filtered):,}</p>
                </div>
                <div>
                    <p style="color: #9CA3AF; margin: 0; font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.05em;">Columns</p>
                    <p style="color: #00E5A8; margin: 0.5rem 0 0 0; font-size: 1.75rem; font-weight: 800;">{len(filtered.columns)}</p>
                </div>
            </div>
        </div>
        ''', unsafe_allow_html=True)
        
        st.markdown('**Dataset Preview**')
        st.dataframe(filtered.head(10), use_container_width=True)
        
        st.markdown('**Column Information**')
        col_info = pd.DataFrame({
            'Column': filtered.columns,
            'Type': [str(dtype) for dtype in filtered.dtypes],
            'Non-Null': [filtered[col].notna().sum() for col in filtered.columns],
            'Null': [filtered[col].isna().sum() for col in filtered.columns],
        })
        st.dataframe(col_info, use_container_width=True)


if __name__ == '__main__':
    main()
