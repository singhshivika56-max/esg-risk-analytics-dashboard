import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as snsv 
import matplotlib.pyplot as plt
import os
import shap

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ASSETS_DIR = os.path.join(ROOT_DIR, 'assets')

# Custom color scheme
DARK_BG = '#0B1020'
SECONDARY_BG = '#111827'
CARD_BG = '#1A202C'
ACCENT_PRIMARY = '#00E5A8'
ACCENT_SECONDARY = '#3B82F6'
TEXT_PRIMARY = '#F9FAFB'
TEXT_MUTED = '#9CA3AF'

# Plotly template configuration
PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=SECONDARY_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_PRIMARY, family='Arial, sans-serif', size=12),
        margin=dict(l=60, r=60, t=80, b=60),
        hovermode='closest',
    )
)


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    numeric_df = df.select_dtypes(include=['number'])
    corr = numeric_df.corr()
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale='Viridis',
        title='<b>ESG Numeric Feature Correlation Heatmap</b>',
        width=900,
        height=700,
        labels=dict(color='Correlation'),
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=18, color=ACCENT_PRIMARY),
        ),
        coloraxis_colorbar=dict(
            title='Correlation',
            thickness=20,
            len=0.7,
            tickcolor=TEXT_MUTED,
        ),
    )
    fig.update_xaxes(tickfont=dict(size=11, color=TEXT_MUTED))
    fig.update_yaxes(tickfont=dict(size=11, color=TEXT_MUTED))
    return fig


def esg_score_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x='Total ESG Risk score',
        nbins=40,
        title='<b>Distribution of Total ESG Risk Scores</b>',
        marginal='box',
        color_discrete_sequence=[ACCENT_PRIMARY],
        labels={'Total ESG Risk score': 'ESG Risk Score', 'count': 'Frequency'},
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=18, color=ACCENT_PRIMARY),
        ),
        yaxis_title='Frequency',
        xaxis_title='ESG Risk Score',
        hovermode='x unified',
        bargap=0.1,
    )
    fig.update_traces(marker_line_color=ACCENT_SECONDARY, marker_line_width=1.5)
    return fig


def sector_esg_comparison(df: pd.DataFrame) -> go.Figure:
    fig = px.box(
        df,
        x='Sector',
        y='Total ESG Risk score',
        color='Sector',
        title='<b>Sector-wise ESG Risk Comparison</b>',
        points='all',
        width=1000,
        height=600,
        labels={'Total ESG Risk score': 'ESG Risk Score'},
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=18, color=ACCENT_PRIMARY),
        ),
        showlegend=False,
        xaxis_tickangle=-45,
        yaxis_title='ESG Risk Score',
        xaxis_title='Sector',
    )
    fig.update_xaxes(tickfont=dict(size=10, color=TEXT_MUTED))
    fig.update_yaxes(tickfont=dict(size=10, color=TEXT_MUTED))
    return fig


def governance_environment_scatter(df: pd.DataFrame) -> go.Figure:
    hover_cols = ['Symbol', 'Total ESG Risk score']
    if 'Name' in df.columns:
        hover_cols.insert(1, 'Name')

    fig = px.scatter(
        df,
        x='Governance Risk Score',
        y='Environment Risk Score',
        color='Sector',
        size='Social Risk Score',
        hover_data=hover_cols,
        title='<b>Governance vs Environment Risk by Sector</b>',
        width=900,
        height=650,
        labels={
            'Governance Risk Score': 'Governance Risk',
            'Environment Risk Score': 'Environment Risk',
        },
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=18, color=ACCENT_PRIMARY),
        ),
        hovermode='closest',
    )
    fig.update_traces(marker=dict(line=dict(width=1, color=TEXT_MUTED), opacity=0.8))
    return fig


def top_companies_by_esg(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    select_cols = ['Symbol', 'Total ESG Risk score']
    if 'Name' in df.columns:
        select_cols.insert(1, 'Name')
    top_df = df.nlargest(top_n, 'Total ESG Risk score')[select_cols]
    
    fig = px.bar(
        top_df[::-1],
        x='Total ESG Risk score',
        y='Symbol',
        orientation='h',
        color='Total ESG Risk score',
        title=f'<b>Top {top_n} Companies by ESG Risk Score</b>',
        color_continuous_scale='Reds',
        width=900,
        height=500,
        labels={'Total ESG Risk score': 'ESG Risk Score', 'Symbol': 'Company'},
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=18, color=ACCENT_PRIMARY),
        ),
        xaxis_title='ESG Risk Score',
        yaxis_title='Company Symbol',
        coloraxis_colorbar=dict(
            title='Risk Score',
            thickness=15,
            len=0.7,
        ),
    )
    fig.update_yaxes(tickfont=dict(size=10, color=TEXT_MUTED))
    fig.update_xaxes(tickfont=dict(size=10, color=TEXT_MUTED))
    return fig


def controversy_level_analysis(df: pd.DataFrame) -> go.Figure:
    grouped = df.groupby('Controversy Level', dropna=False)['Symbol'].count().reset_index()
    grouped.columns = ['Controversy Level', 'Company Count']
    
    # Define colors for controversy levels
    color_map = {
        'Low': '#10B981',
        'Medium': '#F59E0B',
        'High': '#EF4444',
    }
    colors = [color_map.get(level, ACCENT_PRIMARY) for level in grouped['Controversy Level']]
    
    fig = px.bar(
        grouped,
        x='Controversy Level',
        y='Company Count',
        title='<b>Controversy Level Distribution</b>',
        width=900,
        height=500,
        labels={'Company Count': 'Number of Companies', 'Controversy Level': 'Controversy Level'},
    )
    fig.update_traces(marker_color=colors, marker_line_color=TEXT_MUTED, marker_line_width=1.5)
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=18, color=ACCENT_PRIMARY),
        ),
        showlegend=False,
        xaxis_tickangle=-30,
        yaxis_title='Number of Companies',
        xaxis_title='Controversy Level',
    )
    fig.update_xaxes(tickfont=dict(size=11, color=TEXT_MUTED))
    fig.update_yaxes(tickfont=dict(size=11, color=TEXT_MUTED))
    return fig


def feature_importance_plot(model, feature_names: list) -> go.Figure:
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = abs(model.coef_)
    else:
        raise AttributeError('Model does not expose feature importances or coefficients.')

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances,
    }).sort_values('importance', ascending=True)

    fig = px.bar(
        importance_df,
        x='importance',
        y='feature',
        orientation='h',
        title='<b>Feature Importance for ESG Risk Prediction</b>',
        width=900,
        height=600,
        color='importance',
        color_continuous_scale='Blues',
        labels={'importance': 'Importance Score', 'feature': 'Feature'},
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(
            x=0.5,
            xanchor='center',
            font=dict(size=18, color=ACCENT_PRIMARY),
        ),
        xaxis_title='Importance Score',
        yaxis_title='Feature',
        coloraxis_colorbar=dict(
            title='Score',
            thickness=15,
            len=0.7,
        ),
    )
    fig.update_yaxes(tickfont=dict(size=10, color=TEXT_MUTED))
    fig.update_xaxes(tickfont=dict(size=10, color=TEXT_MUTED))
    return fig


def shap_summary_plot(model, X: pd.DataFrame, save_path: str = None):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    plt.figure(figsize=(10, 7))
    plt.style.use('dark_background')
    shap.summary_plot(shap_values, X, show=False)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=220)
        plt.close()
    fig = plt.gcf()
    return fig
