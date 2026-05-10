import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(
    page_title="SentimentIQ — Premium Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Ultra-Premium CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Global Base */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #080A0F; /* Deeper midnight */
        color: #E2E8F0;
    }

    /* Transparent Header */
    [data-testid="stHeader"] {
        background-color: rgba(0,0,0,0);
        backdrop-filter: blur(10px);
    }

    /* Sidebar - Modern & Sleek */
    section[data-testid="stSidebar"] {
        background-color: #0B0E14;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Premium Metric Cards with Glow */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #12161F 0%, #0B0E14 100%);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 24px !important;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    [data-testid="stMetric"]:hover {
        border-color: #00D395;
        box-shadow: 0 0 20px rgba(0, 211, 149, 0.2);
        transform: translateY(-5px);
    }
    [data-testid="stMetricValue"] > div {
        font-size: 36px !important;
        font-weight: 700 !important;
        letter-spacing: -1px;
    }
    [data-testid="stMetricLabel"] > div {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Logo Styling */
    .logo-container {
        padding: 20px 0;
        text-align: center;
        margin-bottom: 20px;
    }
    .logo-text {
        font-size: 24px;
        font-weight: 700;
        background: linear-gradient(90deg, #00D395, #58A6FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px;
    }

    /* Post Cards - Glassmorphism */
    .post-card {
        background: rgba(22, 27, 34, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 15px;
        transition: 0.3s;
    }
    .post-card:hover {
        background: rgba(22, 27, 34, 0.9);
        border-color: rgba(255, 255, 255, 0.2);
    }

    /* Sentiment Badges */
    .badge {
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        display: inline-block;
        margin-bottom: 8px;
    }
    .badge-bull { background: rgba(0, 211, 149, 0.15); color: #00D395; border: 1px solid rgba(0, 211, 149, 0.3); }
    .badge-bear { background: rgba(255, 75, 75, 0.15); color: #FF4B4B; border: 1px solid rgba(255, 75, 75, 0.3); }

    /* Custom Scrollbar */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: #080A0F; }
    ::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: #334155; }
    
    /* Main Title Styling */
    .hero-title {
        font-size: 42px;
        font-weight: 800;
        letter-spacing: -2px;
        margin-bottom: 0px;
        background: linear-gradient(180deg, #FFFFFF 0%, #94A3B8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Data Engine ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/processed/final_stock_sentiment.csv')
        df['Date'] = pd.to_datetime(df['Date']).dt.date
        posts = pd.read_csv('data/processed/reddit_sentiment_posts.csv')
        posts['date'] = pd.to_datetime(posts['date']).dt.date
        return df, posts
    except:
        return None, None

df, posts = load_data()
model = joblib.load('data/processed/sentiment_model.pkl')

if df is not None:
    # --- Sidebar ---
    with st.sidebar:
        st.markdown('<div class="logo-container"><span class="logo-text">SENTIMENT.IQ</span></div>', unsafe_allow_html=True)
        
        ticker = st.selectbox("Financial Asset", options=df['Ticker'].unique(), index=0)
        
        st.markdown("### Timeframe")
        date_range = st.date_input(
            "",
            value=(df['Date'].max() - pd.Timedelta(days=45), df['Date'].max()),
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("#### Intelligence Engine")
        st.caption("Model: XGB-Classifier v2")
        st.caption("Signals: r/WallStreetBets")
        
        if st.button("Refresh Data", use_container_width=True):
            st.rerun()

    # --- Header Section ---
    st.markdown(f'<h1 class="hero-title">{ticker} Pulse</h1>', unsafe_allow_html=True)
    st.markdown(f'<p style="color: #64748B; font-size: 16px; margin-top: -10px;">Deep Intelligence Analysis • {date_range[0]} — {date_range[1]}</p>', unsafe_allow_html=True)

    # --- Top Intelligence Metrics ---
    latest_data = df[df['Ticker'] == ticker].sort_values('Date').iloc[-1]
    features = ['avg_sentiment', 'post_count', 'sentiment_ma_5', 'daily_return']
    pred_input = latest_data[features].values.reshape(1, -1)
    prediction = model.predict(pred_input)[0]
    confidence = model.predict_proba(pred_input)[0][prediction]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Net Sentiment", f"{latest_data['avg_sentiment']:.2f}")
    with m2:
        sig = "BULLISH" if prediction == 1 else "BEARISH"
        st.metric("AI Projection", sig)
    with m3:
        st.metric("Model Confidence", f"{confidence:.1%}")
    with m4:
        st.metric("Social Velocity", f"{int(latest_data['post_count'])} posts")

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Analysis Center ---
    col_chart, col_feed = st.columns([2.2, 1])

    with col_chart:
        st.markdown("### Market Momentum")
        ticker_df = df[(df['Ticker'] == ticker) & (df['Date'] >= date_range[0]) & (df['Date'] <= date_range[1])].sort_values('Date')
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Glow Effect Price Line
        fig.add_trace(
            go.Scatter(
                x=ticker_df['Date'], y=ticker_df['Adj Close'],
                name="Price",
                line=dict(color="#58A6FF", width=4),
                fill='tozeroy',
                fillcolor='rgba(88, 166, 255, 0.05)'
            ),
            secondary_y=False
        )
        
        # Neon Sentiment Bar
        fig.add_trace(
            go.Bar(
                x=ticker_df['Date'], y=ticker_df['avg_sentiment'],
                name="Sentiment",
                marker_color="#00D395",
                opacity=0.6,
                marker_line_width=0
            ),
            secondary_y=True
        )

        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=0, r=0, t=10, b=0),
            hovermode="x unified",
            showlegend=False,
            xaxis=dict(showgrid=False, color="#475569"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.03)", color="#475569"),
            yaxis2=dict(showgrid=False, zeroline=False)
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    with col_feed:
        st.markdown("### Signal Feed")
        ticker_posts = posts[(posts['ticker'] == ticker) & (posts['date'] >= date_range[0]) & (posts['date'] <= date_range[1])]
        
        if ticker_posts.empty:
            st.info("Searching for signals...")
        else:
            top_signals = ticker_posts.sort_values('sentiment_score', key=abs, ascending=False).head(6)
            for _, row in top_signals.iterrows():
                badge_style = "badge-bull" if row['sentiment_score'] > 0 else "badge-bear"
                badge_label = "Bullish" if row['sentiment_score'] > 0 else "Bearish"
                
                st.markdown(f"""
                <div class="post-card">
                    <div class="badge {badge_style}">{badge_label}</div>
                    <div style="font-size: 14px; font-weight: 500; color: #F1F5F9;">{row['title']}</div>
                    <div style="font-size: 11px; color: #64748B; margin-top: 8px;">
                        Score: {row['sentiment_score']:.2f} • {row['date']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # --- Footer ---
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="border-top: 1px solid rgba(255,255,255,0.05); padding-top: 20px; text-align: center; color: #475569; font-size: 12px;">
            SENTIMENT.IQ INTEL ENGINE © 2026 • PORTFOLIO PROJECT BY [YOUR NAME]<br>
            <span style="letter-spacing: 2px;">AUTHENTIC HUMAN-DESIGNED DATA ARCHITECTURE</span>
        </div>
        """, 
        unsafe_allow_html=True
    )
else:
    st.error("Engine failure: Analysis files missing. Please run core scripts.")
