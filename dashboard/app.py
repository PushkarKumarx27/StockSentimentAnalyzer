import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(
    page_title="SentimentIQ | Alpha Intelligence",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- THE "MASTERWORK" CSS: ULTRA-PREMIUM FINTECH ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

    /* Base Architecture */
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
        background-color: #05070A !important;
        color: #F8FAFC;
    }

    /* Hide Default UI */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }

    /* Glassmorphic Sidebar */
    section[data-testid="stSidebar"] {
        background-color: rgba(10, 14, 23, 0.8) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Floating Metric Cards with Neon Glow */
    [data-testid="stMetric"] {
        background: rgba(17, 25, 40, 0.75);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 24px;
        padding: 30px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.8);
        transition: 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }
    [data-testid="stMetric"]:hover {
        transform: scale(1.02);
        border-color: #00FFB2;
        box-shadow: 0 0 25px rgba(0, 255, 178, 0.15);
    }
    [data-testid="stMetricValue"] > div {
        font-size: 42px !important;
        font-weight: 700 !important;
        background: linear-gradient(180deg, #FFFFFF 0%, #94A3B8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* THE CHATBOT - PRO EVOLUTION */
    .chat-bubble {
        padding: 16px 20px;
        border-radius: 20px;
        margin-bottom: 12px;
        font-size: 14px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .user-msg {
        background: rgba(88, 166, 255, 0.1);
        color: #58A6FF;
        margin-left: 20px;
        border-bottom-right-radius: 4px;
    }
    .bot-msg {
        background: rgba(0, 255, 178, 0.05);
        color: #E2E8F0;
        margin-right: 20px;
        border-bottom-left-radius: 4px;
        border-left: 2px solid #00FFB2;
    }

    /* Signal Cards */
    .signal-tile {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 15px;
        transition: 0.3s;
    }
    .signal-tile:hover {
        background: rgba(255, 255, 255, 0.05);
    }

    /* Logo Gradient */
    .brand {
        font-size: 32px;
        font-weight: 800;
        background: linear-gradient(135deg, #00FFB2 0%, #17EAD9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -2px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Back-end Loaders ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/processed/final_stock_sentiment.csv')
        df['Date'] = pd.to_datetime(df['Date']).dt.date
        posts = pd.read_csv('data/processed/reddit_sentiment_posts.csv')
        posts['date'] = pd.to_datetime(posts['date']).dt.date
        return df, posts
    except: return None, None

def ai_brain(query, ticker, df, model):
    latest = df[df['Ticker'] == ticker].sort_values('Date').iloc[-1]
    q = query.lower()
    if "mood" in q or "sentiment" in q:
        s = latest['avg_sentiment']
        mood = "BULLISH 🚀" if s > 0 else "BEARISH 📉"
        return f"Current **{ticker}** pulse is **{mood}** ({s:.2f}). Retail investors are leaning towards {'buying' if s > 0 else 'selling'}."
    if "predict" in q or "tomorrow" in q:
        pred = model.predict(latest[['avg_sentiment', 'post_count', 'sentiment_ma_5', 'daily_return']].values.reshape(1,-1))[0]
        prob = model.predict_proba(latest[['avg_sentiment', 'post_count', 'sentiment_ma_5', 'daily_return']].values.reshape(1,-1))[0][pred]
        return f"AI Engine predicts an **{'UPWARD' if pred == 1 else 'DOWNWARD'}** move with **{prob:.1%}** confidence."
    return "I can analyze sentiment scores, predict directions, or count Reddit volume. Try: 'What is the mood?'"

df, posts = load_data()
model = joblib.load('data/processed/sentiment_model.pkl')

if df is not None:
    # --- Sidebar Architecture ---
    with st.sidebar:
        st.markdown('<div class="brand">SENTIMENT.IQ</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#64748B; font-size:12px; margin-top:-10px;">PRO ALPHA TERMINAL</p>', unsafe_allow_html=True)
        
        ticker = st.selectbox("", options=df['Ticker'].unique(), label_visibility="collapsed")
        
        st.markdown("### 🤖 Intelligence")
        if "messages" not in st.session_state:
            st.session_state.messages = [{"role": "bot", "content": f"Ready for {ticker} analysis."}]
        
        for msg in st.session_state.messages[-3:]:
            clss = "user-msg" if msg['role'] == "user" else "bot-msg"
            st.markdown(f'<div class="chat-bubble {clss}">{msg["content"]}</div>', unsafe_allow_html=True)
        
        cin = st.text_input("Consult AI...", key="chat_input", placeholder="Ask something...")
        if cin:
            st.session_state.messages.append({"role": "user", "content": cin})
            st.session_state.messages.append({"role": "bot", "content": ai_brain(cin, ticker, df, model)})
            st.rerun()

    # --- Hero Section ---
    latest = df[df['Ticker'] == ticker].sort_values('Date').iloc[-1]
    st.markdown(f"<h1 style='font-size:64px; font-weight:800; margin-bottom:0;'>{ticker} Intelligence</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#64748B; font-size:20px;'>{latest['Date']} • Neural Sentiment & Market Flow</p>", unsafe_allow_html=True)

    # Glass Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Neural Score", f"{latest['avg_sentiment']:.2f}")
    m2.metric("Market Signal", "LONG" if latest['avg_sentiment'] > 0 else "SHORT")
    m3.metric("Social Pulse", f"{int(latest['post_count'])}")
    m4.metric("Volatility", f"{latest['daily_return']:.2%}")

    # Analysis Center
    st.markdown("<br>", unsafe_allow_html=True)
    tab_chart, tab_feed = st.tabs(["[ ARCHITECTURE ]", "[ SIGNALS ]"])
    
    with tab_chart:
        t_df = df[(df['Ticker'] == ticker)].tail(60)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=t_df['Date'], y=t_df['Adj Close'], name="Price", line=dict(color="#FFFFFF", width=3)), secondary_y=False)
        fig.add_trace(go.Bar(x=t_df['Date'], y=t_df['avg_sentiment'], name="Sentiment", marker_color="#00FFB2", opacity=0.3), secondary_y=True)
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', margin=dict(l=0,r=0,t=0,b=0), showlegend=False, hovermode="x unified", xaxis=dict(gridcolor="#1E293B"), yaxis=dict(gridcolor="#1E293B"))
        st.plotly_chart(fig, use_container_width=True)

    with tab_feed:
        t_posts = posts[(posts['ticker'] == ticker)].tail(10)
        for _, row in t_posts.iterrows():
            st.markdown(f"""
            <div class="signal-tile">
                <div style="font-size:11px; color:#00FFB2; font-weight:700;">LIVE FEED</div>
                <div style="font-weight:600; font-size:16px; margin-top:5px;">{row['title']}</div>
                <div style="font-size:12px; color:#64748B; margin-top:8px;">Signal: {row['sentiment_score']:.2f} • {row['date']}</div>
            </div>
            """, unsafe_allow_html=True)

    # Footer
    st.markdown("<br><br><div style='text-align:center; color:#1E293B; font-size:10px; letter-spacing:3px;'>SENTIMENT.IQ • ALPHA V1 • [YOUR NAME]</div>", unsafe_allow_html=True)

else: st.error("System Offline.")
