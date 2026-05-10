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

# --- Ultra-Premium & Advanced Chat UI CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Global Base */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #080A0F;
        color: #E2E8F0;
    }

    /* Sidebar - Modern & Sleek */
    section[data-testid="stSidebar"] {
        background-color: #0B0E14 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Logo Styling */
    .logo-container {
        padding: 10px 0;
        text-align: center;
        margin-bottom: 10px;
    }
    .logo-text {
        font-size: 26px;
        font-weight: 800;
        background: linear-gradient(90deg, #00D395, #58A6FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1.5px;
    }

    /* Premium Metric Cards */
    [data-testid="stMetric"] {
        background: #11141B;
        border: 1px solid rgba(255, 255, 255, 0.03);
        padding: 24px !important;
        border-radius: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    [data-testid="stMetricValue"] > div { font-size: 32px !important; font-weight: 700 !important; }

    /* --- Chat UI Advanced Styling --- */
    .chat-bubble {
        padding: 14px 18px;
        border-radius: 18px;
        margin-bottom: 15px;
        font-size: 14px;
        line-height: 1.5;
        max-width: 85%;
        border: 1px solid rgba(255,255,255,0.05);
    }
    .user-bubble {
        background: #1E293B;
        color: #FFFFFF;
        margin-left: auto;
        border-bottom-right-radius: 4px;
    }
    .bot-bubble {
        background: #161B22;
        color: #E2E8F0;
        margin-right: auto;
        border-bottom-left-radius: 4px;
        border-left: 3px solid #00D395;
    }
    .bot-name {
        font-size: 10px;
        font-weight: 700;
        color: #00D395;
        text-transform: uppercase;
        margin-bottom: 4px;
        letter-spacing: 1px;
    }
    .chat-container-box {
        background: #0B0E14;
        border-radius: 20px;
        padding: 20px;
        border: 1px solid rgba(255,255,255,0.05);
        margin-top: 10px;
    }

    /* Custom Signal Cards */
    .signal-card {
        background: rgba(22, 27, 34, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 16px;
        border-radius: 14px;
        margin-bottom: 12px;
    }
    .badge-label {
        font-size: 9px;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 100px;
        text-transform: uppercase;
        margin-bottom: 8px;
        display: inline-block;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 5px; }
    ::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)

# --- Logic Engines ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/processed/final_stock_sentiment.csv')
        df['Date'] = pd.to_datetime(df['Date']).dt.date
        posts = pd.read_csv('data/processed/reddit_sentiment_posts.csv')
        posts['date'] = pd.to_datetime(posts['date']).dt.date
        return df, posts
    except: return None, None

def get_ai_insight(query, ticker, df, model):
    latest = df[df['Ticker'] == ticker].sort_values('Date').iloc[-1]
    sentiment = latest['avg_sentiment']
    count = int(latest['post_count'])
    
    # Simple NLP logic for better responses
    q = query.lower()
    if "mood" in q or "sentiment" in q or "how" in q:
        if sentiment > 0.2: mood = "extremely optimistic 🚀. Investors are shouting 'To the moon!'"
        elif sentiment > 0: mood = "generally positive. There's a steady bullish vibe."
        elif sentiment > -0.2: mood = "a bit cautious. Discussion is mixed with no clear lead."
        else: mood = "very fearful 📉. People are panicking or 'shorting' the stock."
        return f"The community mood for **{ticker}** is {mood} (Score: {sentiment:.2f})."
    
    if "predict" in q or "future" in q or "tomorrow" in q:
        pred = model.predict(latest[['avg_sentiment', 'post_count', 'sentiment_ma_5', 'daily_return']].values.reshape(1,-1))[0]
        prob = model.predict_proba(latest[['avg_sentiment', 'post_count', 'sentiment_ma_5', 'daily_return']].values.reshape(1,-1))[0][pred]
        dir_text = "UPWARD" if pred == 1 else "DOWNWARD"
        return f"My intelligence engine detects a **{dir_text}** momentum for tomorrow with **{prob:.1%} confidence**."
    
    if "volume" in q or "many" in q or "post" in q:
        return f"I've analyzed **{count} key discussions** on r/WallStreetBets for {ticker} in the last 24 hours."
    
    return f"I can tell you about {ticker}'s market mood, tomorrow's price prediction, or the volume of Reddit discussions. What's on your mind?"

# --- App Execution ---
df, posts = load_data()
model = joblib.load('data/processed/sentiment_model.pkl')

if df is not None:
    # --- Sidebar ---
    with st.sidebar:
        st.markdown('<div class="logo-container"><span class="logo-text">SENTIMENT.IQ</span></div>', unsafe_allow_html=True)
        
        ticker = st.selectbox("Market Asset", options=df['Ticker'].unique())
        date_range = st.date_input("Date Range", value=(df['Date'].max() - pd.Timedelta(days=30), df['Date'].max()))
        
        st.markdown("---")
        st.markdown("### 🤖 Intelligence Helper")
        
        if "messages" not in st.session_state:
            st.session_state.messages = [{"role": "bot", "content": f"Hi! I'm your AI Analyst. Need a summary of {ticker}?"}]

        # Chat Interface
        for msg in st.session_state.messages[-4:]:  # Show last 4 for focus
            b_type = "user-bubble" if msg['role'] == "user" else "bot-bubble"
            b_name = "" if msg['role'] == "user" else '<div class="bot-name">AI Assistant</div>'
            st.markdown(f'<div class="chat-bubble {b_type}">{b_name}{msg["content"]}</div>', unsafe_allow_html=True)
        
        chat_input = st.text_input("Type a question...", key="chat_box", placeholder="How's the mood?")
        if chat_input:
            st.session_state.messages.append({"role": "user", "content": chat_input})
            answer = get_ai_insight(chat_input, ticker, df, model)
            st.session_state.messages.append({"role": "bot", "content": answer})
            st.rerun()

    # --- Main Dashboard ---
    latest = df[df['Ticker'] == ticker].sort_values('Date').iloc[-1]
    
    st.markdown(f"<h1 style='letter-spacing:-1.5px; font-weight:800; font-size:42px;'>{ticker} Analytics</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#64748B; margin-top:-15px;'>Real-time Intelligence Hub • Updated: {latest['Date']}</p>", unsafe_allow_html=True)
    
    # Quick Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Market Sentiment", f"{latest['avg_sentiment']:.2f}")
    c2.metric("Projected Trend", "BULLISH 🚀" if latest['avg_sentiment'] > 0 else "BEARISH 📉")
    c3.metric("Social Volume", f"{int(latest['post_count'])} Posts")
    c4.metric("Daily Change", f"{latest['daily_return']:.2%}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts & Feed
    tab1, tab2 = st.tabs(["📊 Market Chart", "🔥 Social Signals"])
    
    with tab1:
        t_df = df[(df['Ticker'] == ticker) & (df['Date'] >= date_range[0]) & (df['Date'] <= date_range[1])]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=t_df['Date'], y=t_df['Adj Close'], name="Price", line=dict(color="#58A6FF", width=4)), secondary_y=False)
        fig.add_trace(go.Bar(x=t_df['Date'], y=t_df['avg_sentiment'], name="Sentiment", marker_color="#00D395", opacity=0.3), secondary_y=True)
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', margin=dict(l=0,r=0,t=0,b=0), showlegend=False, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        t_posts = posts[(posts['ticker'] == ticker) & (posts['date'] >= date_range[0]) & (posts['date'] <= date_range[1])]
        if t_posts.empty: st.info("No data available.")
        else:
            for _, row in t_posts.sort_values('sentiment_score', ascending=False).head(5).iterrows():
                b_color = "#00D395" if row['sentiment_score'] > 0 else "#FF4B4B"
                b_text = "Bullish" if row['sentiment_score'] > 0 else "Bearish"
                st.markdown(f"""
                <div class="signal-card">
                    <span class="badge-label" style="background: {b_color}22; color: {b_color}; border: 1px solid {b_color}44;">{b_text}</span>
                    <div style="font-weight:600; font-size:15px; margin-bottom:5px;">{row['title']}</div>
                    <div style="font-size:11px; color:#64748B;">Score: {row['sentiment_score']:.2f} • {row['date']}</div>
                </div>
                """, unsafe_allow_html=True)

    # Professional Footer
    st.markdown("<br><br><div style='text-align:center; color:#475569; font-size:11px; border-top:1px solid #1E293B; padding-top:20px;'>SENTIMENT.IQ • PROFESSIONAL AI ARCHITECTURE • [YOUR NAME]</div>", unsafe_allow_html=True)

else: st.error("Please run the data collector scripts first.")
