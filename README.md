# SentimentIQ — Stock Pulse Analyzer 📈

### 💡 What is it?
SentimentIQ is a professional-grade fintech intelligence tool that bridges the gap between **social media sentiment** and **stock market performance**. It captures the "voice of the retail investor" from Reddit's r/wallstreetbets and analyzes it using Machine Learning to predict short-term price movements for major stocks like AAPL, TSLA, and AMZN.

<<<<<<< HEAD
### 🎯 What problem does it solve?
Retail trading is often driven by "hype" and social momentum, which moves faster than traditional financial reports. Individual investors often struggle to:
1. **Filter through the noise**: Processing thousands of daily posts manually is impossible.
2. **Quantify "Hype"**: How do you turn a thousands of comments into a single "Bullish" or "Bearish" score?
3. **Connect the Dots**: It's hard to see if a spike in social discussion actually correlates with a price drop or gain the next day.
=======
## 🚀 Live Demo
https://stocksentimentanalyzer-wmdjymtwrmjbrqjvfuu3xu.streamlit.app/
>>>>>>> 09cc2cd9d7cdd82acf323b9a3cb04bf25650c637

**SentimentIQ automates this entire process**, giving users a quantified, data-driven view of market "mood."

### 🚀 Why should I use it?
- **Competitive Edge**: Gain insights into retail investor psychology that aren't visible on a standard price chart.
- **Explainable AI**: Instead of just giving a prediction, it shows you the *Top Bullish and Bearish Headlines* so you can understand *why* the market is feeling a certain way.
- **Real-Time Signals**: The tool calculates a "Confidence Score" for each prediction, helping you decide how much weight to give the AI's signal.

### ⚙️ How does it work?
1. **Data Ingestion**: The system extracts historical posts from Reddit (NLP source) and live financial data from Yahoo Finance.
2. **NLP Architecture**: Each headline is processed through the **VADER (Valence Aware Dictionary and sEntiment Reasoner)** engine, which scores every word for emotional intensity.
3. **Aggregation & Engineering**: The scores are averaged daily and combined with technical market indicators (like daily returns and 5-day rolling averages).
4. **Machine Learning**: An **XGBoost Classifier** (Gradient Boosting) analyzes these patterns to learn which sentiment signals historically lead to "Up" or "Down" days.
5. **Interactive Visualization**: A high-end Streamlit dashboard presents this complex data through interactive Plotly charts and glassmorphic UI components.

