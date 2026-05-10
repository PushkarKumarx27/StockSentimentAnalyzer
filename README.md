# SentimentIQ — Stock Pulse Analyzer

An end-to-end Data Science project that predicts stock price movements using sentiment analysis of Reddit discussions (r/wallstreetbets).

## 🚀 Live Demo
https://stocksentimentanalyzer-wmdjymtwrmjbrqjvfuu3xu.streamlit.app/

## 🛠️ Features
- **Data Pipeline**: Scrapes/Processes Reddit data and fetches Yahoo Finance stock prices.
- **NLP**: Uses VADER Sentiment Analysis to score social media titles.
- **Machine Learning**: XGBoost Classifier predicting next-day price direction.
- **UI**: Premium Fintech Dashboard built with Streamlit and Plotly.

## 📂 Project Structure
- `src/`: Data collection, sentiment analysis, and ML model training scripts.
- `dashboard/`: Streamlit application code and custom CSS.
- `data/processed/`: Contains the pre-trained model and processed datasets (Required for deployment).
- `requirements.txt`: Python dependencies.

## 🔧 Installation & Local Usage
1. Clone the repo: `git clone https://github.com/yourusername/StockSentimentAnalyzer.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the dashboard: `python -m streamlit run dashboard/app.py`

## ⚖️ License
This project is licensed under the MIT License - see the LICENSE file for details.
