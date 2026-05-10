import pandas as pd
import numpy as np
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk

# Ensure the processed directory exists
PROCESSED_DATA_DIR = 'data/processed'
if not os.path.exists(PROCESSED_DATA_DIR):
    os.makedirs(PROCESSED_DATA_DIR)

def run_sentiment_analysis():
    """Runs VADER sentiment analysis on filtered reddit posts."""
    print("Starting sentiment analysis...")
    input_path = 'data/raw/filtered_reddit_posts.csv'
    
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found. Run src/data_collector.py first.")
        return None
    
    df = pd.read_csv(input_path)
    df['title'] = df['title'].fillna('')
    
    # Initialize VADER
    analyzer = SentimentIntensityAnalyzer()
    
    print("Calculating sentiment scores for titles...")
    # Get compound score
    df['sentiment_score'] = df['title'].apply(lambda x: analyzer.polarity_scores(x)['compound'])
    
    # Save the posts with sentiment scores
    output_path = os.path.join(PROCESSED_DATA_DIR, 'reddit_sentiment_posts.csv')
    df.to_csv(output_path, index=False)
    print(f"Sentiment analysis complete. Saved to {output_path}")
    return df

def aggregate_and_merge():
    """Aggregates daily sentiment and merges with stock returns."""
    print("Aggregating sentiment and merging with stock data...")
    
    # 1. Load sentiment data
    sentiment_df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'reddit_sentiment_posts.csv'))
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.date
    
    # 2. Aggregate: Mean sentiment and count of posts per day/ticker
    daily_sentiment = sentiment_df.groupby(['date', 'ticker']).agg(
        avg_sentiment=('sentiment_score', 'mean'),
        post_count=('sentiment_score', 'count')
    ).reset_index()
    
    # 3. Load stock prices
    stock_df = pd.read_csv('data/raw/stock_prices.csv')
    stock_df['Date'] = pd.to_datetime(stock_df['Date']).dt.date
    stock_df = stock_df.sort_values(['Ticker', 'Date'])
    
    # 4. Calculate daily returns for each ticker
    print("Calculating daily returns...")
    stock_df['daily_return'] = stock_df.groupby('Ticker')['Adj Close'].pct_change()
    
    # 5. Create Target: Predict tomorrow's direction (1 if UP, 0 if DOWN)
    # We shift the daily return of the NEXT day to the CURRENT row
    stock_df['next_day_return'] = stock_df.groupby('Ticker')['daily_return'].shift(-1)
    stock_df['target'] = (stock_df['next_day_return'] > 0).astype(int)
    
    # 6. Merge sentiment with stock data
    # Note: Stock data is on 'Date', Sentiment data is on 'date'
    merged_df = pd.merge(
        stock_df, 
        daily_sentiment, 
        left_on=['Date', 'Ticker'], 
        right_on=['date', 'ticker'], 
        how='left'
    )
    
    # Fill missing sentiment with 0 (no posts = neutral sentiment)
    merged_df['avg_sentiment'] = merged_df['avg_sentiment'].fillna(0)
    merged_df['post_count'] = merged_df['post_count'].fillna(0)
    
    # 7. Add rolling features (5-day moving average of sentiment)
    merged_df['sentiment_ma_5'] = merged_df.groupby('Ticker')['avg_sentiment'].transform(lambda x: x.rolling(window=5, min_periods=1).mean())
    
    # 8. Clean up: Drop rows where we don't have a target (the last day) or returns (the first day)
    merged_df = merged_df.dropna(subset=['daily_return', 'next_day_return'])
    
    # Final output
    output_path = os.path.join(PROCESSED_DATA_DIR, 'final_stock_sentiment.csv')
    merged_df.to_csv(output_path, index=False)
    print(f"Data aggregation and merging complete. Final dataset shape: {merged_df.shape}")
    print(f"Final dataset saved to {output_path}")

if __name__ == "__main__":
    sentiment_df = run_sentiment_analysis()
    if sentiment_df is not None:
        aggregate_and_merge()
