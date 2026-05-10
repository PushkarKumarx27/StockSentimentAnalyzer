import pandas as pd
import yfinance as yf
import os
from datetime import datetime

# Define tickers of interest
TICKERS = ['AAPL', 'TSLA', 'AMZN']
REDDIT_DATA_PATH = 'data/r_wallstreetbets_posts.csv/r_wallstreetbets_posts.csv'
RAW_DATA_DIR = 'data/raw'

def load_and_filter_reddit_data():
    """Loads Reddit data and filters for specific stock tickers."""
    print(f"Loading Reddit data from {REDDIT_DATA_PATH}...")
    try:
        df = pd.read_csv(REDDIT_DATA_PATH)
        
        # Convert timestamp
        df['created_utc'] = pd.to_datetime(df['created_utc'], unit='s')
        df['date'] = df['created_utc'].dt.date
        
        # Filtering logic: Look for ticker symbols in the title
        # We'll create a regex pattern like '\b(AAPL|TSLA|AMZN)\b'
        pattern = r'\b(' + '|'.join(TICKERS) + r')\b'
        
        print("Filtering posts for specific tickers...")
        # Fill NaN titles just in case
        df['title'] = df['title'].fillna('')
        filtered_df = df[df['title'].str.contains(pattern, case=False, na=False)].copy()
        
        # Tag which ticker the post is about (can be multiple, but we'll take the first match for simplicity)
        def extract_ticker(text):
            for ticker in TICKERS:
                if ticker.lower() in text.lower():
                    return ticker
            return None

        filtered_df['ticker'] = filtered_df['title'].apply(extract_ticker)
        
        # Save filtered data
        output_path = os.path.join(RAW_DATA_DIR, 'filtered_reddit_posts.csv')
        filtered_df.to_csv(output_path, index=False)
        print(f"Filtered Reddit data saved to {output_path}. Shape: {filtered_df.shape}")
        return filtered_df
    
    except FileNotFoundError:
        print(f"Error: {REDDIT_DATA_PATH} not found. Please ensure the Kaggle dataset is in the correct folder.")
        return None
    except Exception as e:
        print(f"An error occurred while processing Reddit data: {e}")
        return None

def fetch_stock_data():
    """Fetches historical stock prices using yfinance."""
    print(f"Fetching historical data for {TICKERS}...")
    try:
        # Disable caching to avoid "database is locked" errors
        import yfinance as yf
        yf.set_tz_cache_location("/tmp/yf_cache") # Redirect cache or use dummy path
        
        # We need a date range. Let's look at the Reddit data range or default to last 2 years
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = '2020-01-01'
        
        # Download each ticker individually to be more robust
        all_data = []
        for ticker in TICKERS:
            print(f"Downloading {ticker}...")
            # Use auto_adjust=True to handle cases where Adj Close might be missing
            df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
            if not df.empty:
                # After auto_adjust=True, 'Close' is the adjusted close
                df = df.reset_index()
                df['Ticker'] = ticker
                # yfinance can return a MultiIndex if downloaded weirdly; flatten it if so
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                # Check for 'Close' or 'Adj Close'
                close_col = 'Close' if 'Close' in df.columns else 'Adj Close'
                df = df[['Date', close_col, 'Ticker']]
                df.columns = ['Date', 'Adj Close', 'Ticker']
                all_data.append(df)
            else:
                print(f"Warning: No data found for {ticker}")
        
        if not all_data:
            print("Error: No stock data downloaded at all.")
            return None
            
        stock_data = pd.concat(all_data)
        
        # Ensure correct column order
        stock_data = stock_data[['Date', 'Ticker', 'Adj Close']]
        
        output_path = os.path.join(RAW_DATA_DIR, 'stock_prices.csv')
        stock_data.to_csv(output_path, index=False)
        print(f"Stock price data saved to {output_path}.")
        return stock_data
    
    except Exception as e:
        print(f"An error occurred while fetching stock data: {e}")
        return None

if __name__ == "__main__":
    # Create raw data directory if it doesn't exist
    if not os.path.exists(RAW_DATA_DIR):
        os.makedirs(RAW_DATA_DIR)
        
    reddit_df = load_and_filter_reddit_data()
    if reddit_df is not None:
        stock_df = fetch_stock_data()
        print("\nStep 1 & 2 complete: Data Collected successfully.")
    else:
        print("\nData collection failed. Please check the errors above.")
