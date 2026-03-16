import yfinance as yf
import pandas as pd
import numpy as np

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gains = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    losses = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gains / losses
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_macd(series: pd.Series, short_window: int = 12, long_window: int = 26, signal_window: int = 9):
    ema_short = series.ewm(span=short_window, adjust=False).mean()
    ema_long = series.ewm(span=long_window, adjust=False).mean()
    macd = ema_short - ema_long
    signal = macd.ewm(span=signal_window, adjust=False).mean()
    return macd, signal

def compute_bollinger_bands(series: pd.Series, window: int = 20, num_std: int = 2):
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    upper_band = rolling_mean + (rolling_std * num_std)
    lower_band = rolling_mean - (rolling_std * num_std)
    return upper_band, lower_band

def compute_stochastic(high_series: pd.Series, low_series: pd.Series, close_series: pd.Series,
                       k_window: int = 14, d_window: int = 3):
    """
    Stokastik Osilatör:
      %K = 100 * (Close - LowestLow) / (HighestHigh - LowestLow)
      %D = %K'nin hareketli ortalaması
    """
    lowest_low = low_series.rolling(window=k_window).min()
    highest_high = high_series.rolling(window=k_window).max()
    stoch_k = 100 * ((close_series - lowest_low) / (highest_high - lowest_low))
    stoch_d = stoch_k.rolling(window=d_window).mean()
    return stoch_k, stoch_d

def compute_atr(high_series: pd.Series, low_series: pd.Series, close_series: pd.Series, period: int = 14):
    """
    ATR (Average True Range):
      TR = max(High-Low, abs(High - PrevClose), abs(Low - PrevClose))
      ATR = rolling mean of TR
    """
    prev_close = close_series.shift(1)
    tr1 = high_series - low_series
    tr2 = (high_series - prev_close).abs()
    tr3 = (low_series - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

def create_label(df: pd.DataFrame, horizon: int = 5) -> pd.Series:
    future_price = df['Close'].shift(-horizon)
    pct_change = (future_price - df['Close']) / df['Close'] * 100
    pct_change = pd.Series(pct_change.squeeze())  # Tek boyuta indirgeme
    pct_change = pd.to_numeric(pct_change, errors='coerce')  # Hatalı değerleri NaN yap
    labels = []
    for change in pct_change:
        if pd.isna(change):
            labels.append(None)
        elif change > 1.0:
            labels.append("Yükseliş")
        elif change < -1.0:
            labels.append("Düşüş")
        else:
            labels.append("Sabit")
    return pd.Series(labels, index=df.index)

if __name__ == "__main__":
    # Örnek olarak AAPL hissesi
    data = yf.download("AAPL", start="2022-01-01", end="2023-01-01")
    
    # Eğer "Close" yoksa "Adj Close" kolonu
    if "Close" not in data.columns:
        if "Adj Close" in data.columns:
            data.rename(columns={"Adj Close": "Close"}, inplace=True)
        else:
            raise KeyError("Ne 'Close' ne de 'Adj Close' kolonu bulunamadı.")
    
    data["Close"] = pd.to_numeric(data["Close"].squeeze(), errors="coerce")
    
    # Hareketli ortalama
    data['MA'] = data['Close'].rolling(window=10).mean()
    
    # RSI
    data['RSI'] = compute_rsi(data['Close'], period=14)
    
    # MACD
    macd_line, signal_line = compute_macd(data['Close'])
    data['MACD'] = macd_line
    
    # Bollinger Bands
    data['BB_Upper'], data['BB_Lower'] = compute_bollinger_bands(data['Close'], window=20, num_std=2)
    
    # Stokastik Osilatör
    data['Stoch_K'], data['Stoch_D'] = compute_stochastic(data['High'], data['Low'], data['Close'], k_window=14, d_window=3)
    
    # ATR
    data['ATR'] = compute_atr(data['High'], data['Low'], data['Close'], period=14)
    
    # Label (5 gün sonrası yön)
    data['true_label'] = create_label(data, horizon=5)
    
    # CSV'ye kaydedilecek kolonlar
    df_final = data[['RSI', 'MACD', 'Close', 'MA', 'BB_Upper', 'BB_Lower',
                     'Stoch_K', 'Stoch_D', 'ATR', 'true_label']].dropna()
    df_final.to_csv("genisletilmis_borsa_verisi.csv", index=False)
    
    print("Veri kaydedildi: genisletilmis_borsa_verisi.csv")
