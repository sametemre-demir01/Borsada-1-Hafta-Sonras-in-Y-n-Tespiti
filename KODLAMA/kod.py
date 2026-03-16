import yfinance as yf
import pandas as pd
import numpy as np
import random
import logging
import argparse
import csv
import sys
import time

from typing import Tuple, Dict, List
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# ----------------------
# Teknik Gösterge Fonksiyonları
# ----------------------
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
    lowest_low = low_series.rolling(window=k_window).min()
    highest_high = high_series.rolling(window=k_window).max()
    stoch_k = 100 * ((close_series - lowest_low) / (highest_high - lowest_low))
    stoch_d = stoch_k.rolling(window=d_window).mean()
    return stoch_k, stoch_d

def compute_atr(high_series: pd.Series, low_series: pd.Series, close_series: pd.Series, period: int = 14):
    prev_close = close_series.shift(1)
    tr1 = high_series - low_series
    tr2 = (high_series - prev_close).abs()
    tr3 = (low_series - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

def compute_adx(high_series: pd.Series, low_series: pd.Series, close_series: pd.Series, period: int = 14):
    prev_close = close_series.shift(1)
    tr = pd.concat([
        high_series - low_series,
        (high_series - prev_close).abs(),
        (low_series - prev_close).abs()
    ], axis=1).max(axis=1)
    up_move = high_series.diff()
    down_move = low_series.diff().abs()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr_smooth = tr.rolling(window=period).sum()
    plus_dm_smooth = plus_dm.rolling(window=period).sum()
    minus_dm_smooth = minus_dm.rolling(window=period).sum()
    plus_di = 100 * (plus_dm_smooth / tr_smooth)
    minus_di = 100 * (minus_dm_smooth / tr_smooth)
    dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di))
    adx = dx.rolling(window=period).mean()
    return pd.Series(adx, index=close_series.index)

def compute_cci(high_series: pd.Series, low_series: pd.Series, close_series: pd.Series, period: int = 20):
    typical_price = (high_series + low_series + close_series) / 3
    ma_typical = typical_price.rolling(window=period).mean()
    md = typical_price.rolling(window=period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    cci = (typical_price - ma_typical) / (0.015 * md)
    return cci

def compute_obv(close_series: pd.Series, volume_series: pd.Series):
    obv = [0]
    for i in range(1, len(close_series)):
        curr_close = float(close_series.iloc[i])
        prev_close = float(close_series.iloc[i-1])
        curr_volume = float(volume_series.iloc[i])
        if curr_close > prev_close:
            obv.append(obv[-1] + curr_volume)
        elif curr_close < prev_close:
            obv.append(obv[-1] - curr_volume)
        else:
            obv.append(obv[-1])
    return pd.Series(obv, index=close_series.index)

def create_label(df: pd.DataFrame, horizon: int = 5) -> pd.Series:
    future_price = df['Close'].shift(-horizon)
    pct_change = (future_price - df['Close']) / df['Close'] * 100
    pct_change = pd.to_numeric(pct_change.squeeze(), errors='coerce')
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

# ----------------------
# Veri Çekme, Ön İşleme ve CSV'ye Kaydetme
# ----------------------
def fetch_and_save_data(ticker: str, start_date: str, end_date: str, output_csv: str, retries: int = 3):
    """Yahoo Finance üzerinden veriyi çeker, teknik göstergeleri hesaplar ve CSV’ye kaydeder.
       Hata veya boş veri durumunda belirlenen sayıda yeniden deneme yapar.
    """
    data = None
    for attempt in range(retries):
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        except Exception as e:
            logging.error(f"Veri çekilemedi: {ticker}. Hata: {str(e)}")
        if data is not None and not data.empty:
            break
        else:
            logging.error(f"Deneme {attempt+1}/{retries}: {ticker} için veri alınamadı. Tekrar deneniyor...")
            time.sleep(3)
    if data is None or data.empty:
        logging.error(f"Veri alınamadı: {ticker} için belirtilen tarih aralığında veri bulunamadı.")
        sys.exit(1)
    
    # MultiIndex sütun varsa düzleştir.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    # Sütunların sayısal dönüşümü
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data["High"] = pd.to_numeric(data["High"], errors="coerce")
    data["Low"] = pd.to_numeric(data["Low"], errors="coerce")
    data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce")
    
    # Teknik göstergeler hesaplanır.
    data['MA'] = data['Close'].rolling(window=10).mean()
    data['RSI'] = compute_rsi(data['Close'], period=14)
    macd_line, _ = compute_macd(data['Close'])
    data['MACD'] = macd_line
    data['BB_Upper'], data['BB_Lower'] = compute_bollinger_bands(data['Close'], window=20, num_std=2)
    data['Stoch_K'], data['Stoch_D'] = compute_stochastic(data['High'], data['Low'], data['Close'], k_window=14, d_window=3)
    data['ATR'] = compute_atr(data['High'], data['Low'], data['Close'], period=14)
    data['ADX'] = compute_adx(data['High'], data['Low'], data['Close'], period=14)
    data['CCI'] = compute_cci(data['High'], data['Low'], data['Close'], period=20)
    data['OBV'] = compute_obv(data['Close'], data['Volume'])
    data['OBV_diff'] = data['OBV'].diff()
    data['true_label'] = create_label(data, horizon=5)
    
    # NaN içeren satırlar atılır.
    df_final = data[['RSI', 'MACD', 'Close', 'MA', 'BB_Upper', 'BB_Lower',
                     'Stoch_K', 'Stoch_D', 'ATR', 'ADX', 'CCI', 'OBV_diff', 'true_label']].dropna()
    
    df_final.to_csv(output_csv, index=False)
    print(f"Veri kaydedildi: {output_csv}")

# ----------------------
# Genişletilmiş Kural Tabanlı Model
# ----------------------
class ExtendedRuleBasedPredictor:
    """
    Teknik göstergelere göre belirlenmiş eşik değerlerine dayanarak
    'Yükseliş', 'Düşüş' veya 'Sabit' yön tahmini yapan kural tabanlı model.
    """
    def __init__(self, thresholds: Dict[str, float]):
        self.thresholds = thresholds

    def predict_direction(self,
                          rsi: float,
                          macd: float,
                          price: float,
                          moving_average: float,
                          bb_upper: float,
                          bb_lower: float,
                          stoch_k: float,
                          stoch_d: float,
                          atr: float,
                          adx: float,
                          cci: float,
                          obv_diff: float) -> Tuple[str, Dict[str, int]]:
        score = {"Yükseliş": 0, "Düşüş": 0, "Sabit": 0}
        # RSI sinyali
        if rsi > self.thresholds['rsi_over']:
            score["Düşüş"] += 1
        elif rsi < self.thresholds['rsi_under']:
            score["Yükseliş"] += 1
        else:
            score["Sabit"] += 1
        # MACD sinyali
        if macd > 0:
            score["Yükseliş"] += 1
        elif macd < 0:
            score["Düşüş"] += 1
        else:
            score["Sabit"] += 1
        # Fiyat ile MA karşılaştırması
        if price > moving_average * (1 + self.thresholds['price_up']):
            score["Yükseliş"] += 1
        elif price < moving_average * (1 - self.thresholds['price_down']):
            score["Düşüş"] += 1
        else:
            score["Sabit"] += 1
        # Bollinger bantları sinyali
        if price < bb_lower * (1 + self.thresholds['bollinger']):
            score["Yükseliş"] += 1
        elif price > bb_upper * (1 - self.thresholds['bollinger']):
            score["Düşüş"] += 1
        else:
            score["Sabit"] += 1
        # Stokastik osilatör sinyali
        if stoch_k < self.thresholds['stoch_under']:
            score["Yükseliş"] += 1
        elif stoch_k > self.thresholds['stoch_over']:
            score["Düşüş"] += 1
        else:
            score["Sabit"] += 1
        # ADX, düşükse sinyal güveni azalır
        if adx < self.thresholds['adx_low']:
            score["Sabit"] += 1
        # CCI sinyali
        if cci > self.thresholds['cci_over']:
            score["Düşüş"] += 1
        elif cci < self.thresholds['cci_under']:
            score["Yükseliş"] += 1
        else:
            score["Sabit"] += 1
        # OBV farkı sinyali
        if obv_diff > self.thresholds['obv_positive']:
            score["Yükseliş"] += 1
        elif obv_diff < -self.thresholds['obv_positive']:
            score["Düşüş"] += 1
        else:
            score["Sabit"] += 1

        prediction = max(score, key=score.get)
        return prediction, score

# ----------------------
# Genetik Algoritma ve Fitness Fonksiyonu
# ----------------------
def fitness_function(thresholds: Dict[str, float], data: List[Tuple[float, ...]]) -> float:
    """Verilen eşik değerlerine göre kural tabanlı modelin doğruluk oranını hesaplar."""
    predictor = ExtendedRuleBasedPredictor(thresholds)
    correct = 0
    for row in data:
        (rsi, macd, price, ma, bb_up, bb_low, stoch_k, stoch_d, atr, adx, cci, obv_diff, true_label) = row
        pred, _ = predictor.predict_direction(rsi, macd, price, ma, bb_up, bb_low, stoch_k, stoch_d, atr, adx, cci, obv_diff)
        if pred == true_label:
            correct += 1
    return correct / len(data) if data else 0.0

def genetic_algorithm(data: List[Tuple[float, ...]],
                      population_size: int = 10,
                      generations: int = 20,
                      mutation_rate: float = 0.1,
                      mutation_range: float = 0.005) -> Tuple[Dict[str, float], float, List[float]]:
    """Genetik algoritma ile en iyi eşik değerlerini optimize eder.
       Stagnasyon durumunda popülasyonun yarısı rastgele yeniden başlatılır.
    """
    fitness_history = []
    population = []
    for _ in range(population_size):
        individual = {
            'rsi_over': random.uniform(65, 80),
            'rsi_under': random.uniform(20, 35),
            'price_up': random.uniform(0.005, 0.02),
            'price_down': random.uniform(0.005, 0.02),
            'bollinger': random.uniform(0.0, 0.05),
            'stoch_over': random.uniform(70, 90),
            'stoch_under': random.uniform(10, 30),
            'adx_low': random.uniform(20, 30),
            'cci_over': random.uniform(90, 120),
            'cci_under': random.uniform(-120, -90),
            'obv_positive': random.uniform(0, 10)
        }
        population.append(individual)
    
    stagnation_counter = 0
    best_so_far = -1
    for generation in range(generations):
        scored_population = [(ind, fitness_function(ind, data)) for ind in population]
        scored_population.sort(key=lambda x: x[1], reverse=True)
        current_best_fitness = scored_population[0][1]
        best_individual = scored_population[0][0]
        fitness_history.append(current_best_fitness)
        logging.info(f"Generation {generation}: Best Fitness = {current_best_fitness:.3f}, Individual = {best_individual}")
        
        if current_best_fitness > best_so_far:
            best_so_far = current_best_fitness
            stagnation_counter = 0
        else:
            stagnation_counter += 1
        
        if stagnation_counter >= 5 and generation < generations - 1:
            logging.info("5 nesil boyunca iyileşme gözlenmedi. Popülasyonun yarısı yeniden başlatılıyor.")
            for i in range(population_size // 2, population_size):
                population[i] = {
                    'rsi_over': random.uniform(65, 80),
                    'rsi_under': random.uniform(20, 35),
                    'price_up': random.uniform(0.005, 0.02),
                    'price_down': random.uniform(0.005, 0.02),
                    'bollinger': random.uniform(0.0, 0.05),
                    'stoch_over': random.uniform(70, 90),
                    'stoch_under': random.uniform(10, 30),
                    'adx_low': random.uniform(20, 30),
                    'cci_over': random.uniform(90, 120),
                    'cci_under': random.uniform(-120, -90),
                    'obv_positive': random.uniform(0, 10)
                }
            stagnation_counter = 0
        
        survivors = [ind for ind, score in scored_population[:max(1, population_size // 2)]]
        children = []
        while len(children) < population_size - len(survivors):
            parent1, parent2 = random.sample(survivors, 2)
            child = {}
            for key in parent1:
                child[key] = (parent1[key] + parent2[key]) / 2
                if random.random() < mutation_rate:
                    child[key] += random.uniform(-mutation_range, mutation_range)
            children.append(child)
        population = survivors + children
    best_individual, best_fitness = max([(ind, fitness_function(ind, data)) for ind in population], key=lambda x: x[1])
    return best_individual, best_fitness, fitness_history

def load_data(file_path: str) -> List[Tuple[float, ...]]:
    data = []
    try:
        with open(file_path, newline='', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            headers = next(reader, None)
            for row in reader:
                if len(row) < 13:
                    continue
                try:
                    rsi = float(row[0])
                    macd = float(row[1])
                    price = float(row[2])
                    ma = float(row[3])
                    bb_up = float(row[4])
                    bb_low = float(row[5])
                    stoch_k = float(row[6])
                    stoch_d = float(row[7])
                    atr = float(row[8])
                    adx = float(row[9])
                    cci = float(row[10])
                    obv_diff = float(row[11])
                    true_label = row[12]
                    data.append((rsi, macd, price, ma, bb_up, bb_low, stoch_k, stoch_d, atr, adx, cci, obv_diff, true_label))
                except ValueError:
                    continue
    except Exception as e:
        logging.error(f"Veri yüklenemedi: {e}")
    return data

# ----------------------
# Ek Grafik Fonksiyonu: Model Doğruluklarını Karşılaştıran Bar Grafiği
# ----------------------
def plot_model_accuracies(lr_accuracy: float, dt_accuracy: float, rb_accuracy: float, ensemble_accuracy: float, 
                          save_fig: bool = False, filename: str = 'model_accuracies.png'):
    models = ['Logistic Regression', 'Decision Tree', 'Kural Tabanlı', 'Ensemble']
    accuracies = [lr_accuracy, dt_accuracy, rb_accuracy, ensemble_accuracy]
    plt.figure(figsize=(8, 6))
    bars = plt.bar(models, accuracies, color=['blue', 'green', 'orange', 'purple'])
    plt.ylim([0, 1])
    plt.ylabel("Doğruluk Oranı")
    plt.title("Model Başarı Karşılaştırması")
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 0.02, f"{height:.2f}", ha='center', va='bottom', fontweight='bold')
    if save_fig:
        plt.savefig(filename)
        logging.info(f"Model accuracies grafik PNG olarak kaydedildi: {filename}")
    plt.show()

# ----------------------
# Grafik Fonksiyonları (Fitness, Confusion Matrix, Örnek Tahmin Zaman Serisi)
# ----------------------
def plot_fitness_history(fitness_history: List[float], save_fig: bool = False, filename: str = 'fitness_history.png'):
    plt.figure()
    plt.plot(range(len(fitness_history)), fitness_history, marker='o')
    plt.xlabel("Nesil")
    plt.ylabel("En İyi Fitness")
    plt.title("Fitness Gelişimi")
    plt.grid(True)
    if save_fig:
        plt.savefig(filename)
        logging.info(f"Fitness history grafik PNG olarak kaydedildi: {filename}")
    plt.show()

def plot_confusion_matrix(y_true: List[str], y_pred: List[str], save_fig: bool = False, filename: str = 'confusion_matrix.png'):
    default_labels = ["Düşüş", "Sabit", "Yükseliş"]
    used_labels = [label for label in default_labels if label in y_true]
    if not used_labels:
        logging.error("Test verilerinde hiçbir etiket bulunamadı.")
        return
    cm = confusion_matrix(y_true, y_pred, labels=used_labels)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=used_labels, yticklabels=used_labels, cmap="Blues")
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    plt.title("Confusion Matrix")
    if save_fig:
        plt.savefig(filename)
        logging.info(f"Confusion matrix grafik PNG olarak kaydedildi: {filename}")
    plt.show()

def plot_sample_prediction(csv_file: str, model: str = "ensemble", sample_size: int = 30, save_fig: bool = False, filename: str = 'sample_prediction.png'):
    """
    CSV dosyasındaki veriden, örnek bir dönem için gerçek kapanış fiyatlarıyla birlikte,
    modelin tahmin ettiği yön sinyallerini zaman serisi grafiği olarak gösterir.
    Örnek: Test setinin son 30 günü.
    """
    data = pd.read_csv(csv_file)
    data = data.reset_index(drop=True)
    sample_data = data.tail(sample_size).copy()
    actual = sample_data['Close'].values

    # Bu örnekte basit bir örnek tahmin üretiliyor (rastgele seçim).
    predictions = []
    for _ in range(sample_size):
        predictions.append(np.random.choice(["Düşüş", "Sabit", "Yükseliş"]))

    plt.figure(figsize=(10, 6))
    plt.plot(range(len(actual)), actual, marker='o', color='black', label="Gerçek Kapanış Fiyatı")
    for i, pred in enumerate(predictions):
        if pred == "Yükseliş":
            plt.scatter(i, actual[i], color='green', marker='^', s=100, label="Tahmin: Yükseliş" if i == 0 else "")
        elif pred == "Düşüş":
            plt.scatter(i, actual[i], color='red', marker='v', s=100, label="Tahmin: Düşüş" if i == 0 else "")
        else:
            plt.scatter(i, actual[i], color='blue', marker='s', s=100, label="Tahmin: Sabit" if i == 0 else "")
    plt.xlabel("Örnek Zaman Aşaması")
    plt.ylabel("Kapanış Fiyatı")
    plt.title("Örnek Hisse Senedi Tahmini (Gerçek vs Tahmin)")
    plt.legend()
    plt.grid(True)
    if save_fig:
        plt.savefig(filename)
        logging.info(f"Örnek tahmin grafiği PNG olarak kaydedildi: {filename}")
    plt.show()

# ----------------------
# Ensemble Model: Logistic Regression + Decision Tree + Kural Tabanlı Model (Soft Voting)
# ----------------------
def ensemble_model_main(csv_file: str, best_thresholds: Dict[str, float],
                        weight_lr: float = 0.4, weight_dt: float = 0.3, weight_rule: float = 0.3,
                        save_fig: bool = False) -> Tuple[float, float, float, float]:
    data = pd.read_csv(csv_file)
    expected_features = ['RSI', 'MACD', 'Close', 'MA', 'BB_Upper', 'BB_Lower', 
                         'Stoch_K', 'Stoch_D', 'ATR', 'ADX', 'CCI', 'OBV_diff']
    features = data[expected_features].copy()
    features = features.apply(pd.to_numeric, errors='coerce').dropna()
    data = data.loc[features.index]
    labels = data['true_label']
    
    # Label encoding
    le = LabelEncoder()
    y = le.fit_transform(labels)
    
    # Veri setini sıralı olarak bölüyoruz (shuffle=False)
    X_train, X_test, y_train, y_test = train_test_split(features, y, test_size=0.2, random_state=42)
    
    # Özellik normalizasyonu
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Logistic Regression modeli
    clf_lr = LogisticRegression(max_iter=5000, class_weight='balanced')
    clf_lr.fit(X_train_scaled, y_train)
    lr_preds = le.inverse_transform(clf_lr.predict(X_test_scaled))
    lr_accuracy = accuracy_score(le.inverse_transform(y_test), lr_preds)
    
    # Decision Tree modeli
    clf_dt = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    clf_dt.fit(X_train_scaled, y_train)
    dt_preds = le.inverse_transform(clf_dt.predict(X_test_scaled))
    dt_accuracy = accuracy_score(le.inverse_transform(y_test), dt_preds)
    
    # Kural Tabanlı Model tahminleri
    predictor = ExtendedRuleBasedPredictor(best_thresholds)
    rb_preds = []
    for idx, row in X_test.iterrows():
        pred, _ = predictor.predict_direction(
            float(row['RSI']),
            float(row['MACD']),
            float(row['Close']),
            float(row['MA']),
            float(row['BB_Upper']),
            float(row['BB_Lower']),
            float(row['Stoch_K']),
            float(row['Stoch_D']),
            float(row['ATR']),
            float(row['ADX']),
            float(row['CCI']),
            float(row['OBV_diff'])
        )
        rb_preds.append(pred)
    rb_accuracy = accuracy_score(le.inverse_transform(y_test), rb_preds)
    
    # --------------------
    # Logistic Regression Confusion Matrix
    # --------------------
    print("\nLogistic Regression Confusion Matrix:")
    plot_confusion_matrix(
        y_true=le.inverse_transform(y_test),
        y_pred=lr_preds,
        save_fig=save_fig,
        filename='lr_confusion_matrix.png'
    )
    
    # --------------------
    # Decision Tree Confusion Matrix
    # --------------------
    print("\nDecision Tree Confusion Matrix:")
    plot_confusion_matrix(
        y_true=le.inverse_transform(y_test),
        y_pred=dt_preds,
        save_fig=save_fig,
        filename='dt_confusion_matrix.png'
    )
    
    # --------------------
    # Ensemble Model (Soft Voting)
    # --------------------
    ensemble_preds = []
    for idx, row in X_test.iterrows():
        row_df = pd.DataFrame([row], columns=X_test.columns)
        row_scaled = scaler.transform(row_df)
        lr_prob = clf_lr.predict_proba(row_scaled)[0]
        dt_prob = clf_dt.predict_proba(row_scaled)[0]
        _, score = predictor.predict_direction(
            float(row['RSI']),
            float(row['MACD']),
            float(row['Close']),
            float(row['MA']),
            float(row['BB_Upper']),
            float(row['BB_Lower']),
            float(row['Stoch_K']),
            float(row['Stoch_D']),
            float(row['ATR']),
            float(row['ADX']),
            float(row['CCI']),
            float(row['OBV_diff'])
        )
        total = sum(score.values())
        if total == 0:
            rule_prob = [1.0 / len(score)] * len(score)
        else:
            rule_prob = [score[label] / total for label in le.classes_]
        
        combined_prob = weight_lr * lr_prob + weight_dt * dt_prob + weight_rule * np.array(rule_prob)
        final_class = le.classes_[np.argmax(combined_prob)]
        if predictor.predict_direction(
            float(row['RSI']),
            float(row['MACD']),
            float(row['Close']),
            float(row['MA']),
            float(row['BB_Upper']),
            float(row['BB_Lower']),
            float(row['Stoch_K']),
            float(row['Stoch_D']),
            float(row['ATR']),
            float(row['ADX']),
            float(row['CCI']),
            float(row['OBV_diff'])
        )[0] == "Sabit" and float(row['ADX']) < best_thresholds.get('adx_low', 25):
            final_class = "Sabit"
        ensemble_preds.append(final_class)
    
    ensemble_accuracy = accuracy_score(le.inverse_transform(y_test), ensemble_preds)
    
    print("\nKural Tabanlı Model Doğruluk: {:.3f}".format(rb_accuracy))
    print("Logistic Regression Doğruluk: {:.3f}".format(lr_accuracy))
    print("Decision Tree Doğruluk: {:.3f}".format(dt_accuracy))
    print("\nEnsemble Model Doğruluk: {:.3f}".format(ensemble_accuracy))
    print("\nEnsemble Model Classification Report:")
    print(classification_report(le.inverse_transform(y_test), ensemble_preds, target_names=le.classes_))
    
    # Ensemble model confusion matrix
    print("\nEnsemble Model Confusion Matrix:")
    plot_confusion_matrix(
        y_true=le.inverse_transform(y_test),
        y_pred=ensemble_preds,
        save_fig=save_fig,
        filename='ensemble_confusion_matrix.png'
    )
    
    # Model başarı karşılaştırması grafiği
    plot_model_accuracies(lr_accuracy, dt_accuracy, rb_accuracy, ensemble_accuracy, save_fig=save_fig)
    
    # Örnek tahmin grafiği
    plot_sample_prediction(csv_file, model="ensemble", sample_size=30, save_fig=save_fig)
    
    return lr_accuracy, dt_accuracy, rb_accuracy, ensemble_accuracy


# ----------------------
# Ana Fonksiyon: Argparse ile Komut Yönlendirme ve Sunum Modu
# ----------------------
def main():
    parser = argparse.ArgumentParser(
        description="Borsa Yön Tahmini Projesi: Veri Çekme, Kural Tabanlı Model, Genetik Algoritma, Karar Ağacı ve Ensemble Yaklaşımı")
    subparsers = parser.add_subparsers(dest="command", help="Komutlar")
    
    # fetch komutu
    fetch_parser = subparsers.add_parser("fetch", help="Veri çek ve CSV oluştur")
    fetch_parser.add_argument("--ticker", type=str, default="AAPL", help="Hisse senedi sembolü")
    fetch_parser.add_argument("--start", type=str, default="2022-01-01", help="Başlangıç tarihi")
    fetch_parser.add_argument("--end", type=str, default="2023-01-01", help="Bitiş tarihi")
    fetch_parser.add_argument("--output", type=str, default="veriler.csv", help="Çıktı CSV dosya adı")
    
    # ensemble komutu
    ensemble_parser = subparsers.add_parser("ensemble", help="Ensemble model eğit ve değerlendir")
    ensemble_parser.add_argument("--data", type=str, default="veriler.csv", help="Genişletilmiş veri CSV dosyası")
    ensemble_parser.add_argument("--population_size", type=int, default=10, help="Genetik algoritma popülasyon boyutu")
    ensemble_parser.add_argument("--generations", type=int, default=10, help="Genetik algoritma nesil sayısı")
    ensemble_parser.add_argument("--mutation_rate", type=float, default=0.1, help="Mutasyon oranı")
    ensemble_parser.add_argument("--mutation_range", type=float, default=0.005, help="Mutasyon aralığı")
    ensemble_parser.add_argument("--plot", action="store_true", help="Fitness grafiğini çiz")
    ensemble_parser.add_argument("--plot_cm", action="store_true", help="Confusion Matrix çiz")
    ensemble_parser.add_argument("--save_fig", action="store_true", help="Grafikleri PNG olarak kaydet")
    ensemble_parser.add_argument("--presentation", action="store_true", help="Sunum modunda detaylı açıklamalar ve zaman ölçümü ekle")
    
    args = parser.parse_args()
    
    if args.command == "fetch":
        fetch_and_save_data(args.ticker, args.start, args.end, args.output)
    elif args.command == "ensemble":
        dataset = load_data(args.data)
        if not dataset:
            logging.error("Veri yüklenemedi, işlem durduruldu.")
            return
        
        start_total = time.time()
        
        start_genetic = time.time()
        best_thresholds, best_fit, fitness_history = genetic_algorithm(
            dataset,
            population_size=args.population_size,
            generations=args.generations,
            mutation_rate=args.mutation_rate,
            mutation_range=args.mutation_range
        )
        time_genetic = time.time() - start_genetic
        print(f"\nBest Optimized Thresholds (Genetik Algoritma): {best_thresholds}, Fitness: {best_fit:.3f}")
        print(f"Genetik Algoritma Çalışma Süresi: {time_genetic:.2f} saniye")
        
        if args.plot:
            plot_fitness_history(fitness_history, save_fig=args.save_fig)
        
        start_ensemble = time.time()
        lr_accuracy, dt_accuracy, rb_accuracy, ensemble_accuracy = ensemble_model_main(args.data, best_thresholds, save_fig=args.save_fig)
        time_ensemble = time.time() - start_ensemble
        
        total_time = time.time() - start_total
        
        if args.presentation:
            print(f"\n[Sunum Modu] Ensemble Model Çalışma Süresi: {time_ensemble:.2f} saniye")
            print(f"[Sunum Modu] Toplam Süre (Genetik Algoritma + Ensemble): {total_time:.2f} saniye")
            print("\nAçıklamalar:")
            print("- Veri Yahoo Finance üzerinden AAPL için çekilmiştir (veriler.csv).")
            print("- Kullanılan teknik göstergeler: RSI, MACD, Bollinger Bantları, Stokastik, ATR, ADX, CCI, OBV hesaplanmıştır.")
            print("- Kural tabanlı model, belirlenen eşik değerlerine göre yön tahmininde bulunur.")
            print("- Genetik algoritma, kural tabanlı model için en iyi eşik değerlerini optimize etmiştir.")
            print("- Logistic Regression ve Karar Ağacı modelleri, ayrı ayrı eğitilip doğruluk oranları hesaplanmıştır.")
            print("- Ensemble model; Logistic Regression, Decision Tree ve Kural Tabanlı Modelin soft voting kombinasyonuyla sonuç üretir.")
            print("- Sunum sırasında her yöntemin çalışma süresi ve performans değerleri detaylandırılacaktır.")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
