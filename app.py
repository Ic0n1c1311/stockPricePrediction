# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import yfinance as yf
from datetime import date, timedelta
# pyrefly: ignore [missing-import]
from plotly import graph_objs as go
# pyrefly: ignore [missing-import]
from plotly.subplots import make_subplots
# pyrefly: ignore [missing-import]
from sklearn.preprocessing import RobustScaler
# pyrefly: ignore [missing-import]
from sklearn.metrics import mean_squared_error, r2_score
# pyrefly: ignore [missing-import]
import tensorflow as tf
# pyrefly: ignore [missing-import]
from tensorflow.keras.models import Sequential
# pyrefly: ignore [missing-import]
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
# pyrefly: ignore [missing-import]
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# ========================================
# MONKEY-PATCH FOR KERAS NAME_SCOPE BUG IN STREAMLIT
# ========================================
try:
    from keras.src.backend.common.name_scope import name_scope
    original_exit = name_scope.__exit__
    
    def patched_exit(self, *args, **kwargs):
        if self._pop_on_exit:
            from keras.src.backend.common import global_state
            name_scope_stack = global_state.get_global_attribute("name_scope_stack")
            if name_scope_stack is not None and len(name_scope_stack) > 0:
                name_scope_stack.pop()
                
    name_scope.__exit__ = patched_exit
except Exception as e:
    pass

# ========================================
# CONFIG
# ========================================
st.set_page_config(page_title="QuantEdge AI", page_icon="💹", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
    }
    
    /* Premium Metric Cards */
    div[data-testid="stMetric"] {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2563eb;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: white !important;
        border-right: 1px solid #e2e8f0;
    }
    .stTextInput > div > div > input {
        border-radius: 10px;
    }
    
    /* Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        width: 100%;
    }
    div.stButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.3);
        color: white;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        color: #64748b;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        color: #2563eb !important;
        border-bottom-color: #2563eb !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
    }
    
    /* Timeframe Selection Buttons */
    .stHorizontalBlock div[data-testid="stVerticalBlock"] > div > div > div.stButton > button {
        background: white !important;
        color: #64748b !important;
        border: 1px solid #e2e8f0 !important;
        padding: 0.4rem 1rem !important;
        font-size: 0.85rem !important;
    }
    .stHorizontalBlock div[data-testid="stVerticalBlock"] > div > div > div.stButton > button:hover {
        border-color: #3b82f6 !important;
        color: #3b82f6 !important;
    }
    
    /* Loading Pulse Animation */
    @keyframes pulse {
        0% { opacity: 0.4; transform: scale(0.98); }
        50% { opacity: 1; transform: scale(1); }
        100% { opacity: 0.4; transform: scale(0.98); }
    }
    .loading-pulse {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 4rem;
        background: white;
        border-radius: 24px;
        border: 1px solid #e2e8f0;
        animation: pulse 2s infinite ease-in-out;
    }

    /* Hide default Streamlit footer */
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

TIME_STEP = 60
MAX_PRED_DAYS = 30

def init_session_state():
    defaults = {
        'forecast_data': None, 'evaluation_data': None,
        'moving_averages': [], 'ma_id_counter': 0,
        'current_ticker': "", 'selected_from_movers': False,
        'current_topic': "Analysis", 'current_period': "max",
        'chart_type': "Candlestick"
    }
    for k, v in defaults.items():
        if k not in st.session_state: st.session_state[k] = v
init_session_state()

def show_loading():
    st.markdown("""
        <div class="loading-pulse">
            <div style="font-size: 3rem; margin-bottom: 1rem">💹</div>
            <div style="font-size: 1.25rem; font-weight: 600; color: #1e293b">Processing Market Data...</div>
            <div style="font-size: 0.9rem; color: #64748b">Fetching latest records and calculating indicators</div>
        </div>
    """, unsafe_allow_html=True)

# ========================================
# DATA LOADER
# ========================================
@st.cache_data(ttl=600)
def load_data(ticker_input: str, period="max"):
    tickers_to_try = [ticker_input]
    if not ticker_input.endswith(".NS") and len(ticker_input) <= 10:
        tickers_to_try.append(f"{ticker_input}.NS")
    
    # Mapping periods to intervals
    interval_map = {
        "1d": "5m", "5d": "15m", "1mo": "1d", "3mo": "1d", "6mo": "1d", "1y": "1d", "5y": "1d", "max": "1d"
    }
    interval = interval_map.get(period, "1d")
    
    for ticker in tickers_to_try:
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval=interval, prepost=True, auto_adjust=False, actions=False)
            if not df.empty:
                df.reset_index(inplace=True)
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
                elif 'Datetime' in df.columns:
                    df['Date'] = pd.to_datetime(df['Datetime']).dt.tz_localize(None)
                
                info = stock.info
                return df, info, ticker
        except Exception as e:
            continue
    return None, None, None

# ========================================
# MODEL AND PREDICTION (ENHANCED)
# ========================================
def generate_features(df_input):
    df = df_input.copy()
    df["log_close"] = np.log(df["Close"])
    df["log_ret"] = df["log_close"].diff()
    df["sma_20"] = df["Close"].rolling(20).mean()
    df["sma_20_ratio"] = df["Close"] / df["sma_20"].replace(0, 1) - 1.0
    
    df["vol_sma_20"] = df["Volume"].rolling(20).mean()
    df["vol_ratio"] = df["Volume"] / df["vol_sma_20"].replace(0, 1)
    
    # RSI
    delta = df["Close"].diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + up/down).replace(0, 1))
    
    # MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_ratio"] = df["macd"] / df["Close"].replace(0, 1)
    
    for lag in range(1, 6):
        df[f"ret_lag_{lag}"] = df["log_ret"].shift(lag)
        df[f"vol_lag_{lag}"] = df["vol_ratio"].shift(lag)
        
    feature_cols = ["log_ret", "vol_ratio", "sma_20_ratio", "rsi_14", "macd_ratio"] + \
                   [f"ret_lag_{i}" for i in range(1,6)] + \
                   [f"vol_lag_{i}" for i in range(1,6)]
                   
    return df, feature_cols

def get_lstm_model(df_raw: pd.DataFrame):
    # Slice raw data to the last 500 rows (approx. 2 years of daily data) to keep training fast and relevant
    if len(df_raw) > 500:
        df_train_raw = df_raw.tail(500).copy()
    else:
        df_train_raw = df_raw.copy()
        
    df, feature_cols = generate_features(df_train_raw)
    close_series = df["Close"].copy()
    df_clean = df[feature_cols].dropna()
    if len(df_clean) < TIME_STEP + 50:
        return None, None, None, None, None

    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler()
    scaled = scaler.fit_transform(df_clean)
    
    import numpy as np
    X, y = [], []
    for i in range(TIME_STEP, len(scaled)):
        X.append(scaled[i - TIME_STEP:i])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)

    split = int(0.85 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = Sequential([
        Input(shape=(TIME_STEP, len(feature_cols))),
        LSTM(64, return_sequences=True),
        Dropout(0.1),
        LSTM(32),
        Dropout(0.1),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='huber')
    early = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=80, batch_size=32, callbacks=[early], verbose=0)

    # Calculate validation metrics (test set)
    pred_scaled = model(X_val, training=False).numpy().flatten()
    
    # Avoid warning by passing DataFrame
    dummy = pd.DataFrame(np.zeros((len(pred_scaled), len(feature_cols))), columns=feature_cols)
    dummy.iloc[:, 0] = pred_scaled
    pred_rets = scaler.inverse_transform(dummy)[:, 0]

    # Convert to prices
    df_clean_prices = close_series.dropna().values
    test_indices = np.arange(split + TIME_STEP, len(scaled))
    base_prices = df_clean_prices[test_indices - 1]
    pred_prices = base_prices * np.exp(pred_rets)
    actual_prices = df_clean_prices[test_indices]

    from sklearn.metrics import mean_squared_error, r2_score
    rmse = np.sqrt(mean_squared_error(actual_prices, pred_prices))
    r2 = r2_score(actual_prices, pred_prices)
    mae = np.mean(np.abs(actual_prices - pred_prices))
    
    if len(actual_prices) > 1:
        actual_dirs = np.sign(np.diff(actual_prices))
        pred_dirs = np.sign(np.diff(pred_prices))
        dir_accuracy = np.mean(actual_dirs == pred_dirs) * 100
    else:
        dir_accuracy = 0

    eval_metrics = {
        'rmse': rmse,
        'r2': max(0.0, r2),
        'mae': mae,
        'dir_accuracy': dir_accuracy,
        'predictions': pred_prices,
        'actual': actual_prices
    }

    last_close = close_series.dropna().iloc[-1]
    return model, scaler, feature_cols, last_close, eval_metrics

# ========================================
# PREDICT
# ========================================
def predict_lstm(model, scaler, feature_cols, data, pred_days, last_close):
    # Copy raw data, iteratively append predictions to it to keep features correctly recalculated
    df_pred = data.copy()
    
    # We only need the last 100 days to calculate the 60-day sequence + technical indicators and lags
    lookback = 100
    df_pred = df_pred.tail(lookback).reset_index(drop=True)
    
    preds = []
    
    for step in range(pred_days):
        # Generate features on the current dataframe state
        df_feat, _ = generate_features(df_pred)
        
        # Get sequence of the last TIME_STEP rows
        seq_df = df_feat[feature_cols].tail(TIME_STEP)
        
        # Scale (using DataFrame directly to prevent feature name warning)
        seq_scaled = scaler.transform(seq_df)
        seq_scaled = seq_scaled[np.newaxis, ...]  # Shape (1, TIME_STEP, num_features)
        
        # Predict return
        pred_ret_scaled = model(seq_scaled, training=False).numpy()[0, 0]
        
        # Inverse transform to get actual return (using DataFrame to prevent warning)
        dummy = pd.DataFrame(np.zeros((1, len(feature_cols))), columns=feature_cols)
        dummy.iloc[0, 0] = pred_ret_scaled
        pred_ret = scaler.inverse_transform(dummy)[0, 0]
        
        # Calculate next Close price
        current_close = df_pred["Close"].iloc[-1]
        new_close = current_close * np.exp(pred_ret)
        preds.append(new_close)
        
        # Append predicted close and average volume for next day's recalculations
        avg_vol = df_pred["Volume"].tail(20).mean()
        new_row = {
            "Date": df_pred["Date"].iloc[-1] + pd.Timedelta(days=1),
            "Close": new_close,
            "Volume": avg_vol,
            "Open": new_close,
            "High": new_close,
            "Low": new_close
        }
        df_pred = pd.concat([df_pred, pd.DataFrame([new_row])], ignore_index=True)

    return np.array(preds)



# ========================================
# UI HELPERS
# ========================================
def create_prediction_gauge(df_forecast, latest_price):
    if df_forecast.empty: return None
    final = df_forecast['Forecast'].iloc[-1]
    pct = (final - latest_price) / latest_price * 100
    rating = ("Strong Buy" if pct > 5 else "Buy" if pct > 1 else
              "Strong Sell" if pct < -5 else "Sell" if pct < -1 else "Hold")
    value = 5 if pct > 5 else 4 if pct > 1 else 1 if pct < -5 else 2 if pct < -1 else 3
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=value, delta={'reference': 3},
        title={'text': f"<b>{rating}</b>", 'font': {'size': 20, 'color': '#1e293b'}},
        gauge={'axis': {'range': [0, 6], 'tickwidth': 1, 'tickcolor': "#475569"},
               'bar': {'color': "#2563eb"},
               'bgcolor': "white",
               'borderwidth': 2,
               'bordercolor': "#e2e8f0",
               'steps': [{'range': [0, 2], 'color': '#fee2e2'},
                         {'range': [2, 4], 'color': '#ffedd5'},
                         {'range': [4, 6], 'color': '#dcfce7'}]}))
    fig.update_layout(height=280, margin=dict(t=80, b=20, l=30, r=30), 
                      template='plotly_white', font={'family': "Inter"})
    return fig

# ========================================
# SIDEBAR
# ========================================
with st.sidebar:
    st.markdown('<div style="padding: 1.5rem 0; text-align: center"><h1 style="margin:0; font-size: 1.8rem; color:#2563eb">QuantEdge</h1><p style="margin:0; font-size:0.75rem; color:#64748b">AI-POWERED ANALYTICS</p></div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # SEARCH SECTION
    st.subheader("Market Search")
    user_input = st.text_input("Stock Ticker", value=st.session_state.current_ticker, placeholder="e.g. RELIANCE, AAPL", label_visibility="collapsed").upper()
    if user_input != st.session_state.current_ticker:
        st.session_state.current_ticker = user_input
        st.session_state.forecast_data = None
        st.session_state.evaluation_data = None
        if 'trained_lstm' in st.session_state:
            del st.session_state['trained_lstm']
        st.rerun()
        
    st.markdown("---")
    
    # QUICK INFO
    if st.session_state.current_ticker:
        st.info(f"Currently Analyzing: **{st.session_state.current_ticker}**")
        if st.button("Clear Search", use_container_width=True):
            st.session_state.current_ticker = ""
            st.session_state.forecast_data = None
            st.session_state.evaluation_data = None
            if 'trained_lstm' in st.session_state:
                del st.session_state['trained_lstm']
            st.rerun()

    st.markdown("---")
    if st.button("Refresh Terminal Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("QuantEdge AI v2.1 • LSTM Core")

# ========================================
# MAIN
# ========================================
if not st.session_state.current_ticker:
    st.markdown("""
        <div style="text-align:center;padding:5rem 2rem;background:white;border-radius:32px;border:1px solid #e2e8f0;margin-top:2rem;box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05); margin-bottom: 2rem">
            <h1 style="font-size:3.5rem;font-weight:800;color:#1e293b;margin-bottom:1rem;letter-spacing:-1px">QuantEdge AI</h1>
            <p style="font-size:1.5rem;color:#64748b;font-weight:400;max-width:600px;margin:0 auto">Predict the market with precision using advanced LSTM architecture and real-time analytics.</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        hero_input = st.text_input("Search Stock", key="hero_search", placeholder="Enter Ticker (e.g. BTC-USD, RELIANCE.NS)", label_visibility="collapsed")
        if hero_input:
            st.session_state.current_ticker = hero_input.upper()
            st.rerun()
        st.markdown("<p style='text-align:center; color:#94a3b8; font-size:0.9rem; margin-top:1rem'>Popular: AAPL, BTC-USD, RELIANCE.NS, TSLA</p>", unsafe_allow_html=True)
else:
    # DATA LOADING WITH CUSTOM LOADER
    loader_placeholder = st.empty()
    with loader_placeholder.container():
        show_loading()
        data, info, backend_ticker = load_data(st.session_state.current_ticker, period=st.session_state.current_period)
    loader_placeholder.empty()

    if data is None:
        st.error("Data load failed. Please check the ticker symbol.")
    else:
        df_plot = data.copy()
        for ma in st.session_state.moving_averages:
            col = f"{ma['type']}{ma['period']}"
            if ma['type'] == 'SMA':
                df_plot[col] = df_plot['Close'].rolling(ma['period'], min_periods=1).mean()
            else:
                df_plot[col] = df_plot['Close'].ewm(span=ma['period'], adjust=False).mean()

        company_name = info.get('longName', backend_ticker)
        logo = info.get('logo_url', "")
         # TOP HEADER
        st.markdown(f'''
            <div style="display:flex;align-items:center;gap:1.5rem;margin-bottom:1.5rem;padding:1rem;background:white;border-radius:20px;border:1px solid #e2e8f0;box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);">
                <img src="{logo or 'https://www.google.com/s2/favicons?sz=64&domain=yahoo.com'}" style="width:52px;height:52px;border-radius:12px;object-fit:contain;background:#f8fafc;padding:4px;">
                <div>
                    <h2 style="margin:0;font-size:1.6rem;font-weight:700;color:#1e293b">{company_name}</h2>
                    <span style="background:#eff6ff;color:#2563eb;padding:2px 10px;border-radius:6px;font-size:0.85rem;font-weight:600;">{backend_ticker}</span>
                </div>
            </div>
        ''', unsafe_allow_html=True)

        # MAIN TABBED NAVIGATION
        tab1, tab2, tab3, tab4 = st.tabs(["📉 Analysis", "🤖 AI Forecast", "🏢 Company", "📊 Evaluation"])

        with tab1:
            # CHART TOOLBAR
            st.markdown("""<div style='background:#f8fafc; padding:0.5rem 1rem; border-radius:12px; border:1px solid #e2e8f0; margin-bottom:1rem'>
                <p style='margin:0; font-size:0.7rem; color:#64748b; font-weight:600; text-transform:uppercase'>Chart Toolbar</p>
            </div>""", unsafe_allow_html=True)
            
            # Toolbar Row 1: Timeframes & Indicators
            t_col1, t_col2, t_col3 = st.columns([5, 2, 3])
            with t_col1:
                # Timeframe Pill Selector (using buttons)
                c1, c2, c3, c4, c5, c6, c7, c8 = st.columns([1,1,1,1,1,1,1,1])
                periods = {"1D": "1d", "5D": "5d", "1M": "1mo", "3M": "3mo", "6M": "6mo", "1Y": "1y", "5Y": "5y", "MAX": "max"}
                for i, (label, p_code) in enumerate(periods.items()):
                    with [c1, c2, c3, c4, c5, c6, c7, c8][i]:
                        active_style = "background:#2563eb !important; color:white !important" if st.session_state.current_period == p_code else ""
                        if st.button(label, key=f"tf_{p_code}", use_container_width=True):
                            st.session_state.current_period = p_code
                            st.session_state.forecast_data = None
                            st.session_state.evaluation_data = None
                            if 'trained_lstm' in st.session_state:
                                del st.session_state['trained_lstm']
                            st.rerun()
            
            with t_col2:
                chart_choice = st.selectbox("Chart Type", ["Candlestick", "Line"],
                                            index=0 if st.session_state.chart_type == "Candlestick" else 1,
                                            label_visibility="collapsed", key="chart_type_sel")
                if chart_choice != st.session_state.chart_type:
                    st.session_state.chart_type = chart_choice
                    st.rerun()
            
            with t_col3:
                selected_indicators = st.multiselect("Active Indicators", 
                                                    ["SMA/EMA", "BBands", "VWAP", "RSI", "MACD", "ATR", "Volume"],
                                                    default=["Volume"], 
                                                    label_visibility="collapsed",
                                                    placeholder="Add Indicators...")
                
            # Internal logic for toggles based on multiselect
            show_mas = "SMA/EMA" in selected_indicators
            show_bbands = "BBands" in selected_indicators
            show_vwap = "VWAP" in selected_indicators
            show_rsi = "RSI" in selected_indicators
            show_macd = "MACD" in selected_indicators
            show_atr = "ATR" in selected_indicators
            show_volume = "Volume" in selected_indicators

            st.markdown("---")

            latest = df_plot['Close'].iloc[-1]
            prev = df_plot['Close'].iloc[-2] if len(df_plot) > 1 else latest
            change = latest - prev
            pct = change / prev * 100 if prev != 0 else 0
            currency = "₹" if backend_ticker.endswith(".NS") else "$"
            
            m1, m2, m3, m4 = st.columns(4)
            with m1: st.metric("Live Price", f"{currency}{latest:,.2f}", f"{change:+.2f} ({pct:+.2f}%)")
            with m2: st.metric("24h Volume", f"{df_plot['Volume'].iloc[-1]:,.0f}")
            with m3: st.metric("Period High", f"{currency}{df_plot['High'].max():,.2f}")
            with m4: st.metric("Period Low", f"{currency}{df_plot['Low'].min():,.2f}")

            rows = 1 + sum([show_volume, show_rsi, show_macd, show_atr])
            fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                                row_heights=[0.6] + [0.4/(rows-1)]*(rows-1) if rows>1 else [1])
            
            if st.session_state.chart_type == "Line":
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=df_plot['Close'], name='Price', line=dict(color='#2563eb', width=2)), row=1, col=1)
            else:
                fig.add_trace(go.Candlestick(x=df_plot['Date'], open=df_plot['Open'], high=df_plot['High'],
                                             low=df_plot['Low'], close=df_plot['Close'], name='Price',
                                             increasing_line_color='#10b981', decreasing_line_color='#ef4444'), row=1, col=1)
            
            if show_mas:
                # Add MA Controls inside the tab if MAs are enabled? 
                # For now just use existing list and show a small button to add more
                for ma in st.session_state.moving_averages:
                    col = f"{ma['type']}{ma['period']}"
                    if col in df_plot.columns:
                        fig.add_trace(go.Scatter(x=df_plot['Date'], y=df_plot[col], name=col, line=dict(width=1.5)), row=1, col=1)
                
                with st.expander("MA Settings"):
                    c1, c2, c3 = st.columns([2,2,1])
                    with c1: mt = st.selectbox("Type", ["SMA", "EMA"], key="ma_tab_type")
                    with c2: mp = st.selectbox("Period", [20, 50, 100, 200], key="ma_tab_period")
                    with c3:
                        if st.button("Add", use_container_width=True):
                            st.session_state.ma_id_counter += 1
                            st.session_state.moving_averages.append({"id": st.session_state.ma_id_counter, "type": mt, "period": mp})
                            st.rerun()

            if show_bbands:
                bb_u = df_plot['Close'].rolling(20).mean() + 2*df_plot['Close'].rolling(20).std()
                bb_l = df_plot['Close'].rolling(20).mean() - 2*df_plot['Close'].rolling(20).std()
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=bb_u, name='BB Upper', line=dict(color='rgba(173,216,230,0.4)', dash='dash')), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=bb_l, name='BB Lower', line=dict(color='rgba(173,216,230,0.4)', dash='dash'), fill='tonexty'), row=1, col=1)
            
            if show_vwap:
                vwap = (df_plot['Close'] * df_plot['Volume']).cumsum() / df_plot['Volume'].cumsum()
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=vwap, name='VWAP', line=dict(color='#f43f5e', width=1.5, dash='dot')), row=1, col=1)

            r = 2
            if show_volume:
                colors = ['#ef4444' if row['Open'] > row['Close'] else '#10b981' for _, row in df_plot.iterrows()]
                fig.add_trace(go.Bar(x=df_plot['Date'], y=df_plot['Volume'], name='Volume', marker_color=colors, opacity=0.5), row=r, col=1); r += 1
            if show_rsi:
                delta = df_plot['Close'].diff()
                up = delta.clip(lower=0).rolling(14).mean()
                down = (-delta.clip(upper=0)).rolling(14).mean()
                rsi = 100 - (100 / (1 + up/down))
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=rsi, name='RSI (14)', line=dict(color='#8b5cf6')), row=r, col=1)
                fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=r, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="#10b981", row=r, col=1); r += 1
            if show_macd:
                ema12 = df_plot['Close'].ewm(span=12, adjust=False).mean()
                ema26 = df_plot['Close'].ewm(span=26, adjust=False).mean()
                macd = ema12 - ema26
                signal = macd.ewm(span=9, adjust=False).mean()
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=macd, name='MACD', line=dict(color='#2563eb')), row=r, col=1)
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=signal, name='Signal', line=dict(color='#f59e0b', dash='dot')), row=r, col=1)
                r += 1
            if show_atr:
                tr = pd.concat([df_plot['High']-df_plot['Low'], (df_plot['High']-df_plot['Close'].shift()).abs(), (df_plot['Low']-df_plot['Close'].shift()).abs()], axis=1).max(axis=1)
                atr = tr.rolling(14).mean()
                fig.add_trace(go.Scatter(x=df_plot['Date'], y=atr, name='ATR (14)', line=dict(color='#64748b')), row=r, col=1)
                r += 1
            
            fig.update_layout(height=800, xaxis_rangeslider_visible=False, template='plotly_white', margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.subheader("🤖 LSTM AI Forecasting")
            
            # Check if cache is valid for current ticker and period
            cache_valid = False
            if 'trained_lstm' in st.session_state:
                c_model, c_scaler, c_cols, c_last_close, c_eval_metrics, c_ticker, c_period = st.session_state['trained_lstm']
                if c_ticker == backend_ticker and c_period == st.session_state.current_period:
                    cache_valid = True
            
            prediction_days = st.slider("Forecast Horizon (Days)", 1, MAX_PRED_DAYS, 15)
            
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                train_clicked = st.button("Train Model", use_container_width=True, type="primary" if not cache_valid else "secondary")
            with col_btn2:
                clear_clicked = st.button("Clear Model Cache", use_container_width=True)
                
            if clear_clicked:
                if 'trained_lstm' in st.session_state:
                    del st.session_state['trained_lstm']
                st.session_state.forecast_data = None
                st.rerun()
                
            if train_clicked:
                with st.spinner("Training LSTM model on historical data (this may take up to a minute)..."):
                    model, scaler, cols, last_close, eval_metrics = get_lstm_model(data)
                    if model is not None:
                        st.session_state['trained_lstm'] = (model, scaler, cols, last_close, eval_metrics, backend_ticker, st.session_state.current_period)
                        st.session_state.evaluation_data = {
                            **eval_metrics,
                            'currency': currency,
                            'ticker': backend_ticker,
                            'period': st.session_state.current_period
                        }
                        cache_valid = True
                        st.success("Model trained successfully!")
                        st.rerun()
                    else:
                        st.error("Not enough data to train LSTM model.")
            
            if cache_valid:
                # If cached model exists, run prediction automatically if needed
                model, scaler, cols, last_close, eval_metrics, _, _ = st.session_state['trained_lstm']
                
                run_pred = False
                if st.session_state.forecast_data is None:
                    run_pred = True
                else:
                    fd = st.session_state.forecast_data
                    if len(fd['df_forecast']) != prediction_days:
                        run_pred = True
                
                if run_pred:
                    with st.spinner("Generating prediction trajectory..."):
                        preds = predict_lstm(model, scaler, cols, data, prediction_days, last_close)
                        dates = pd.date_range(data['Date'].iloc[-1] + timedelta(days=1), periods=prediction_days, freq='B')
                        df_f = pd.DataFrame({'Date': dates, 'Forecast': preds})
                        st.session_state.forecast_data = {'df_forecast': df_f, 'latest_price': latest, 'currency': currency}
            
            if st.session_state.get('forecast_data'):
                f = st.session_state.forecast_data
                c1, c2, c3, c4 = st.columns(4)
                with c1: st.metric("Target", f"{f['currency']}{f['df_forecast']['Forecast'].iloc[-1]:,.2f}")
                with c2: st.metric("Max High", f"{f['currency']}{f['df_forecast']['Forecast'].max():,.2f}")
                with c3: st.metric("Min Low", f"{f['currency']}{f['df_forecast']['Forecast'].min():,.2f}")
                with c4: st.metric("Trend", "Bullish" if f['df_forecast']['Forecast'].iloc[-1] > latest else "Bearish")
                
                ccol1, ccol2 = st.columns([2, 1])
                with ccol1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name='Historical', line=dict(color='#3b82f6', width=2)))
                    fig.add_trace(go.Scatter(x=f['df_forecast']['Date'], y=f['df_forecast']['Forecast'], name='Forecast', line=dict(color='#f59e0b', width=2, dash='dash')))
                    fig.update_layout(title="AI Price Forecast", height=450, template='plotly_white')
                    st.plotly_chart(fig, use_container_width=True)
                with ccol2:
                    gauge = create_prediction_gauge(f['df_forecast'], f['latest_price'])
                    if gauge: st.plotly_chart(gauge, use_container_width=True)

        with tab3:
            st.subheader("🏢 Company Profile & Market Statistics")
            
            # Calculate robust statistics from historical data
            currency = "₹" if backend_ticker.endswith(".NS") else "$"
            high_52w = data['High'].max()
            low_52w = data['Low'].min()
            avg_vol = data['Volume'].mean()
            
            # Volatility calculation
            log_returns = np.log(data['Close'] / data['Close'].shift(1).replace(0, 1))
            daily_vol = log_returns.dropna().std()
            annual_vol = daily_vol * np.sqrt(252) * 100 if not np.isnan(daily_vol) else 0.0
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("### Profile Info")
                if info and any(k in info for k in ['sector', 'industry', 'website']):
                    st.write(f"**Company Name:** {info.get('longName', backend_ticker)}")
                    st.write(f"**Sector:** {info.get('sector', 'N/A')}")
                    st.write(f"**Industry:** {info.get('industry', 'N/A')}")
                    website = info.get('website', '')
                    if website: st.write(f"**Website:** [{website}]({website})")
                else:
                    st.write(f"**Company Name:** {company_name}")
                    st.write("**Sector:** Not Available")
                    st.write("**Industry:** Not Available")
                    st.info("Yahoo Finance profile details are not available for this ticker. Standard market metrics are shown below.")
            
            with col2:
                st.markdown("### Business Summary")
                if info and info.get('longBusinessSummary'):
                    summary = info.get('longBusinessSummary')
                    st.write(summary[:1000] + "..." if len(summary) > 1000 else summary)
                else:
                    st.write("No business summary is currently available for this stock. Please refer to standard market indices or the official stock exchange website for details.")
            
            st.markdown("---")
            st.markdown("### Historical Stats & Key Financials")
            
            # Key Financials & Market Stats Row 1 (Historical calculations from loaded data)
            st.markdown("#### Calculated Market Statistics")
            ms1, ms2, ms3, ms4 = st.columns(4)
            with ms1:
                st.metric("Period High", f"{currency}{high_52w:,.2f}")
                st.caption("Maximum stock price during the selected period.")
            with ms2:
                st.metric("Period Low", f"{currency}{low_52w:,.2f}")
                st.caption("Minimum stock price during the selected period.")
            with ms3:
                st.metric("Avg Daily Volume", f"{avg_vol:,.0f}")
                st.caption("Average shares traded daily during this period.")
            with ms4:
                st.metric("Annual Volatility", f"{annual_vol:.2f}%")
                st.caption("Annualized volatility based on daily log returns.")
                
            st.markdown("---")
            
            # Key Financials Row 2 (Yahoo Finance stats)
            if info and any(k in info for k in ['marketCap', 'trailingPE', 'totalRevenue', 'profitMargins']):
                st.markdown("#### Yahoo Finance Financials")
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    mcap = info.get('marketCap')
                    st.metric("Market Cap", f"${mcap/1e9:.2f}B" if mcap else "N/A")
                with m2:
                    pe = info.get('trailingPE')
                    st.metric("P/E Ratio", f"{pe:.2f}" if pe else "N/A")
                with m3:
                    rev = info.get('totalRevenue')
                    st.metric("Total Revenue", f"${rev/1e9:.2f}B" if rev else "N/A")
                with m4:
                    margin = info.get('profitMargins')
                    st.metric("Profit Margin", f"{margin*100:.1f}%" if margin else "N/A")

        with tab4:
            st.subheader("📊 Model Performance Evaluation")
            
            # Check if evaluation data is valid for current ticker and period
            eval_valid = False
            if st.session_state.evaluation_data is not None:
                if (st.session_state.evaluation_data.get('ticker') == backend_ticker and 
                    st.session_state.evaluation_data.get('period') == st.session_state.current_period):
                    eval_valid = True
            
            if not eval_valid:
                st.info("The LSTM model has not been trained for this symbol and period yet. Click the button below to train the model and generate performance metrics.")
                eval_train_clicked = st.button("Train and Evaluate Model", use_container_width=True, type="primary")
                if eval_train_clicked:
                    with st.spinner("Training LSTM model on historical data (this may take up to a minute)..."):
                        model, scaler, cols, last_close, eval_metrics = get_lstm_model(data)
                        if model is not None:
                            st.session_state['trained_lstm'] = (model, scaler, cols, last_close, eval_metrics, backend_ticker, st.session_state.current_period)
                            st.session_state.evaluation_data = {
                                **eval_metrics, 
                                'currency': currency,
                                'ticker': backend_ticker,
                                'period': st.session_state.current_period
                            }
                            eval_valid = True
                            st.success("Model trained and evaluated successfully!")
                            st.rerun()
                        else:
                            st.error("Not enough data to train LSTM model.")
            
            if eval_valid and st.session_state.evaluation_data:
                e = st.session_state.evaluation_data
                
                # Detailed metrics cards
                c1, c2, c3, c4 = st.columns(4)
                with c1: 
                    st.metric("RMSE (Root Mean Squared Error)", f"{e['currency']}{e['rmse']:.2f}")
                    st.caption("Standard deviation of the residuals. Lower is better.")
                with c2: 
                    st.metric("R² Score (Coeff. of Det.)", f"{e['r2']:.3f}")
                    st.caption("Proportion of variance explained by model. Closer to 1.0 is better.")
                with c3: 
                    st.metric("MAE (Mean Absolute Error)", f"{e['currency']}{e['mae']:.2f}")
                    st.caption("Average absolute difference between actual & predicted. Lower is better.")
                with c4: 
                    st.metric("Directional Accuracy", f"{e['dir_accuracy']:.1f}%")
                    st.caption("Percentage of times model correctly predicted price direction.")
                
                st.markdown("---")
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=e['actual'], name='Actual Price', line=dict(color='#3b82f6', width=2)))
                fig.add_trace(go.Scatter(y=e['predictions'], name='Predicted Price', line=dict(color='#f59e0b', width=2, dash='dot')))
                fig.update_layout(title="LSTM One-Step-Ahead Prediction vs Actual Price", 
                                  height=450, 
                                  template='plotly_white',
                                  xaxis_title="Test Datapoints (Days)",
                                  yaxis_title=f"Price ({e['currency']})")
                st.plotly_chart(fig, use_container_width=True)
