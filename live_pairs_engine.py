import streamlit as st
import pandas as pd
import numpy as np
import time
import threading
import sqlite3
import yfinance as yf

# =====================================================================
# 1. DATABASE & CONFIGURATION
# =====================================================================
DB_NAME = "live_trading_engine.db"
TICKER_A = "HDFCBANK.NS"  # HDFC Bank on the NSE
TICKER_B = "ICICIBANK.NS" # ICICI Bank on the NSE
POLL_INTERVAL = 5      # Seconds between yfinance API calls
UI_REFRESH_RATE = 2    # Seconds between Streamlit UI updates
LOOKBACK_WINDOW = 30   # Rolling window size for statistics

# --- NEW: RMS & PORTFOLIO CONFIG ---
INITIAL_CAPITAL = 1000000.0  # ₹10 Lakhs Starting Cash
TRADE_QTY_A = 100            # Base number of shares to trade per signal
MAX_DRAWDOWN = 0.05          # 5% max portfolio loss allowed
ENTRY_Z_SCORE = 2.0          # Z-score threshold to enter a trade
EXIT_Z_SCORE = 0.5           # Z-score threshold to close the trade and take profit

def init_db():
    """Create a lightweight local database table to hold the engine state."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS system_state (
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            asset_a_price REAL,
            asset_b_price REAL,
            hedge_ratio REAL,
            spread REAL,
            z_score REAL,
            signal TEXT
        )
    """)
    
    # NEW: Portfolio State Table (Maintains Cash and Open Positions)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS portfolio (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            cash REAL,
            pos_a INTEGER,
            pos_b INTEGER,
            status TEXT
        )
    """)
    # Insert initial starting capital if it doesn't exist
    cursor.execute("INSERT OR IGNORE INTO portfolio (id, cash, pos_a, pos_b, status) VALUES (1, ?, 0, 0, 'ACTIVE')", (INITIAL_CAPITAL,))
    
    # NEW: Order Tracking Ledger
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS trade_ledger (
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            action TEXT,
            ticker TEXT,
            qty INTEGER,
            price REAL
        )
    """)
    
    conn.commit()
    conn.close()

# =====================================================================
# 2. BACKGROUND WORKER: DATA INGESTION & MATH ENGINE
# =====================================================================
def fetch_latest_price(ticker_obj):
    """Safely fetch the latest price using 1-minute historical data."""
    try:
        hist = ticker_obj.history(period="1d", interval="1m")
        if not hist.empty:
            return hist.iloc[-1]['Close']
    except Exception:
        pass
    return None

def background_live_data_fetcher():
    """Polls real-time web data, computes OLS hedge ratio, and updates DB."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    ticker_a = yf.Ticker(TICKER_A)
    ticker_b = yf.Ticker(TICKER_B)
    
    history_a = []
    history_b = []
    spread_history = []
    
    print(f"🚀 Live Engine Started for {TICKER_A} and {TICKER_B}...")
    
    while True:
        try:
            price_a = fetch_latest_price(ticker_a)
            price_b = fetch_latest_price(ticker_b)
            
            # Injecting tiny random noise to keep the charts moving 
            # if testing while the market is closed. Remove in production!
            if price_a and price_b:
                price_a += np.random.normal(0, 0.05)
                price_b += np.random.normal(0, 0.05)
            
            if price_a is None or price_b is None:
                time.sleep(POLL_INTERVAL)
                continue
                
            # Maintain rolling history for regression
            history_a.append(price_a)
            history_b.append(price_b)
            
            if len(history_a) > LOOKBACK_WINDOW:
                history_a.pop(0)
                history_b.pop(0)
                
            # Dynamic Hedge Ratio (Beta) using Ordinary Least Squares (OLS)
            if len(history_a) > 5:
                # polyfit(x, y, 1) returns [slope, intercept]
                beta, _ = np.polyfit(history_b, history_a, 1)
            else:
                beta = 1.0 # Default fallback until buffer fills
                
            # Calculate the spread
            current_spread = price_a - (beta * price_b)
            spread_history.append(current_spread)
            
            if len(spread_history) > LOOKBACK_WINDOW:
                spread_history.pop(0)
                
            # Compute statistical metrics (Z-Score)
            mean = np.mean(spread_history)
            std = np.std(spread_history) if np.std(spread_history) > 0 else 1.0
            z_score = (current_spread - mean) / std if len(spread_history) > 5 else 0.0
            
            # --- NEW: RMS & SIMULATED EXECUTION LOGIC ---
            # Fetch current portfolio inventory
            cursor.execute("SELECT cash, pos_a, pos_b, status FROM portfolio WHERE id=1")
            cash, pos_a, pos_b, status = cursor.fetchone()
            
            # RMS Check: Calculate Current Total Equity & Drawdown
            equity = cash + (pos_a * price_a) + (pos_b * price_b)
            drawdown = (INITIAL_CAPITAL - equity) / INITIAL_CAPITAL
            
            # Hard Stop Loss: Freeze system if drawdown exceeded
            if drawdown > MAX_DRAWDOWN:
                status = 'HALTED_MAX_LOSS'
                
            signal = "NEUTRAL"
            
            # Only allow trading if RMS status is ACTIVE
            if status == 'ACTIVE':
                # Entry Logic: SHORT SPREAD
                if z_score > ENTRY_Z_SCORE and pos_a == 0:
                    signal = "SHORT SPREAD EXECUTED"
                    qty_b = int(TRADE_QTY_A * beta) # Hedge ratio dynamically sizes Leg B
                    
                    # Execute: Sell A, Buy B
                    cash += (TRADE_QTY_A * price_a) - (qty_b * price_b)
                    pos_a -= TRADE_QTY_A
                    pos_b += qty_b
                    
                    cursor.execute("INSERT INTO trade_ledger (action, ticker, qty, price) VALUES ('SELL', ?, ?, ?)", (TICKER_A, TRADE_QTY_A, price_a))
                    cursor.execute("INSERT INTO trade_ledger (action, ticker, qty, price) VALUES ('BUY', ?, ?, ?)", (TICKER_B, qty_b, price_b))
                
                # Entry Logic: LONG SPREAD
                elif z_score < -ENTRY_Z_SCORE and pos_a == 0:
                    signal = "LONG SPREAD EXECUTED"
                    qty_b = int(TRADE_QTY_A * beta)
                    
                    # Execute: Buy A, Sell B
                    cash -= (TRADE_QTY_A * price_a) - (qty_b * price_b)
                    pos_a += TRADE_QTY_A
                    pos_b -= qty_b
                    
                    cursor.execute("INSERT INTO trade_ledger (action, ticker, qty, price) VALUES ('BUY', ?, ?, ?)", (TICKER_A, TRADE_QTY_A, price_a))
                    cursor.execute("INSERT INTO trade_ledger (action, ticker, qty, price) VALUES ('SELL', ?, ?, ?)", (TICKER_B, qty_b, price_b))
                
                # Exit Logic: Take Profit when Z-score reverts near 0
                elif abs(z_score) < EXIT_Z_SCORE and pos_a != 0:
                    signal = "EXIT POSITION (MEAN REVERTED)"
                    
                    # Flatten positions (Adding pos * price handles both closing longs and covering shorts algebraically)
                    cash += (pos_a * price_a) + (pos_b * price_b) 
                    
                    cursor.execute("INSERT INTO trade_ledger (action, ticker, qty, price) VALUES ('FLATTEN', ?, ?, ?)", (TICKER_A, abs(pos_a), price_a))
                    cursor.execute("INSERT INTO trade_ledger (action, ticker, qty, price) VALUES ('FLATTEN', ?, ?, ?)", (TICKER_B, abs(pos_b), price_b))
                    
                    pos_a = 0
                    pos_b = 0
                else:
                    if pos_a > 0: signal = "HOLDING LONG SPREAD"
                    elif pos_a < 0: signal = "HOLDING SHORT SPREAD"
                    else: signal = "NEUTRAL"
            else:
                signal = f"RMS LOCKOUT: {status}"

            # Update Portfolio and System State Databases
            cursor.execute("UPDATE portfolio SET cash=?, pos_a=?, pos_b=?, status=?", (cash, pos_a, pos_b, status))
            
            # Write to database
            cursor.execute("""
                INSERT INTO system_state (asset_a_price, asset_b_price, hedge_ratio, spread, z_score, signal)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (price_a, price_b, beta, current_spread, z_score, signal))
            conn.commit()
            
        except Exception as e:
            print(f"❌ Worker Error: {e}")
            
        time.sleep(POLL_INTERVAL)

# Start background thread once per session
if "worker_started" not in st.session_state:
    init_db()
    thread = threading.Thread(target=background_live_data_fetcher, daemon=True)
    thread.start()
    st.session_state["worker_started"] = True

# =====================================================================
# 3. STREAMLIT FRONTEND DASHBOARD
# =====================================================================
st.set_page_config(page_title="Live Pairs Trading Engine", layout="wide")
st.title("⚡ Real-Time Statistical Arbitrage Engine")
st.markdown(f"**Target Pair:** {TICKER_A} & {TICKER_B} | **Method:** Rolling OLS Regression Z-Score")

def fetch_latest_data(limit=60):
    conn = sqlite3.connect(DB_NAME)
    try:
        df = pd.read_sql_query(f"SELECT * FROM system_state ORDER BY timestamp DESC LIMIT {limit}", conn)
    except:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df.iloc[::-1] if not df.empty else df

# Fetch state
data_df = fetch_latest_data()

if not data_df.empty:
    latest = data_df.iloc[-1]
    
    # 1. Top Level Metrics
    cols = st.columns(5)
    cols[0].metric(label=f"{TICKER_A} Price", value=f"${latest['asset_a_price']:.2f}")
    cols[1].metric(label=f"{TICKER_B} Price", value=f"${latest['asset_b_price']:.2f}")
    cols[2].metric(label="Dynamic Beta (Hedge Ratio)", value=f"{latest['hedge_ratio']:.3f}")
    cols[3].metric(label="Current Z-Score", value=f"{latest['z_score']:.2f}")
    cols[4].metric(label="Execution Signal", value=latest['signal'])
    
    st.divider()
    
    # --- NEW: PORTFOLIO & RMS DASHBOARD ---
    conn = sqlite3.connect(DB_NAME)
    pf_df = pd.read_sql_query("SELECT * FROM portfolio WHERE id=1", conn)
    ledger_df = pd.read_sql_query("SELECT * FROM trade_ledger ORDER BY timestamp DESC LIMIT 5", conn)
    conn.close()

    if not pf_df.empty:
        pf = pf_df.iloc[0]
        # Calculate real-time mark-to-market equity
        equity = pf['cash'] + (pf['pos_a'] * latest['asset_a_price']) + (pf['pos_b'] * latest['asset_b_price'])
        pnl = equity - INITIAL_CAPITAL
        
        st.subheader("🛡️ Risk Management & Portfolio Inventory")
        pf_cols = st.columns(5)
        pf_cols[0].metric(label="Total Equity (₹)", value=f"₹{equity:,.2f}", delta=f"₹{pnl:,.2f}")
        pf_cols[1].metric(label="Available Cash (₹)", value=f"₹{pf['cash']:,.2f}")
        pf_cols[2].metric(label=f"{TICKER_A} Inventory", value=f"{pf['pos_a']} shares")
        pf_cols[3].metric(label=f"{TICKER_B} Inventory", value=f"{pf['pos_b']} shares")
        
        # Color code the RMS Status
        rms_color = "normal" if pf['status'] == "ACTIVE" else "inverse"
        pf_cols[4].metric(label="RMS Status", value=pf['status'], delta="System Live" if pf['status']=="ACTIVE" else "System Halted", delta_color=rms_color)
        
        if not ledger_df.empty:
            with st.expander("View Recent Order Ledger", expanded=True):
                st.dataframe(ledger_df, use_container_width=True)
                
    st.divider()

    # 2. Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Rolling Z-Score Timeline")
        st.line_chart(data_df.set_index('timestamp')['z_score'], height=300)
        
    with col2:
        st.subheader("Live Price Divergence")
        prices_df = data_df[['timestamp', 'asset_a_price', 'asset_b_price']].set_index('timestamp')
        prices_df.columns = [TICKER_A, TICKER_B]
        st.line_chart(prices_df, height=300)
        
    # 3. Recent Logs
    st.subheader("Engine Activity Logs")
    # Clean up dataframe for display
    display_df = data_df[['timestamp', 'asset_a_price', 'asset_b_price', 'hedge_ratio', 'z_score', 'signal']].copy()
    display_df = display_df.sort_values(by='timestamp', ascending=False).head(10)
    st.dataframe(display_df, use_container_width=True)

else:
    st.info("Initializing background worker. Waiting for first market ticks...")

# Auto-refresh the UI every X seconds
time.sleep(UI_REFRESH_RATE)
st.rerun()