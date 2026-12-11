import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt import plotting
import matplotlib.pyplot as plt
import io
from datetime import date
import math

from roth_tax import (
    BRACKET_COL_MAX,
    BRACKET_COL_MIN,
    BRACKET_COL_RATE,
    DEFAULT_TAX_YEAR,
    FILING_STATUSES,
    build_roth_summary_csv,
    calculate_roth_conversion_taxes,
    compute_baseline_income,
    get_default_brackets_df,
    get_default_standard_deduction,
)

_COLUMN_MAP = {
    "symbol": "ticker", "ticker": "ticker", "ticker symbol": "ticker",
    "shares": "shares", "quantity": "shares", "qty": "shares", "qty #": "shares", "units": "shares",
    "description": "name", "investment name": "name", "investment": "name", "fund": "name", "fund name": "name",
    "account number": "account", "account name": "account", "account name/number": "account", "account": "account",
    "institution": "institution", "brokerage": "institution",
}
_CASH_TICKERS = {'CASH', 'FCASH', 'SPAXX', 'VMFXX', 'VMMXX', 'FDRXX', 'FZFXX', 'SPRXX'}
_FOOTER_INDICATORS = {'TOTAL', 'PENDING', 'PENDING ACTIVITY', 'NAN', 'N/A'}

# Page Configuration
st.set_page_config(page_title="Local Portfolio Optimizer", layout="wide")
st.title("Self-Hosted Portfolio Analyzer & Frontier Comparison")
st.divider()

# Cache data to prevent Yahoo Finance rate-limiting/blocking inside your container
@st.cache_data(ttl="1d")
def load_data(tickers, start, end):
    try:
        data = yf.download(tickers, start=start, end=end)['Close']
        return data
    except Exception as e:
        st.error(f"Error fetching data from Yahoo Finance: {e}")
        return pd.DataFrame()

@st.cache_data(ttl="15m")
def fetch_current_price(ticker):
    try:
        t = yf.Ticker(ticker)
        info = t.info
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price:
            return float(price)
        hist = t.history(period="1d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
        return None
    except:
        return None

def parse_brokerage_csv(uploaded_file):
    try:
        keywords = {
            'symbol', 'ticker', 'ticker symbol', 'shares', 'quantity', 'qty', 'units',
            'description', 'fund name', 'investment name', 'account', 'institution', 'brokerage',
        }
        # Check if it's an Excel file (case-insensitive)
        if uploaded_file.name.lower().endswith('.xlsx'):
            raw_df = pd.read_excel(uploaded_file, header=None)
            header_idx = -1
            for i, row in raw_df.iterrows():
                row_vals = {str(v).strip().strip('"').lower() for v in row.dropna().tolist()}
                if len(row_vals.intersection(keywords)) >= 2:
                    header_idx = i
                    break

            if header_idx == -1:
                return None, None, "Could not find recognizable column headers."

            df = raw_df.iloc[header_idx + 1:].copy()
            df.columns = [str(c) for c in raw_df.iloc[header_idx].tolist()]
            df = df.reset_index(drop=True)
        else:
            raw_text = uploaded_file.getvalue().decode("utf-8-sig")
            lines = raw_text.splitlines()
            
            header_idx = -1
            for i, line in enumerate(lines):
                row_vals = set([v.strip().strip('"').lower() for v in line.split(',')])
                if len(row_vals.intersection(keywords)) >= 2:
                    header_idx = i
                    break
                    
            if header_idx == -1:
                return None, None, "Could not find recognizable column headers."
            
            csv_content = "\n".join(lines[header_idx:])
            df = pd.read_csv(io.StringIO(csv_content))
            
        original_cols = set([str(c).strip().lower() for c in df.columns])
        
        detected_source = "Unknown (Generic)"
        if {"quantity", "description", "cost basis per share"}.issubset(original_cols):
            detected_source = "Fidelity"
        elif {"last price $", "value $", "price paid $"}.intersection(original_cols):
            detected_source = "E*Trade"
        elif {"ticker symbol", "fund name"}.issubset(original_cols):
            detected_source = "T. Rowe Price"
            
        
        new_cols = []
        seen_counts = {}
        for col in df.columns:
            clean_col = str(col).strip().lower()
            for char in ['$', '%', '#']:
                clean_col = clean_col.replace(char, '').strip()
            mapped = _COLUMN_MAP.get(clean_col, clean_col)
            count = seen_counts.get(mapped, 0)
            seen_counts[mapped] = count + 1
            new_cols.append(mapped if count == 0 else f"{mapped}_{count}")
        df.columns = new_cols
        
        if "ticker" not in df.columns or "shares" not in df.columns:
            return None, None, f"Missing required columns. Found: {', '.join(df.columns)}"
            
        for col in df.columns:
            if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
                df[col] = (
                    df[col]
                    .astype("string")
                    .str.replace('$', '', regex=False)
                    .str.replace(',', '', regex=False)
                    .str.replace('%', '', regex=False)
                    .str.strip()
                )
                
        df['shares'] = pd.to_numeric(df['shares'], errors='coerce')
        
        df = df.dropna(subset=['ticker', 'shares'])
        df = df[df['shares'] > 0]
        df['ticker'] = df['ticker'].str.upper()
        
        df = df[~df['ticker'].isin(_CASH_TICKERS)]
        df = df[~df['ticker'].str.endswith('**', na=False)]
        
        df = df[~df['ticker'].isin(_FOOTER_INDICATORS)]
        
        return df, detected_source, None
    except Exception as e:
        return None, None, f"Error parsing file: {e}"

def compute_portfolio_tax(holdings, federal_marginal, ltcg_rate, state_rate, niit_rate):
    """
    Implements IRS-compliant portfolio-wide netting (Schedule D logic).
    
    Args:
        holdings: list of dicts, each with keys: ticker, basis, shares, holding, current_price
        federal_marginal: float, marginal tax rate % (e.g. 24.0)
        ltcg_rate: float, long-term capital gains rate % (e.g. 15.0)
        state_rate: float, state capital gains rate % (e.g. 0.0)
        niit_rate: float, NIIT rate % (e.g. 3.8 or 0.0)
    
    Returns: dict with all netting waterfall values
    """
    st_gains = 0.0
    st_losses = 0.0
    lt_gains = 0.0
    lt_losses = 0.0
    
    for h in holdings:
        pl = (h["current_price"] - h["basis"]) * h["shares"]
        is_short = "< 1 Year" in h["holding"]
        if pl >= 0:
            if is_short:
                st_gains += pl
            else:
                lt_gains += pl
        else:
            if is_short:
                st_losses += pl
            else:
                lt_losses += pl
    
    net_st = st_gains + st_losses
    net_lt = lt_gains + lt_losses
    
    st_combined_rate = (federal_marginal + state_rate + niit_rate) / 100.0
    lt_combined_rate = (ltcg_rate + state_rate + niit_rate) / 100.0
    
    # Cross-category netting per IRS Schedule D rules
    if net_st >= 0 and net_lt >= 0:
        tax_on_st = net_st * st_combined_rate
        tax_on_lt = net_lt * lt_combined_rate
        overall_net = net_st + net_lt
        ordinary_income_deduction = 0.0
        carryforward = 0.0
    elif net_st < 0 and net_lt < 0:
        total_loss = net_st + net_lt
        tax_on_st = 0.0
        tax_on_lt = 0.0
        overall_net = total_loss
        ordinary_income_deduction = min(abs(total_loss), 3000.0)
        carryforward = max(0, abs(total_loss) - 3000.0)
    elif net_st >= 0 and net_lt < 0:
        cross_netted = net_st + net_lt
        if cross_netted >= 0:
            tax_on_st = cross_netted * st_combined_rate
            tax_on_lt = 0.0
            ordinary_income_deduction = 0.0
            carryforward = 0.0
        else:
            tax_on_st = 0.0
            tax_on_lt = 0.0
            ordinary_income_deduction = min(abs(cross_netted), 3000.0)
            carryforward = max(0, abs(cross_netted) - 3000.0)
        overall_net = cross_netted
    else:  # net_st < 0 and net_lt >= 0
        cross_netted = net_lt + net_st
        if cross_netted >= 0:
            tax_on_st = 0.0
            tax_on_lt = cross_netted * lt_combined_rate
            ordinary_income_deduction = 0.0
            carryforward = 0.0
        else:
            tax_on_st = 0.0
            tax_on_lt = 0.0
            ordinary_income_deduction = min(abs(cross_netted), 3000.0)
            carryforward = max(0, abs(cross_netted) - 3000.0)
        overall_net = cross_netted
    
    total_tax = tax_on_st + tax_on_lt
    ordinary_income_tax_benefit = ordinary_income_deduction * (federal_marginal / 100.0)
    
    return {
        "st_gains": st_gains, "st_losses": st_losses,
        "lt_gains": lt_gains, "lt_losses": lt_losses,
        "net_st": net_st, "net_lt": net_lt,
        "overall_net": overall_net,
        "tax_on_st": tax_on_st, "tax_on_lt": tax_on_lt,
        "total_tax": total_tax,
        "st_combined_rate": st_combined_rate,
        "lt_combined_rate": lt_combined_rate,
        "ordinary_income_deduction": ordinary_income_deduction,
        "ordinary_income_tax_benefit": ordinary_income_tax_benefit,
        "carryforward": carryforward,
    }

# Setup Sidebar top level selector
active_tool = st.sidebar.radio("Active Tool", [
    "💼 Total Portfolio Calculator",
    "🧾 Tax-Loss Harvesting Simulator",
    "📈 Portfolio Optimizer",
    "🏠 Home Equity Calculator",
    "🔄 Roth IRA Conversion Tax Calculator"
])
st.sidebar.markdown("---")


# --- TOOL 1: TOTAL PORTFOLIO CALCULATOR ---
if "pc_parsed_holdings" not in st.session_state:
    st.session_state["pc_parsed_holdings"] = None

if active_tool == "💼 Total Portfolio Calculator":
    st.header("💼 Total Portfolio Calculator")
    st.write("Consolidate your holdings across multiple brokerages to see your true total portfolio allocation.")
    
    st.sidebar.header("1. Upload Holdings")
    
    uploaded_files = st.sidebar.file_uploader(
        "Upload CSV files from your brokerages",
        type=["csv", "xlsx"],
        accept_multiple_files=True
    )
    
    generic_template = "ticker,shares,institution\nVFIAX,150.5,Vanguard\nVTSAX,200,Vanguard\nAAPL,50,Fidelity"
    st.sidebar.download_button(
        label="📋 Download Generic Template (for Vanguard, etc.)",
        data=generic_template,
        file_name="holdings_template.csv",
        mime="text/csv"
    )
    st.sidebar.caption(
        "Vanguard does not export positions as CSV. "
        "Use this template to manually enter your Vanguard holdings."
    )
    
    all_holdings = []
    if uploaded_files:
        for file in uploaded_files:
            df, source, err = parse_brokerage_csv(file)
            if err:
                st.sidebar.error(f"{file.name} — Error: {err}")
            elif df is not None and not df.empty:
                df['source_file'] = file.name
                if 'institution' not in df.columns:
                    df['institution'] = source
                else:
                    inst_series = df['institution'].astype("string").str.strip()
                    df['institution'] = inst_series.mask(inst_series.isna() | (inst_series == ""), source)
                all_holdings.append(df)
                st.sidebar.success(f"{file.name} — Loaded {len(df)} holdings (detected: {source})")
        
        if all_holdings:
            combined_df = pd.concat(all_holdings, ignore_index=True)
            st.session_state["pc_parsed_holdings"] = combined_df
        else:
            st.session_state["pc_parsed_holdings"] = None
    else:
        st.session_state["pc_parsed_holdings"] = None

    run_pc = False
    prices = {}
    
    if st.session_state["pc_parsed_holdings"] is not None:
        df = st.session_state["pc_parsed_holdings"]
        unique_tickers = df['ticker'].unique()
        
        st.sidebar.header("2. Price Overrides")
        
        with st.spinner("Fetching live prices..."):
            failed_tickers = []
            for ticker in unique_tickers:
                is_home_equity_row = (
                    ticker == "HOME_EQUITY"
                    or (
                        ticker == "HOME"
                        and "institution" in df.columns
                        and df.loc[df["ticker"] == ticker, "institution"]
                        .astype(str)
                        .str.startswith("Home Equity")
                        .all()
                    )
                )
                if is_home_equity_row:
                    prices[ticker] = 1.0
                    continue
                price = fetch_current_price(ticker)
                if price is None:
                    failed_tickers.append(ticker)
                else:
                    prices[ticker] = price
        
        if failed_tickers:
            st.sidebar.warning(f"⚠️ Could not auto-fetch prices for {len(failed_tickers)} ticker(s). Enter them manually:")
            for ticker in sorted(failed_tickers):
                manual_price = st.sidebar.number_input(
                    f"Price for {ticker}",
                    min_value=0.01,
                    value=1.0,
                    key=f"pc_manual_{ticker}"
                )
                prices[ticker] = manual_price
        
        st.sidebar.markdown("---")
        run_pc = st.sidebar.button("📊 Calculate Portfolio", key="pc_run")
        
        # Store prices so main area can use them
        if run_pc:
            st.session_state["pc_prices"] = prices



if active_tool == "💼 Total Portfolio Calculator" and 'run_pc' in locals() and run_pc and st.session_state.get("pc_parsed_holdings") is not None:
    df = st.session_state["pc_parsed_holdings"].copy()
    prices = st.session_state.get("pc_prices", {})
    
    df['Price'] = df['ticker'].map(prices)
    df['Market Value'] = df['shares'] * df['Price']
    
    total_portfolio_value = df['Market Value'].sum()
    
    if total_portfolio_value > 0:
        df['% of Portfolio'] = df['Market Value'] / total_portfolio_value
    else:
        df['% of Portfolio'] = 0.0
        
    # Display Metrics
    st.subheader("Overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("💰 Total Portfolio Value", f"${total_portfolio_value:,.2f}")
    m2.metric("📊 Total Unique Holdings", f"{len(df['ticker'].unique())}")
    m3.metric("🏦 Institutions", f"{df['institution'].nunique()}")
    
    # Display Holdings Table
    st.subheader("Holdings Detail")
    
    # Select and rename columns for display
    display_cols = ['ticker', 'shares', 'Price', 'Market Value', '% of Portfolio', 'source_file', 'institution']
    if 'name' in df.columns:
        display_cols.insert(1, 'name')
        
    display_df = df[display_cols].copy()
    display_df = display_df.sort_values(by='Market Value', ascending=False).reset_index(drop=True)
    
    # Formatting
    format_dict = {
        'shares': "{:,.2f}",
        'Price': "${:,.2f}",
        'Market Value': "${:,.2f}",
        '% of Portfolio': "{:.2%}"
    }
    
    st.dataframe(display_df.style.format(format_dict))
    
    # Download button for consolidated report
    csv_buffer = io.StringIO()
    csv_buffer.write(f'Total Market Value,"${total_portfolio_value:,.2f}"\n')
    csv_buffer.write("\n\n\n")  # Rows 2, 3, 4 blank; df header lands on row 5
    display_df.to_csv(csv_buffer, index=False)
    csv_export = csv_buffer.getvalue()
    st.download_button(
        label="📥 Download Consolidated Report",
        data=csv_export,
        file_name=f"{date.today().isoformat()}.csv",
        mime="text/csv"
    )
    
    # Charts and Breakdown
    st.subheader("Portfolio Allocation")
    col1, col2 = st.columns(2)
    
    with col1:
        # Aggregate by ticker for pie chart
        ticker_agg = df.groupby('ticker')['Market Value'].sum().reset_index()
        ticker_agg = ticker_agg.sort_values(by='Market Value', ascending=False)
        
        # Group top 10 and "Other"
        top_n = 10
        if len(ticker_agg) > top_n:
            top_tickers = ticker_agg.iloc[:top_n]
            other_value = ticker_agg.iloc[top_n:]['Market Value'].sum()
            other_row = pd.DataFrame({'ticker': ['Other'], 'Market Value': [other_value]})
            plot_df = pd.concat([top_tickers, other_row])
        else:
            plot_df = ticker_agg
            
        fig1, ax1 = plt.subplots(figsize=(8, 8))
        ax1.pie(plot_df['Market Value'], labels=plot_df['ticker'], autopct='%1.1f%%', startangle=90, counterclock=False)
        ax1.axis('equal')
        st.pyplot(fig1)
        
    with col2:
        st.write("**Institution Breakdown**")
        inst_agg = df.groupby(['institution', 'source_file'])['Market Value'].sum().reset_index()
        inst_agg = inst_agg.sort_values(by='Market Value', ascending=False)
        if total_portfolio_value > 0:
            inst_agg['% of Portfolio'] = inst_agg['Market Value'] / total_portfolio_value
        else:
            inst_agg['% of Portfolio'] = 0.0
            
        st.dataframe(inst_agg.style.format({
            'Market Value': "${:,.2f}",
            '% of Portfolio': "{:.2%}"
        }))
        
        # Concentration Warning
        max_concentration = df.groupby('ticker')['Market Value'].sum().max() / total_portfolio_value if total_portfolio_value > 0 else 0
        if max_concentration > 0.25:
            top_holding = ticker_agg.iloc[0]['ticker']
            st.warning(f"⚠️ **Asset Concentration Risk**: Your top holding ({top_holding}) makes up {max_concentration:.1%} of your portfolio.")# --- TOOL 2: TAX-LOSS HARVESTING SIMULATOR ---
if "tlh_holdings_count" not in st.session_state:
    st.session_state["tlh_holdings_count"] = 2

state_rates = {
    "Alaska": 0.0, "Florida": 0.0, "Nevada": 0.0, "New Hampshire": 0.0, 
    "South Dakota": 0.0, "Tennessee": 0.0, "Texas": 0.0, "Washington": 0.0, "Wyoming": 0.0,
    "California": 13.3, "New York": 10.9, "New Jersey": 10.75, "Oregon": 9.9, "Minnesota": 9.85, 
    "Vermont": 8.75, "Iowa": 8.53, "District of Columbia": 10.75, "Hawaii": 11.0, 
    "Connecticut": 6.99, "Massachusetts": 9.0, "Wisconsin": 7.65, "Maine": 7.15, 
    "South Carolina": 6.5, "Idaho": 5.8, "Montana": 6.75, "Kansas": 5.7, "Nebraska": 6.84, 
    "West Virginia": 6.5, "Arkansas": 4.4, "Georgia": 5.49, "Kentucky": 4.0, "Colorado": 4.4, 
    "Virginia": 5.75, "North Carolina": 4.5, "Michigan": 4.25, "Indiana": 3.05, "Utah": 4.65, 
    "Ohio": 3.5, "Pennsylvania": 3.07, "Illinois": 4.95, "Arizona": 2.5, "New Mexico": 5.9, 
    "Alabama": 5.0, "Missouri": 4.8, "Oklahoma": 4.75, "Louisiana": 4.25, "Mississippi": 5.0, 
    "North Dakota": 1.95, "Rhode Island": 5.99, "Delaware": 6.6, "Maryland": 5.75
}

if active_tool == "🧾 Tax-Loss Harvesting Simulator":
    st.header("🧾 Tax-Loss Harvesting Simulator")
    st.write("Simulate offsetting capital gains by selling assets currently at a loss.")
    
    st.sidebar.header("1. Holdings (Batch Mode)")
    
    input_method = st.sidebar.radio("Input Method", ["Manual Entry", "CSV Upload"])
    
    holdings = []
    if input_method == "CSV Upload":
        csv_file = st.sidebar.file_uploader("Upload Holdings CSV", type=["csv"])
        
        st.sidebar.caption("Required format:")
        st.sidebar.code("ticker,purchase_price,shares,holding_period\nAAPL,150.00,100,long\nPFE,50.00,200,short")
        
        csv_template = "ticker,purchase_price,shares,holding_period\nAAPL,150.00,100,long\nPFE,50.00,200,short"
        st.sidebar.download_button(
            label="📋 Download Template",
            data=csv_template,
            file_name="tlh_template.csv",
            mime="text/csv"
        )
        
        if csv_file is not None:
            try:
                df = pd.read_csv(csv_file)
                df.columns = df.columns.str.strip().str.lower()
                required_columns = ["ticker", "purchase_price", "shares", "holding_period"]
                if not all(col in df.columns for col in required_columns):
                    st.sidebar.error(f"Missing required columns. Expected: {', '.join(required_columns)}")
                else:
                    invalid_rows = []
                    for index, row in df.iterrows():
                        ticker = str(row['ticker']).strip().upper()
                        raw_price = "" if pd.isna(row['purchase_price']) else str(row['purchase_price']).replace('$', '').replace(',', '').strip()
                        raw_shares = "" if pd.isna(row['shares']) else str(row['shares']).replace(',', '').strip()
                        purchase_price = pd.to_numeric(raw_price, errors='coerce')
                        shares = pd.to_numeric(raw_shares, errors='coerce')
                        holding_period = str(row['holding_period']).strip().lower()
                        
                        if not ticker or ticker == 'NAN' or pd.isna(purchase_price) or purchase_price <= 0 or pd.isna(shares) or shares <= 0 or holding_period not in ['short', 'long']:
                            invalid_rows.append(index + 2) # +2 for 1-based indexing and header
                            continue
                            
                        holding = "< 1 Year (Short-Term)" if holding_period == 'short' else "≥ 1 Year (Long-Term)"
                        
                        holdings.append({
                            "ticker": ticker,
                            "basis": float(purchase_price),
                            "shares": float(shares),
                            "holding": holding
                        })
                        
                    if invalid_rows:
                        st.sidebar.warning(f"Skipped {len(invalid_rows)} invalid rows (rows: {', '.join(map(str, invalid_rows[:5]))}{'...' if len(invalid_rows) > 5 else ''})")
                        
                    if holdings:
                        st.sidebar.success(f"Loaded {len(holdings)} valid holdings from CSV.")
                        st.sidebar.dataframe(pd.DataFrame(holdings))
            except Exception as e:
                st.sidebar.error(f"Error parsing CSV: {e}")

    elif input_method == "Manual Entry":
        for i in range(st.session_state["tlh_holdings_count"]):
            st.sidebar.markdown(f"**Holding {i+1}**")
            ticker = st.sidebar.text_input("Ticker", key=f"tlh_ticker_{i}", value="PFE" if i == 0 else ("NVDA" if i==1 else ""))
            basis = st.sidebar.number_input("Purchase Price/Share", min_value=0.01, value=50.0 if i==0 else 200.0, key=f"tlh_basis_{i}")
            shares = st.sidebar.number_input("Shares", min_value=1.0, step=1.0, value=100.0 if i==0 else 50.0, key=f"tlh_shares_{i}")
            holding = st.sidebar.selectbox("Holding Period", ["< 1 Year (Short-Term)", "≥ 1 Year (Long-Term)"], key=f"tlh_holding_{i}")
            st.sidebar.divider()
            
            if ticker:
                holdings.append({
                    "ticker": ticker.strip().upper(),
                    "basis": basis,
                    "shares": shares,
                    "holding": holding
                })

        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button("➕ Add Holding", key="tlh_add"):
                st.session_state["tlh_holdings_count"] += 1
                st.rerun()
        with col2:
            if st.button("🗑️ Remove Last", key="tlh_rem") and st.session_state["tlh_holdings_count"] > 1:
                st.session_state["tlh_holdings_count"] -= 1
                st.rerun()

    st.sidebar.header("2. Tax Configuration")
    federal_marginal = st.sidebar.number_input("Marginal Federal Tax Bracket (%)", value=24.0, key="tlh_marginal")
    ltcg_rate = st.sidebar.number_input("Long-Term Capital Gains Rate (%)", value=15.0, key="tlh_ltcg")
    
    state_list = sorted(list(state_rates.keys()))
    default_state_idx = state_list.index("Texas")
    selected_state = st.sidebar.selectbox("State", state_list, index=default_state_idx, key="tlh_state")
    
    default_state_rate = float(state_rates.get(selected_state, 0.0))
    if "tlh_prev_state" not in st.session_state:
        st.session_state["tlh_prev_state"] = selected_state
    if "tlh_state_rate" not in st.session_state:
        st.session_state["tlh_state_rate"] = default_state_rate
    if selected_state != st.session_state["tlh_prev_state"]:
        st.session_state["tlh_state_rate"] = default_state_rate
        st.session_state["tlh_prev_state"] = selected_state
    state_rate = st.sidebar.number_input("State Capital Gains Rate (%)", min_value=0.0, max_value=100.0, key="tlh_state_rate")
    
    niit_enabled = st.sidebar.checkbox("Include NIIT (3.8%)", value=False, key="tlh_niit", help="Net Investment Income Tax applies to high earners (>$200k single / >$250k married).")
    niit_rate = 3.8 if niit_enabled else 0.0

    run_tlh = st.sidebar.button("🔍 Analyze Tax Impact", key="tlh_run")



if active_tool == "🧾 Tax-Loss Harvesting Simulator" and 'run_tlh' in locals() and run_tlh and len(holdings) > 0:
    with st.spinner("Fetching current prices..."):
        all_holdings_with_prices = []
        for h in holdings:
            cp = fetch_current_price(h["ticker"])
            if cp is None:
                st.warning(f"Could not fetch price for {h['ticker']}. Skipping this holding.")
                continue
            
            unrealized_pl = (cp - h["basis"]) * h["shares"]
            status = "📉 LOSS" if unrealized_pl < 0 else ("📈 GAIN" if unrealized_pl > 0 else "➡️ FLAT")
            
            h_new = h.copy()
            h_new["current_price"] = cp
            h_new["unrealized_pl"] = unrealized_pl
            h_new["status"] = status
            all_holdings_with_prices.append(h_new)

    if len(all_holdings_with_prices) > 0:
        st.subheader("Your Holdings Summary")
        summary_df = pd.DataFrame(all_holdings_with_prices)
        summary_df = summary_df[["ticker", "basis", "current_price", "shares", "unrealized_pl", "status"]]
        summary_df.columns = ["Ticker", "Purchase Price", "Current Price", "Shares", "Unrealized P&L", "Status"]
        
        st.dataframe(summary_df.style.format({
            "Purchase Price": "${:,.2f}", 
            "Current Price": "${:,.2f}", 
            "Unrealized P&L": "${:,.2f}"
        }))

        gain_only_holdings = [h for h in all_holdings_with_prices if h["unrealized_pl"] > 0]
        loss_holdings = [h for h in all_holdings_with_prices if h["unrealized_pl"] < 0]

        if not gain_only_holdings:
            st.info("None of your holdings are currently at a gain. No capital gains tax to analyze.")
        elif not loss_holdings:
            st.info("None of your holdings are at a loss. No harvesting opportunity — both scenarios produce identical results.")

        # Compute Scenarios
        scenario_a = compute_portfolio_tax(gain_only_holdings, federal_marginal, ltcg_rate, state_rate, niit_rate)
        scenario_b = compute_portfolio_tax(all_holdings_with_prices, federal_marginal, ltcg_rate, state_rate, niit_rate)

        st.subheader("📊 IRS Netting Waterfall")
        
        waterfall_data = {
            "Row Label": [
                "Short-Term Gains",
                "Short-Term Losses",
                "Net Short-Term",
                "Long-Term Gains",
                "Long-Term Losses",
                "Net Long-Term",
                "Overall Net Gain/(Loss)",
                "Tax on Short-Term",
                "Tax on Long-Term",
                "Total Capital Gains Tax",
                "$3,000 Ordinary Income Deduction",
                "Tax Benefit of Deduction",
                "Loss Carryforward to Future Years"
            ]
        }
        
        keys = ["st_gains", "st_losses", "net_st", "lt_gains", "lt_losses", "net_lt",
                "overall_net", "tax_on_st", "tax_on_lt", "total_tax",
                "ordinary_income_deduction", "ordinary_income_tax_benefit", "carryforward"]
        
        waterfall_data["Sell Gains Only"] = [f"${scenario_a[k]:,.2f}" for k in keys]
        waterfall_data["Sell All (Harvest Losses)"] = [f"${scenario_b[k]:,.2f}" for k in keys]
        
        st.table(pd.DataFrame(waterfall_data).set_index("Row Label"))

        m1, m2, m3 = st.columns(3)
        
        total_savings = (scenario_a["total_tax"] - scenario_b["total_tax"]) + scenario_b["ordinary_income_tax_benefit"]

        total_gains_a = scenario_a["st_gains"] + scenario_a["lt_gains"]
        eff_rate_a = (scenario_a["total_tax"] / total_gains_a * 100) if total_gains_a > 0 else 0.0
        
        total_gains_b = scenario_b["st_gains"] + scenario_b["lt_gains"]
        eff_rate_b = (scenario_b["total_tax"] / total_gains_b * 100) if total_gains_b > 0 else 0.0

        total_sale_proceeds = sum(h["current_price"] * h["shares"] for h in all_holdings_with_prices)
        net_cash = total_sale_proceeds - scenario_b["total_tax"]

        m1.metric("💰 Total Tax Savings", f"${total_savings:,.2f}")
        m2.metric("📉 Effective Tax Rate", f"{eff_rate_b:.1f}%", f"{eff_rate_b - eff_rate_a:+.1f}% vs Gains Only", delta_color="inverse")
        m3.metric("📊 Net Cash After Tax", f"${net_cash:,.2f}")

        if scenario_b["carryforward"] > 0:
            st.info(f"📋 You have **${scenario_b['carryforward']:,.2f}** in capital losses that exceed your gains plus the $3,000 deduction. This amount carries forward to offset capital gains in future tax years.")

        st.subheader("Tax Impact Comparison")
        
        labels = ["Total Tax"]
        tax_a = [scenario_a["total_tax"]]
        tax_b = [scenario_b["total_tax"]]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        rects1 = ax.bar(x - width/2, tax_a, width, label='Sell Gains Only', color='indianred')
        rects2 = ax.bar(x + width/2, tax_b, width, label='Sell All + Harvest', color='mediumseagreen')

        ax.set_ylabel('Total Capital Gains Tax ($)')
        ax.set_title('Total Tax: Gains Only vs. With Harvesting')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()

        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'${height:,.0f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),  
                            textcoords="offset points",
                            ha='center', va='bottom')

        autolabel(rects1)
        autolabel(rects2)

        st.pyplot(fig)

if active_tool == "🧾 Tax-Loss Harvesting Simulator":
    with st.expander("⚠️ Important Disclaimer"):
        st.write("""
        This tool is for educational and illustrative purposes only and does not constitute tax, legal, or investment advice. 
        Consult a qualified tax professional before making any investment decisions. 
        This calculator uses simplified assumptions and does not account for wash-sale rules (IRS 30-day rule), 
        alternative minimum tax (AMT), complex multi-lot cost basis calculations, qualified dividends, 
        or capital loss carryforward rules beyond the current tax year.
        """)

# --- TOOL 3: PORTFOLIO OPTIMIZER ---
if active_tool == "📈 Portfolio Optimizer":
    st.header("📈 Portfolio Optimizer")
    st.write("Compare your actual portfolio against the efficient frontier locally and privately.")
    
    # --- SIDEBAR CONTROLS ---
    st.sidebar.header("1. Asset Selection")
    tickers_input = st.sidebar.text_input("Enter Tickers (comma-separated)", "VTI, VXUS")
    
    st.sidebar.markdown("**— OR —**")
    po_csv = st.sidebar.file_uploader("Upload Tickers CSV", type=["csv"], key="po_csv_upload")
    po_template = "ticker,weight\nVTI,60\nVXUS,25\nBND,15"
    st.sidebar.download_button(
        "📋 Download Optimizer Template",
        data=po_template,
        file_name="optimizer_template.csv",
        mime="text/csv"
    )
    
    start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2016-01-01"))
    
    # 1. Initialize the session state for the end date if it doesn't exist
    if "end_date_key" not in st.session_state:
        st.session_state["end_date_key"] = pd.to_datetime("today").date()
    
    # 2. Define the callback function to reset the state to today
    def set_today():
        st.session_state["end_date_key"] = pd.to_datetime("today").date()
    
    # 3. Create a side-by-side layout in the sidebar
    col1, col2 = st.sidebar.columns([3, 2])
    with col1:
        # Tie the date input to the session state key
        end_date = st.date_input("End Date", key="end_date_key")
    with col2:
        st.write("") # Adds a little vertical spacing to align the button
        st.write("")
        st.button("Today", on_click=set_today)
    
    if po_csv is not None:
        tickers = []
        csv_weights = None
        try:
            csv_df = pd.read_csv(po_csv)
            csv_df.columns = [str(c).strip().lower() for c in csv_df.columns]
            if "ticker" not in csv_df.columns:
                st.sidebar.error("Uploaded CSV is missing the required 'ticker' column.")
            else:
                csv_df = csv_df.copy()
                csv_df["ticker"] = csv_df["ticker"].astype("string").str.strip().str.upper()
                csv_df = csv_df[csv_df["ticker"].notna() & (csv_df["ticker"] != "") & (csv_df["ticker"] != "NAN")]
                if "weight" in csv_df.columns:
                    csv_df["weight_num"] = pd.to_numeric(csv_df["weight"], errors="coerce")
                    csv_weights = {}
                    for _, row in csv_df.iterrows():
                        t = str(row["ticker"])
                        w = row["weight_num"]
                        if pd.notna(w):
                            csv_weights[t] = (csv_weights.get(t) or 0.0) + float(w)
                        elif t not in csv_weights:
                            csv_weights[t] = None
                tickers = list(dict.fromkeys(csv_df["ticker"].tolist()))
        except Exception as e:
            st.sidebar.error(f"Error reading Optimizer CSV: {e}")
    else:
        tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_input.split(",") if t.strip()))
        csv_weights = None
    
    st.sidebar.header("2. Your Current Allocation (%)")
    current_weights = {}
    
    if tickers:
        default_weight = float(100.0 / len(tickers))
        clamped_weights = False
        for ticker in tickers:
            raw_val = csv_weights.get(ticker, default_weight) if csv_weights else default_weight
            default_val = float(raw_val) if raw_val is not None and not math.isnan(float(raw_val)) else default_weight
            if default_val < 0.0 or default_val > 100.0:
                default_val = min(100.0, max(0.0, default_val))
                clamped_weights = True
            current_weights[ticker] = st.sidebar.number_input(
                f"{ticker} Weight (%)", 
                min_value=0.0, 
                max_value=100.0, 
                value=default_val,
                step=0.1,
                format="%.2f"
            )
        if clamped_weights:
            st.sidebar.warning("⚠️ Some CSV weights were outside 0–100% and were clamped.")
    
    total_weight = sum(current_weights.values())
    st.sidebar.write(f"**Total Specified:** {total_weight:.2f}%")
    
    if abs(total_weight - 100.0) > 0.01:
        st.sidebar.warning("⚠️ Weights do not equal 100%. They will be mathematically normalized for accurate comparison.")
    
    # --- OPTIMIZATION CONSTRAINTS ---
    st.sidebar.header("3. Optimization Constraints")
    min_weight_pct = st.sidebar.number_input(
        "Min Allocation per Asset (%)", 
        min_value=0.0, 
        max_value=100.0, 
        value=1.0,  # Default to forcing at least 1% in every asset
        step=1.0,
        help="Force the optimizer to hold at least this percentage of every asset to ensure diversification."
    )
    
    # Convert percentage to a decimal for the math engine
    min_weight_bound = min_weight_pct / 100.0
    
    # Mathematical Validation: Ensure the constraint is physically possible
    if tickers and (min_weight_bound * len(tickers) > 1.0):
        st.sidebar.error(f"❌ Impossible Constraint! A minimum of {min_weight_pct}% across {len(tickers)} assets equals {min_weight_pct * len(tickers)}%. It must be 100% or less.")
        st.stop()
    
    # --- NEW: TARGET RISK INPUT ---
    st.sidebar.header("4. Target Risk Profile")
    target_vol_pct = st.sidebar.number_input(
        "Max Tolerable Volatility (%)", 
        min_value=1.0, 
        max_value=100.0, 
        value=15.0,  # Example: 15% annual volatility
        step=1.0,
        help="Finds the absolute maximum return possible without exceeding this volatility level."
    )
    target_vol_bound = target_vol_pct / 100.0
    
    run_analysis = st.sidebar.button("Run Comparison Analysis")

# The action output happens in main area if button clicked
if active_tool == "📈 Portfolio Optimizer" and 'run_analysis' in locals() and run_analysis and tickers:
    with st.spinner("Processing local financial data..."):
        data = load_data(tickers, start_date, end_date)
        
        if isinstance(data, pd.Series):
            data = data.to_frame(name=tickers[0])

        if data.empty:
            st.error("No historical data found. Please check ticker spellings or network configuration.")
            st.stop()

        valid_cols = [c for c in data.columns if data[c].dropna().shape[0] >= 2]
        dropped_tickers = [c for c in data.columns if c not in valid_cols]
        if dropped_tickers:
            st.warning(
                f"⚠️ No usable historical price data for: {', '.join(map(str, dropped_tickers))}. "
                "Excluded from analysis."
            )
        data = data[valid_cols].dropna(how="all")

        if data.empty or len(data.columns) == 0:
            st.error("No usable historical price data remained after filtering invalid tickers.")
            st.stop()

        actual_tickers = data.columns.tolist()
        
        try:
            mu = expected_returns.mean_historical_return(data)
            S = risk_models.sample_cov(data)

            user_w_vector = np.array([current_weights[t] for t in actual_tickers])
            if np.sum(user_w_vector) > 0:
                user_w_vector = user_w_vector / np.sum(user_w_vector)
            else:
                st.error("Total allocation cannot be 0%.")
                st.stop()

            risk_free_rate = 0.0455  # Updated to ~4.55% (10-Year Treasury proxy)
            current_return = np.dot(user_w_vector, mu)
            current_volatility = np.sqrt(np.dot(user_w_vector.T, np.dot(S, user_w_vector)))
            current_sharpe = (
                (current_return - risk_free_rate) / current_volatility if current_volatility > 0 else 0.0
            )

            # Apply the weight bounds to the Max Sharpe Optimizer
            ef_max = EfficientFrontier(mu, S, weight_bounds=(min_weight_bound, 1.0))
            ef_max.max_sharpe(risk_free_rate=risk_free_rate)
            max_s_weights = ef_max.clean_weights()
            max_s_ret, max_s_vol, max_s_sharpe = ef_max.portfolio_performance(risk_free_rate=risk_free_rate)

            # Apply the weight bounds to the Min Volatility Optimizer
            ef_min = EfficientFrontier(mu, S, weight_bounds=(min_weight_bound, 1.0))
            ef_min.min_volatility()
            min_v_weights = ef_min.clean_weights()
            min_v_ret, min_v_vol, min_v_sharpe = ef_min.portfolio_performance(risk_free_rate=risk_free_rate)

            # --- NEW: Apply the weight bounds to the Target Risk Optimizer ---
            ef_target = EfficientFrontier(mu, S, weight_bounds=(min_weight_bound, 1.0))
            target_solved = False
            target_weights = {}
            try:
                # Maximize return for a target volatility
                ef_target.efficient_risk(target_volatility=target_vol_bound)
                target_weights = ef_target.clean_weights()
                target_ret, target_vol_actual, target_sharpe = ef_target.portfolio_performance(risk_free_rate=risk_free_rate)
                target_solved = True
            except ValueError:
                # Catches error if user sets a target volatility lower than the mathematical minimum possible
                target_ret, target_vol_actual, target_sharpe = 0, 0, 0
                st.warning(f"⚠️ Target volatility of {target_vol_pct}% is lower than the absolute minimum volatility possible for these assets. Adjusting skipped.")

            # --- METRICS ---
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("📋 Your Portfolio Sharpe", f"{current_sharpe:.2f}")
                st.caption(f"Return: {current_return:.2%} | Volatility: {current_volatility:.2%}")
            with m2:
                st.metric("🏆 Max Sharpe Benchmark", f"{max_s_sharpe:.2f}", f"{max_s_sharpe - current_sharpe:+.2f} vs Yours")
                st.caption(f"Return: {max_s_ret:.2%} | Volatility: {max_s_vol:.2%}")
            with m3:
                st.metric("🛡️ Min Volatility Benchmark", f"{min_v_vol:.2%}", f"{current_volatility - min_v_vol:+.2%} Risk Diff", delta_color="inverse")
                st.caption(f"Return: {min_v_ret:.2%} | Sharpe: {min_v_sharpe:.2f}")

            # --- PLOTTING ---
            st.subheader("📈 Efficient Frontier Mapping")
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Apply the weight bounds to the plotting engine so the curve reflects your constraints
            ef_plot = EfficientFrontier(mu, S, weight_bounds=(min_weight_bound, 1.0))
            plotting.plot_efficient_frontier(ef_plot, ax=ax, show_assets=True)
            
            ax.scatter(max_s_vol, max_s_ret, marker="*", s=250, c="gold", label="Max Sharpe Portfolio", zorder=5)
            ax.scatter(min_v_vol, min_v_ret, marker="D", s=150, c="green", label="Minimum Volatility", zorder=5)
            ax.scatter(current_volatility, current_return, marker="X", s=300, c="red", label="YOUR PORTFOLIO", zorder=6)
            
            # --- NEW: Plot the Target Risk point if it exists ---
            if target_solved:
                ax.scatter(target_vol_actual, target_ret, marker="P", s=200, c="blue", label=f"Max Return for ≤{target_vol_pct}% Risk", zorder=5)
            
            ax.set_title(f"Your Allocation vs Optimal Frontiers (Min Allocation: {min_weight_pct}%)")
            ax.set_xlabel("Annual Volatility (Risk)")
            ax.set_ylabel("Expected Annual Return")
            ax.legend(loc="upper left")
            ax.grid(True, linestyle="--", alpha=0.5)
            
            st.pyplot(fig)

            # --- DATA TABLE ---
            st.subheader("📊 Target Allocation Adjustments")
            
            # --- NEW: Include the dynamically named Target Risk column ---
            comparison_data = {
                "Your Normalized Allocation": [f"{user_w_vector[i]:.2%}" for i, t in enumerate(actual_tickers)],
                "Max Sharpe Target": [f"{max_s_weights[t]:.2%}" for t in actual_tickers],
                "Min Volatility Target": [f"{min_v_weights[t]:.2%}" for t in actual_tickers],
                f"Max Return at {target_vol_pct}% Risk": [f"{target_weights[t]:.2%}" if target_solved else "N/A" for t in actual_tickers]
            }
            
            df_compare = pd.DataFrame(comparison_data, index=actual_tickers)
            st.table(df_compare)

        except Exception as e:
            st.error(f"Mathematical Optimization Error: {e}")
            st.info("This usually happens if constraints are too strict (e.g., forcing a high minimum weight on perfectly correlated assets). Try lowering your minimum allocation.")

# --- TOOL 4: HOME EQUITY CALCULATOR ---
if active_tool == "🏠 Home Equity Calculator":
    st.header("🏠 Home Equity Calculator")
    st.write("Model your house as an asset and export it in a format compatible with the Total Portfolio Calculator.")
    
    st.sidebar.header("House Inputs")
    
    # Session state for inputs so they persist
    if "he_total_cost" not in st.session_state:
        st.session_state["he_total_cost"] = 0.0
    if "he_down_payment" not in st.session_state:
        st.session_state["he_down_payment"] = 0.0
    if "he_principal_balance" not in st.session_state:
        st.session_state["he_principal_balance"] = 0.0
    if "he_redfin_equity" not in st.session_state:
        st.session_state["he_redfin_equity"] = 0.0
        
    st.session_state["he_total_cost"] = st.sidebar.number_input(
        "Total Cost of House With All Closing Costs, Fees, and Taxes", 
        min_value=0.0, step=1000.0, format="%.2f",
        value=st.session_state["he_total_cost"]
    )
    
    st.session_state["he_down_payment"] = st.sidebar.number_input(
        "Down Payment", 
        min_value=0.0, step=1000.0, format="%.2f",
        value=st.session_state["he_down_payment"]
    )
    
    st.session_state["he_principal_balance"] = st.sidebar.number_input(
        "Current Principal Balance", 
        min_value=0.0, step=1000.0, format="%.2f",
        value=st.session_state["he_principal_balance"]
    )
    
    st.session_state["he_redfin_equity"] = st.sidebar.number_input(
        "Theoretical Home Equity Redfin", 
        min_value=0.0, step=1000.0, format="%.2f",
        value=st.session_state["he_redfin_equity"]
    )
    
    run_he = st.sidebar.button("Calculate", key="he_run")
    
    tc = st.session_state["he_total_cost"]
    dp = st.session_state["he_down_payment"]
    cpb = st.session_state["he_principal_balance"]
    redfin = st.session_state["he_redfin_equity"]
    
    # Computations
    principal_paid = (tc - dp) - cpb
    total_equity_paid = dp + principal_paid
    redfin_equity = redfin - cpb
    
    ltv_ratio = (cpb / redfin * 100) if redfin > 0 else 0.0
    appreciation = redfin - tc
    
    st.subheader("Overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Principal Paid", f"${principal_paid:,.2f}")
    m2.metric("Redfin Equity", f"${redfin_equity:,.2f}")
    m3.metric("LTV Ratio", f"{ltv_ratio:.2f}%")
    
    st.subheader("Detail Breakdown")
    detail_data = {
        "Metric": [
            "Total Cost (Inc. Fees)",
            "Down Payment",
            "Current Principal Balance",
            "Redfin Value (Theoretical)",
            "Principal Paid (Total Cost - Down Payment - Current Principal Balance)",
            "Total Equity (Paid) (Down Payment + Principal Paid)",
            "Redfin Equity (Redfin Value - Current Principal Balance)",
            "Appreciation (Redfin Value - Total Cost)",
            "LTV Ratio (Current Principal Balance / Redfin Value)"
        ],
        "Amount": [
            f"${tc:,.2f}",
            f"${dp:,.2f}",
            f"${cpb:,.2f}",
            f"${redfin:,.2f}",
            f"${principal_paid:,.2f}",
            f"${total_equity_paid:,.2f}",
            f"${redfin_equity:,.2f}",
            f"${appreciation:,.2f}",
            f"{ltv_ratio:.2f}%"
        ]
    }
    df_detail = pd.DataFrame(detail_data)
    st.table(df_detail)
    
    st.subheader("Export for Total Portfolio Calculator")
    st.write("Download this CSV to include your home equity as an asset in the Total Portfolio Calculator.")
    
    # CSV Export matching Total Portfolio Calculator expected format
    csv_buffer = io.StringIO()
    csv_buffer.write(f'Total Cost,"${tc:,.2f}"\n')
    csv_buffer.write(f'Down Payment,"${dp:,.2f}"\n')
    csv_buffer.write(f'Current Principal Balance,"${cpb:,.2f}"\n')
    csv_buffer.write(f'Theoretical Home Equity Redfin,"${redfin:,.2f}"\n')
    csv_buffer.write("\n")
    if redfin_equity <= 0:
        st.warning("Home equity must be positive (> $0) to be imported into the Total Portfolio Calculator.")
    export_df = pd.DataFrame([{
        "ticker": "HOME_EQUITY",
        "shares": redfin_equity,
        "institution": "Home Equity (Redfin)"
    }])
    export_df.to_csv(csv_buffer, index=False)
    csv_export = csv_buffer.getvalue()
    
    st.download_button(
        label="📥 Download House Equity CSV",
        data=csv_export,
        file_name=f"house_equity_{date.today().isoformat()}.csv",
        mime="text/csv"
    )


# --- TOOL 5: ROTH IRA CONVERSION TAX CALCULATOR ---
def _reset_roth_brackets(status: str) -> None:
    default_df = get_default_brackets_df(status)
    st.session_state["roth_brackets_base"][status] = default_df
    st.session_state["roth_brackets_latest"][status] = default_df.copy()
    st.session_state["roth_brackets_version"][status] += 1


if active_tool == "🔄 Roth IRA Conversion Tax Calculator":
    st.header("🔄 Roth IRA Conversion Tax Calculator")
    st.write(
        "Estimate federal IRS ordinary income taxes owed on a Traditional IRA to Roth IRA "
        "conversion using customizable progressive tax brackets."
    )

    with st.expander("📄 Where to Find These Numbers on Last Year's Form 1040"):
        st.markdown(
            """
| Calculator Field | Form 1040 Field Name | What to Enter |
|---|---|---|
| **Filing Status** | **Filing Status** *(top of Form 1040)* | Select Single or Married Filing Jointly. |
| **Prior-Year AGI** | **Adjusted Gross Income** | Your total income minus above-the-line adjustments, *before* standard/itemized deductions. |
| **Expected Income Adjustment** | **Taxable IRA Distributions** / **Capital Gain or Loss** | Adjust for raises or retirement, and subtract any one-time prior-year Roth conversion or capital gain. |
| **Standard / Itemized Deductions** | **Standard Deduction or Itemized Deductions** / **Total Deductions** | Use the pre-filled Standard Deduction (or enter your Schedule A / Total Deductions amount). |
| **Baseline Taxable Income** *(cross-check)* | **Taxable Income** | If Adjustment = `$0`, your computed Baseline Taxable Income should match **Taxable Income** on your return. |
| **Expected Federal Tax Withholdings** | **Total Federal Income Tax Withheld** *(W-2 / 1099)* | Use last year's total federal income tax withheld as a baseline if withholdings haven't changed. |
| **Quarterly Estimated Payments Made** | **Estimated Tax Payments** *(Form 1040-ES)* | Enter estimated payments already paid for *this* tax year (plus any prior-year refund applied). |
            """
        )

    st.sidebar.header("1. Filing Status")
    filing_status = st.sidebar.selectbox(
        "Filing Status",
        list(FILING_STATUSES),
        key="roth_filing_status",
    )

    if "roth_brackets_version" not in st.session_state:
        st.session_state["roth_brackets_version"] = {status: 0 for status in FILING_STATUSES}
    if "roth_brackets_base" not in st.session_state:
        st.session_state["roth_brackets_base"] = {
            status: get_default_brackets_df(status) for status in FILING_STATUSES
        }
    if "roth_brackets_latest" not in st.session_state:
        st.session_state["roth_brackets_latest"] = {
            status: get_default_brackets_df(status) for status in FILING_STATUSES
        }
    if "roth_prev_filing_status" not in st.session_state:
        st.session_state["roth_prev_filing_status"] = filing_status
    if "roth_saved_std_deduction" not in st.session_state:
        st.session_state["roth_saved_std_deduction"] = {
            status: get_default_standard_deduction(status) for status in FILING_STATUSES
        }
    if "roth_saved_itemized_deduction" not in st.session_state:
        st.session_state["roth_saved_itemized_deduction"] = 0.0

    if filing_status != st.session_state["roth_prev_filing_status"]:
        st.session_state["roth_prev_filing_status"] = filing_status
        st.session_state["roth_std_deduction"] = st.session_state["roth_saved_std_deduction"][filing_status]

    st.sidebar.header("2. Prior-Year Baseline & Income")
    prior_agi = st.sidebar.number_input(
        "Prior-Year Adjusted Gross Income (AGI) ($)",
        min_value=0.0,
        value=100000.0,
        step=1000.0,
        format="%.2f",
        key="roth_prior_agi",
        help="Enter the \"Adjusted Gross Income\" value from last year's Form 1040 (before deductions). Back out any one-time prior-year Roth conversion in the adjustment field below.",
    )
    income_adjustment = st.sidebar.number_input(
        "Expected Income Adjustment (+/- $)",
        value=0.0,
        step=1000.0,
        format="%.2f",
        key="roth_income_adj",
        help="Enter a positive or negative adjustment for expected income changes this year (e.g., raise, bonus, retirement, or subtracting a one-time prior-year Roth conversion or capital gain).",
    )
    deduction_type = st.sidebar.radio(
        "Deduction Type",
        ["Standard Deduction", "Itemized Deductions"],
        key="roth_deduction_type",
    )
    if deduction_type == "Standard Deduction":
        if "roth_std_deduction" not in st.session_state:
            st.session_state["roth_std_deduction"] = st.session_state["roth_saved_std_deduction"][filing_status]
        deduction = st.sidebar.number_input(
            f"Standard Deduction ({DEFAULT_TAX_YEAR} Default)",
            min_value=0.0,
            step=100.0,
            format="%.2f",
            key="roth_std_deduction",
            help=f"Pre-filled with the {DEFAULT_TAX_YEAR} IRS standard deduction for your filing status (Form 1040 \"Standard Deduction or Itemized Deductions\" / \"Total Deductions\"). Editable for future tax years or senior (65+) additions.",
        )
        st.session_state["roth_saved_std_deduction"][filing_status] = deduction
    else:
        if "roth_itemized_deduction" not in st.session_state:
            st.session_state["roth_itemized_deduction"] = st.session_state["roth_saved_itemized_deduction"]
        deduction = st.sidebar.number_input(
            "Itemized Deductions — Schedule A / Total Deductions ($)",
            min_value=0.0,
            step=500.0,
            format="%.2f",
            key="roth_itemized_deduction",
            help="Enter your Schedule A itemized deduction total (or \"Total Deductions\") from Form 1040.",
        )
        st.session_state["roth_saved_itemized_deduction"] = deduction

    baseline_preview = compute_baseline_income(prior_agi, income_adjustment, deduction)
    st.sidebar.info(
        f"**Baseline Taxable Income:** ${baseline_preview['baseline_taxable_income']:,.2f}\n\n"
        "*(Cross-check with prior-year Form 1040 \"Taxable Income\")*"
    )

    st.sidebar.header("3. Roth Conversion & Payments")
    conversion_amount = st.sidebar.number_input(
        "Planned Roth Conversion ($)",
        min_value=0.0,
        value=25000.0,
        step=1000.0,
        format="%.2f",
        key="roth_conversion_amount",
    )
    withholdings = st.sidebar.number_input(
        "Expected Federal Tax Withholdings ($)",
        min_value=0.0,
        value=0.0,
        step=500.0,
        format="%.2f",
        key="roth_withholdings",
        help="Total expected federal income tax withheld this year (W-2, 1099-R, etc.). You can use \"Total Federal Income Tax Withheld\" from last year's Form 1040 as a baseline if unchanged.",
    )
    estimated_payments = st.sidebar.number_input(
        "Quarterly Estimated Tax Payments Made ($)",
        min_value=0.0,
        value=0.0,
        step=500.0,
        format="%.2f",
        key="roth_est_payments",
        help="Current-year Form 1040-ES \"Estimated Tax Payments\" already paid (plus any prior-year refund applied to this year's taxes).",
    )

    # Declare main containers in visual order, then populate brackets first so edits apply immediately
    results_container = st.container()
    breakdown_container = st.container()
    brackets_container = st.container()

    with brackets_container:
        st.divider()
        header_col, btn_col = st.columns([4, 1])
        with header_col:
            st.subheader("⚙️ Federal Income Tax Brackets (Editable)")
            st.caption(
                f"Pre-populated with {DEFAULT_TAX_YEAR} IRS Rev. Proc. 2025-32 ordinary income brackets for "
                f"{filing_status}. Edit rates or thresholds for future tax years; leave Max Income ($) blank "
                "for the highest bracket."
            )
        with btn_col:
            st.write("")
            st.button(
                "🔄 Reset Brackets to Defaults",
                key=f"roth_reset_brackets_{filing_status}",
                on_click=_reset_roth_brackets,
                args=(filing_status,),
            )

        bracket_version = st.session_state["roth_brackets_version"][filing_status]
        editor_key = f"roth_brackets_editor_{filing_status}_{bracket_version}"
        if editor_key not in st.session_state:
            st.session_state["roth_brackets_base"][filing_status] = (
                st.session_state["roth_brackets_latest"][filing_status].copy()
            )
        edited_brackets_df = st.data_editor(
            st.session_state["roth_brackets_base"][filing_status],
            key=editor_key,
            num_rows="dynamic",
            hide_index=True,
            column_config={
                BRACKET_COL_RATE: st.column_config.NumberColumn(
                    BRACKET_COL_RATE,
                    min_value=0.0,
                    max_value=100.0,
                    step=0.5,
                    format="%.2f%%",
                    required=True,
                ),
                BRACKET_COL_MIN: st.column_config.NumberColumn(
                    BRACKET_COL_MIN,
                    min_value=0.0,
                    step=100.0,
                    format="$%,.0f",
                    required=True,
                ),
                BRACKET_COL_MAX: st.column_config.NumberColumn(
                    BRACKET_COL_MAX,
                    min_value=0.0,
                    step=100.0,
                    format="$%,.0f",
                    required=False,
                ),
            },
        )
        st.session_state["roth_brackets_latest"][filing_status] = edited_brackets_df.copy()

    result = calculate_roth_conversion_taxes(
        prior_agi=prior_agi,
        income_adjustment=income_adjustment,
        deduction=deduction,
        conversion_amount=conversion_amount,
        withholdings=withholdings,
        estimated_payments=estimated_payments,
        brackets_df=edited_brackets_df,
    )

    with results_container:
        for warn_msg in result["warnings"]:
            st.warning(f"⚠️ {warn_msg}")

        st.subheader("Projected Federal Tax Summary")
        p1, p2, p3, p4 = st.columns(4)
        p1.caption(f"**Projected AGI:** ${result['projected_agi']:,.2f}")
        p2.caption(f"**{deduction_type}:** ${result['effective_deduction']:,.2f}")
        p3.caption(f"**Baseline Taxable Income:** ${result['baseline_taxable_income']:,.2f}")
        p4.caption(f"**Total Taxable (with Roth):** ${result['total_taxable_income']:,.2f}")

        if result["deduction_absorbed_by_conversion"] > 0.0:
            st.info(
                f"💡 Your deduction exceeds projected pre-conversion income, so "
                f"**${result['deduction_absorbed_by_conversion']:,.2f}** of the Roth conversion is absorbed "
                "tax-free before progressive tax brackets begin."
            )

        m1, m2, m3, m4 = st.columns(4)

        conv_delta = (
            f"{result['effective_conversion_rate']:.2f}% effective rate"
            if result["conversion_amount"] > 0.0
            else "No conversion entered"
        )
        m1.metric(
            "🔄 Tax Added by Roth Conversion",
            f"${result['conversion_tax']:,.2f}",
            delta=conv_delta,
            delta_color="off",
        )

        m2.metric(
            "🏛️ Total Projected Federal Tax",
            f"${result['total_tax']:,.2f}",
            delta=f"{result['effective_total_rate']:.2f}% of taxable | Baseline: ${result['baseline_tax']:,.2f}",
            delta_color="off",
            help="Total federal tax as a percentage of total projected taxable income (not AGI), alongside baseline federal tax before conversion.",
        )

        net_due = round(result["net_tax_due"], 2)
        if net_due == 0.0:
            net_due = 0.0
        total_paid = result["total_payments"]
        if net_due > 0.0:
            m3.metric(
                "💳 Net Estimated IRS Payment Due",
                f"${net_due:,.2f}",
                delta=f"After ${total_paid:,.2f} withheld/paid",
                delta_color="off",
            )
        elif net_due < 0.0:
            m3.metric(
                "💳 Net Estimated IRS Payment Due",
                "$0.00",
                delta=f"Overpaid — Refund: ${abs(net_due):,.2f}",
                delta_color="normal",
            )
        else:
            m3.metric(
                "💳 Net Estimated IRS Payment Due",
                "$0.00",
                delta="Fully covered",
                delta_color="off",
            )

        headroom_info = result["headroom_info"]
        headroom_val = headroom_info["headroom"]
        cur_rate = headroom_info["current_rate_pct"]
        next_rate = headroom_info["next_rate_pct"]
        if headroom_info["in_deduction_zone"]:
            m4.metric(
                "📏 Current Bracket Headroom",
                f"${headroom_val:,.2f}",
                delta=f"0% deduction → next: {next_rate:g}%",
                delta_color="off",
            )
        elif headroom_info["is_top_bracket"] and cur_rate is not None:
            m4.metric(
                "📏 Current Bracket Headroom",
                "Top Bracket",
                delta=f"Highest rate ({cur_rate:g}%)" if headroom_val is None else "Exceeds top finite ceiling",
                delta_color="off",
            )
        elif headroom_val is not None and cur_rate is not None:
            if headroom_info["at_bracket_ceiling"] and next_rate is not None:
                headroom_delta = f"At {cur_rate:g}% max → next $1 at {next_rate:g}%"
            elif next_rate is not None:
                headroom_delta = f"In {cur_rate:g}% → next: {next_rate:g}%"
            else:
                headroom_delta = f"Remaining in {cur_rate:g}%"
            m4.metric(
                "📏 Current Bracket Headroom",
                f"${headroom_val:,.2f}",
                delta=headroom_delta,
                delta_color="off",
            )
        else:
            m4.metric(
                "📏 Current Bracket Headroom",
                "N/A",
                delta="Check bracket table",
                delta_color="off",
            )

        if net_due < 0.0:
            st.success(
                f"💰 **Overpayment / Refund Expected:** Your withholdings and estimated payments exceed "
                f"projected federal tax by **${abs(net_due):,.2f}**."
            )

        if headroom_info["at_bracket_ceiling"] and headroom_info["next_bracket_room"] is not None:
            st.caption(
                f"You are right at the top of the {cur_rate:g}% bracket. "
                f"There is ${headroom_info['next_bracket_room']:,.2f} of room in the {next_rate:g}% bracket."
            )

    with breakdown_container:
        st.subheader("📊 Bracket-by-Bracket Tax Breakdown")
        bd_df = result["breakdown_df"].copy()

        if bd_df.empty:
            st.info("Add valid tax brackets below to view the bracket-by-bracket breakdown.")
        else:
            dollar_cols = [
                "Baseline Income ($)",
                "Roth Conversion ($)",
                "Total Taxable ($)",
                "Baseline Tax ($)",
                "Conversion Tax ($)",
                "Total Tax ($)",
            ]
            bd_df["Remaining Room ($)"] = bd_df["Remaining Room ($)"].apply(
                lambda x: "Unlimited" if pd.isna(x) else f"${float(x):,.2f}"
            )
            total_row = {
                "Tax Bracket": "Total",
                "Income Range": "All Brackets",
                "Baseline Income ($)": float(bd_df["Baseline Income ($)"].sum()),
                "Roth Conversion ($)": float(bd_df["Roth Conversion ($)"].sum()),
                "Total Taxable ($)": float(bd_df["Total Taxable ($)"].sum()),
                "Baseline Tax ($)": float(bd_df["Baseline Tax ($)"].sum()),
                "Conversion Tax ($)": float(bd_df["Conversion Tax ($)"].sum()),
                "Total Tax ($)": float(bd_df["Total Tax ($)"].sum()),
                "Remaining Room ($)": "—",
            }
            display_bd_df = pd.concat([bd_df, pd.DataFrame([total_row])], ignore_index=True)
            format_map = {col: "${:,.2f}" for col in dollar_cols}
            st.dataframe(display_bd_df.style.format(format_map), hide_index=True)

        roth_csv_export = build_roth_summary_csv(
            filing_status=filing_status,
            prior_agi=prior_agi,
            income_adjustment=income_adjustment,
            deduction_type=deduction_type,
            result=result,
        )
        st.download_button(
            label="📥 Download Roth Conversion Estimate (CSV)",
            data=roth_csv_export,
            file_name=f"roth_conversion_estimate_{date.today().isoformat()}.csv",
            mime="text/csv",
            key="roth_download_csv",
        )

        if not bd_df.empty and (result["total_taxable_income"] > 0.0 or result["deduction_absorbed_by_conversion"] > 0.0):
            chart_df = result["breakdown_df"]
            labels = chart_df["Tax Bracket"].tolist()
            base_vals = chart_df["Baseline Income ($)"].tolist()
            conv_vals = chart_df["Roth Conversion ($)"].tolist()

            fig, ax = plt.subplots(figsize=(9, 4.5))
            x_pos = np.arange(len(labels))
            ax.bar(x_pos, base_vals, label="Baseline Taxable Income", color="steelblue")
            ax.bar(x_pos, conv_vals, bottom=base_vals, label="Roth Conversion", color="darkorange")
            ax.set_ylabel("Income ($)")
            ax.set_title("Taxable Income & Roth Conversion by Federal Bracket")
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=15, ha="right")
            ax.yaxis.set_major_formatter(lambda val, pos: f"${val:,.0f}")
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.caption(
            "Estimates cover federal ordinary income tax only and do not include state income taxes, "
            "Net Investment Income Tax (NIIT), Medicare IRMAA surcharges, Social Security taxability, "
            "or Traditional IRA pro-rata basis rules (Form 8606)."
        )
