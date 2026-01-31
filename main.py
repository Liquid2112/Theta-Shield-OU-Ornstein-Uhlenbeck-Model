import os
import csv
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import plotly.graph_objects as go

# Assuming this is your local module
from findata_extraction import FinDataExtract 

# --- Module 1: Data Ingestion ---
def fetch_data(symbol="AAPL", weeks=4, file_path="./data/"):
    os.makedirs(file_path, exist_ok=True)

    fde = FinDataExtract()
    fde.set_file_path(file_path)

    watchlist_path = os.path.join(file_path, "watchlist.csv")
    with open(watchlist_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([symbol])

    fde.pop_watchlist(watchlist_path)
    fde.download_ticker_data(weeks=weeks)

    csv_path = os.path.join(file_path, f"{symbol}-1m.csv")
    
    # Skip metadata rows
    df = pd.read_csv(csv_path, skiprows=3, header=None)
    df.columns = ["Datetime", "Price", "Close", "High", "Low", "Extra"]

    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    df["return"] = np.log(df["Close"] / df["Close"].shift(1))
    # Annualized volatility: sqrt(252 days * 390 minutes)
    df["vol"] = df["return"].rolling(window=30).std() * np.sqrt(252 * 390)

    df = df.dropna(subset=["vol"])
    return df


# --- Module 2: Model Training ---
def fit_ou(vol_series, dt=1 / (252 * 390)):
    if len(vol_series) < 1000:
        raise ValueError("Insufficient data.")

    delta_x = vol_series[1:] - vol_series[:-1]
    x = vol_series[:-1]

    slope, intercept, _, _, std_err = stats.linregress(x, delta_x)

    theta = -slope / dt
    mu = intercept / (theta * dt) if theta != 0 else np.nan
    sigma = (
        std_err
        * np.sqrt(2 * theta / (1 - np.exp(-2 * theta * dt)))
        if theta > 0
        else np.nan
    )
    return theta, mu, sigma


# --- Module 3: Signal Generation (Upgraded) ---
def compute_signal(df, theta, mu, dt=1 / (252 * 390)):
    # Forecast 10 minutes ahead
    dt_10min = 10 * dt
    df["expected_next"] = mu + (df["vol"] - mu) * np.exp(-theta * dt_10min)

    # 1. Volatility Regime: Rolling 80th percentile
    df["vol_threshold"] = df["expected_next"].rolling(window=1950, min_periods=390).quantile(0.80)
    high_vol_regime = df["expected_next"] > df["vol_threshold"]

    # 2. [NEW] Minimum Volatility Gate
    # Filter out "high vol" regimes that are still too tight to cover fees (e.g. < 5bps)
    min_vol_gate = 0.00020  # 10bps annualized 
    actionable_vol = df["expected_next"] > min_vol_gate

    # 3. Directional Filter: 20-period EMA
    df["trend"] = df["Close"].ewm(span=20, adjust=False).mean()

    # 4. Signal Generation
    # Logic: Enter on High Vol, Exit on Trend Cross (Price crossing EMA)
    
    trend_side = df["Close"] > df["trend"]
    block_id = (trend_side != trend_side.shift()).cumsum()
    
    entry_condition = high_vol_regime & actionable_vol
    has_entered = entry_condition.groupby(block_id).cummax()
    
    conditions = [
        trend_side & has_entered,
        (~trend_side) & has_entered
    ]
    df["signal"] = np.select(conditions, [1, -1], default=0)
    
    return df


# --- Module 4: Monte Carlo (Timing Test) ---
def monte_carlo_simulation(df, n_simulations=1000, save_path="monte_carlo.png"):
    actual_returns = df["net_strategy_ret"].fillna(0)
    actual_cum = (1 + actual_returns).cumprod() - 1
    actual_final = actual_cum.iloc[-1]
    
    market_rets = df["return"].values
    signal_arr = df["signal"].values
    cost_arr = df["cost"].values
    n_bars = len(df)
    
    print(f"\n--- Monte Carlo (Randomized Timing) ---")
    print(f"Simulating {n_simulations} time-shifted strategies...")

    sim_finals = []
    plt.figure(figsize=(10, 6))
    
    for i in range(n_simulations):
        # Random shift (at least 10% of data)
        shift = np.random.randint(int(n_bars * 0.1), int(n_bars * 0.9))
        
        # Shift signals and costs
        sim_signal = np.roll(signal_arr, shift)
        sim_cost = np.roll(cost_arr, shift)
        
        # Execution lag
        sim_signal_exec = np.roll(sim_signal, 1)
        sim_signal_exec[0] = 0 
        
        sim_ret = (market_rets * sim_signal_exec) - sim_cost
        sim_cum = np.nancumprod(1 + sim_ret) - 1
        sim_finals.append(sim_cum[-1])
        
        if i < 100:
            plt.plot(df["Datetime"], sim_cum, color="grey", alpha=0.05)
    
    plt.plot(df["Datetime"], actual_cum, color="blue", label="Actual Strategy", linewidth=1.5)
    plt.title(f"Monte Carlo: Actual vs {n_simulations} Random Time-Shifts")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    plt.close()
    print(f"Monte Carlo plot saved to {save_path}")

    better_runs = sum(r > actual_final for r in sim_finals)
    p_value = better_runs / n_simulations
    
    print(f"Actual Return: {actual_final:.2%}")
    print(f"Avg Random Return: {np.mean(sim_finals):.2%}")
    print(f"P-Value (Timing Skill): {p_value:.4f}")
    
    if p_value < 0.05:
        print("CONCLUSION: Strategy timing is statistically significant (Edge confirmed).")
    else:
        print("CONCLUSION: Strategy performance is indistinguishable from random timing.")


# --- Module 5: Parameter Sweep ---
def parameter_sweep(df, n_samples=50):
    vols = df["vol"].values
    thetas, mus, vars_ = [], [], []

    for _ in range(n_samples):
        sample = np.random.choice(vols, len(vols), replace=True)
        try:
            theta, mu, sigma = fit_ou(sample)
            stat_var = sigma**2 / (2 * theta) if theta > 0 else np.nan
            thetas.append(theta)
            mus.append(mu)
            vars_.append(stat_var)
        except ValueError:
            continue

    return np.array(thetas), np.array(mus), np.array(vars_)


def plot_3d_surface(thetas, mus, vars_, save_path="illiquidity_surface.html"):
    fig = go.Figure(data=[go.Mesh3d(
        x=thetas, y=mus, z=vars_,
        opacity=0.8, colorscale='Viridis', intensity=vars_,
        colorbar=dict(title="Stationary Variance")
    )])
    
    fig.update_layout(
        title="Theta Shield Sensitivity: Interactive Illiquidity Surface",
        scene=dict(xaxis_title="Reversion (θ)", yaxis_title="Mean Vol (μ)", zaxis_title="Variance"),
        width=1000, height=800
    )
    fig.write_html(save_path)
    print(f"Interactive 3D surface saved to {save_path}")


# --- Module 6: Portfolio Metrics ---
def portfolio_metrics(returns, benchmark_returns=None):
    avg_ret = np.mean(returns)
    vol_ret = np.std(returns)
    # Annualized Sharpe
    sharpe_ratio = avg_ret / vol_ret * np.sqrt(252 * 390) if vol_ret != 0 else np.nan
    
    alpha, beta = np.nan, np.nan
    if benchmark_returns is not None:
        beta, intercept, _, _, _ = stats.linregress(benchmark_returns, returns)
        alpha = intercept * 252 * 390 

    cum_returns = (1 + returns).cumprod()
    peak = cum_returns.cummax()
    drawdown = (cum_returns - peak) / peak
    max_dd = drawdown.min()

    active_rets = returns[returns != 0]
    win_rate = len(active_rets[active_rets > 0]) / len(active_rets) if len(active_rets) > 0 else 0.0
    
    gross_profit = active_rets[active_rets > 0].sum()
    gross_loss = abs(active_rets[active_rets < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss != 0 else np.nan

    return avg_ret, vol_ret, sharpe_ratio, alpha, beta, max_dd, win_rate, profit_factor


# --- Module 7: Backtest (Upgraded with Slippage) ---
def apply_costs_and_slippage(df, transaction_cost, slippage_prob=0.10, slippage_penalty=0.0001):
    """
    Applies base transaction costs plus a random slippage penalty.
    slippage_prob: 20% chance of a 'bad fill'
    slippage_penalty: Extra 2bps cost on bad fills
    """
    # 1. Base Cost
    df["turnover"] = df["signal"].diff().abs().shift(1).fillna(0)
    base_cost = df["turnover"] * transaction_cost
    
    # 2. Random Slippage (Vectorized)
    # Generate random draw 0.0 to 1.0 for every row
    random_draws = np.random.rand(len(df))
    # If turnover > 0 AND random_draw < prob, apply penalty
    is_bad_fill = (df["turnover"] > 0) & (random_draws < slippage_prob)
    
    # Calculate extra cost
    slippage_cost = is_bad_fill.astype(float) * slippage_penalty * df["turnover"]
    
    df["cost"] = base_cost + slippage_cost
    return df

def backtest(df, save_path="performance_comparison.png", transaction_cost=0.00025):
    # Strategy Return (Lagged Signal)
    df["strategy_ret"] = df["return"] * df["signal"].shift(1)
    
    # Apply Costs + Random Slippage
    df = apply_costs_and_slippage(df, transaction_cost)
    
    df["net_strategy_ret"] = df["strategy_ret"].fillna(0) - df["cost"]

    strategy_cum = (1 + df["net_strategy_ret"]).cumprod() - 1
    buy_hold_cum = (1 + df["return"]).cumprod() - 1

    plt.figure(figsize=(10, 5))
    plt.plot(df["Datetime"], strategy_cum, label=f"Theta Shield (Net)")
    plt.plot(df["Datetime"], buy_hold_cum, label="Buy-Hold")
    plt.title("Performance Comparison (w/ Slippage Sim)")
    plt.legend()
    plt.savefig(save_path)
    plt.close()

    return strategy_cum.iloc[-1], buy_hold_cum.iloc[-1]

def backtest_with_train_test_split(df, train_pct=0.7, transaction_cost=0.00025):
    split_idx = int(len(df) * train_pct)
    
    # Fit OU on Train
    train_vol = df["vol"].iloc[:split_idx].values
    theta, mu, sigma = fit_ou(train_vol)
    print(f"Fitted on training data: θ={theta:.2f}, μ={mu:.4f}, σ={sigma:.4f}")
    
    # Compute Signal on ALL data (preserves rolling history)
    df_signal = compute_signal(df.copy(), theta, mu)
    
    # Slice Test
    test_df = df_signal.iloc[split_idx:].copy()

    # Backtest Test Set
    test_df["strategy_ret"] = test_df["return"] * test_df["signal"].shift(1)
    
    # Apply Costs + Random Slippage
    test_df = apply_costs_and_slippage(test_df, transaction_cost)
    
    test_df["net_strategy_ret"] = test_df["strategy_ret"].fillna(0) - test_df["cost"]

    # Calculate Realized Metrics
    total_net_return = (1 + test_df["net_strategy_ret"]).prod() - 1
    n_trades = test_df["turnover"].sum() / 2 
    avg_bp = (total_net_return / n_trades) * 10000 if n_trades > 0 else 0.0

    _, _, sharpe, alpha, beta, max_dd, win_rate, profit_factor = portfolio_metrics(test_df["net_strategy_ret"], test_df["return"])
    print(f"OOS Metrics -> Sharpe: {sharpe:.2f} | Alpha: {alpha:.2%} | Beta: {beta:.2f} | Avg Trade: {avg_bp:.1f} bps")
    print(f"              Max DD: {max_dd:.2%} | Win Rate: {win_rate:.2%} | Profit Factor: {profit_factor:.2f}")

    monte_carlo_simulation(test_df, n_simulations=1000)

    strategy_cum = (1 + test_df["net_strategy_ret"]).cumprod() - 1
    buyhold_cum = (1 + test_df["return"]).cumprod() - 1
    
    return strategy_cum.iloc[-1], buyhold_cum.iloc[-1]


# --- Module 8: Visualization ---
def plot_liquidity(df, save_path="theta_shield.png"):
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(df["Datetime"], df["vol"], label="Realized Vol", color="blue", alpha=0.6)
    ax1.plot(df["Datetime"], df["expected_next"], label="Expected Next Vol", color="green", linestyle="--")
    ax1.set_ylabel("Vol (Annualized)")
    
    # Plot Entries
    long_times = df.index[df["signal"] == 1]
    short_times = df.index[df["signal"] == -1]
    
    if len(long_times) > 0:
        ax1.scatter(df.loc[long_times, "Datetime"], df.loc[long_times, "vol"], color="green", marker="^", s=30, label="Long")
    if len(short_times) > 0:
        ax1.scatter(df.loc[short_times, "Datetime"], df.loc[short_times, "vol"], color="red", marker="v", s=30, label="Short")

    plt.title("Theta Shield: Signals vs Volatility")
    plt.legend()
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    # 1. Fetch
    df = fetch_data(symbol="AAPL", weeks=4, file_path="./data/")
    
    # 2. Fit & Visualize
    theta, mu, sigma = fit_ou(df["vol"].values)
    df = compute_signal(df, theta, mu)
    plot_liquidity(df)
    
    # 3. Parameter Surface
    thetas, mus, vars_ = parameter_sweep(df)
    plot_3d_surface(thetas, mus, vars_)

    # 4. Basic Backtest (Full Data)
    # Using 2.5bps cost + Slippage Simulation
    strat_ret, bh_ret = backtest(df, transaction_cost=0.0001) 
    print(f"Full Data Net Return (2.5bps + Slippage): {strat_ret:.2%}")
    print(f"Buy-Hold Return: {bh_ret:.2%}")

    # 5. Out-of-Sample Backtest
    print(f"\n--- Running Out-of-Sample Test ---")
    strat_ret_oos, bh_ret_oos = backtest_with_train_test_split(df, transaction_cost=0.00025)
    print(f"Out-of-Sample Net Return: {strat_ret_oos:.2%}")
    print(f"Out-of-Sample Buy-Hold Return: {bh_ret_oos:.2%}")