"""Multi-factor adaptive strategies per asset class (enhanced v181)."""
import pandas as pd
import numpy as np
from typing import List, Dict, Any

def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0

def _macd_hist(close: pd.Series) -> float:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return float((macd - signal).iloc[-1]) if not pd.isna((macd - signal).iloc[-1]) else 0.0

def _tsi_proxy(close: pd.Series, r: int = 25, s: int = 13) -> float:
    """True Strength Index proxy."""
    diff = close.diff()
    abs_diff = diff.abs()
    ema1 = diff.ewm(span=r, adjust=False).mean()
    ema2 = ema1.ewm(span=s, adjust=False).mean()
    abs_ema1 = abs_diff.ewm(span=r, adjust=False).mean()
    abs_ema2 = abs_ema1.ewm(span=s, adjust=False).mean()
    tsi = 100 * ema2 / (abs_ema2 + 1e-8)
    return float(tsi.iloc[-1]) if not pd.isna(tsi.iloc[-1]) else 0.0

def _coppock_proxy(close: pd.Series, roc1: int = 14, roc2: int = 11, wma: int = 10) -> float:
    """Coppock Curve proxy for long-term momentum."""
    roc_long = close.pct_change(roc1) * 100
    roc_short = close.pct_change(roc2) * 100
    roc_sum = roc_long + roc_short
    coppock = roc_sum.ewm(span=wma, adjust=False).mean()
    return float(coppock.iloc[-1]) if not pd.isna(coppock.iloc[-1]) else 0.0

def _obv_proxy(close: pd.Series, volume: pd.Series) -> float:
    """On-Balance Volume proxy (normalized recent change)."""
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    recent = obv.iloc[-1] - obv.iloc[-20] if len(obv) > 20 else 0
    return float(np.tanh(recent / (volume.mean() + 1e-8) * 0.1))

def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """Williams %R proxy."""
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    wr = -100 * (hh - close) / (hh - ll + 1e-8)
    return float(wr.iloc[-1]) if not pd.isna(wr.iloc[-1]) else -50.0

def _mfi_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> float:
    """Money Flow Index proxy."""
    typical = (high + low + close) / 3
    raw_mf = typical * volume
    pos_mf = raw_mf.where(typical > typical.shift(1), 0).rolling(period).sum()
    neg_mf = raw_mf.where(typical < typical.shift(1), 0).rolling(period).sum()
    mfi = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-8)))
    return float(mfi.iloc[-1]) if not pd.isna(mfi.iloc[-1]) else 50.0

def _ema_crossover_score(close: pd.Series) -> float:
    """Multi-horizon EMA crossover score (short/medium/long)."""
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema55 = close.ewm(span=55, adjust=False).mean()
    short_cross = np.tanh((ema9.iloc[-1] - ema21.iloc[-1]) / (close.iloc[-1] * 0.01 + 1e-8))
    long_cross = np.tanh((ema21.iloc[-1] - ema55.iloc[-1]) / (close.iloc[-1] * 0.02 + 1e-8))
    return float(0.6 * short_cross + 0.4 * long_cross)

def _stoch_rsi(close: pd.Series, period: int = 14) -> float:
    """Stochastic RSI proxy."""
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50)
    min_rsi = rsi.rolling(period).min()
    max_rsi = rsi.rolling(period).max()
    stoch = 100 * (rsi - min_rsi) / (max_rsi - min_rsi + 1e-8)
    return float(stoch.iloc[-1]) if not pd.isna(stoch.iloc[-1]) else 50.0

def _atr_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """Average True Range proxy (normalized)."""
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return float(atr.iloc[-1] / (close.iloc[-1] + 1e-8)) if not pd.isna(atr.iloc[-1]) else 0.02

def _adx_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """ADX proxy for trend strength (simplified)."""
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0)
    minus_dm = down.where((down > up) & (down > 0), 0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    plus_di = 100 * plus_dm.rolling(period).mean() / (tr.rolling(period).mean() + 1e-8)
    minus_di = 100 * minus_dm.rolling(period).mean() / (tr.rolling(period).mean() + 1e-8)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    adx = dx.rolling(period).mean()
    return float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0

def _cci_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> float:
    """Commodity Channel Index proxy."""
    typical = (high + low + close) / 3
    sma = typical.rolling(period).mean()
    mad = typical.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (typical - sma) / (0.015 * mad + 1e-8)
    return float(cci.iloc[-1]) if not pd.isna(cci.iloc[-1]) else 0.0

def _roc_proxy(close: pd.Series, period: int = 12) -> float:
    """Rate of Change proxy."""
    roc = close.pct_change(period) * 100
    return float(roc.iloc[-1]) if not pd.isna(roc.iloc[-1]) else 0.0

def _bb_percent_b(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> float:
    """Bollinger Bands %B proxy."""
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    bb_b = (close - lower) / (upper - lower + 1e-8)
    return float(bb_b.iloc[-1]) if not pd.isna(bb_b.iloc[-1]) else 0.5

def _keltner_position(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20, mult: float = 2.0) -> float:
    """Keltner Channel position proxy."""
    typical = (high + low + close) / 3
    ema = typical.ewm(span=period, adjust=False).mean()
    atr = _atr_proxy(high, low, close, period) * close.iloc[-1]  # approximate
    upper = ema.iloc[-1] + mult * atr
    lower = ema.iloc[-1] - mult * atr
    pos = (close.iloc[-1] - lower) / (upper - lower + 1e-8)
    return float(np.clip(pos, 0, 1))

def _supertrend_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, mult: float = 3.0) -> float:
    """Supertrend proxy direction score."""
    atr = _atr_proxy(high, low, close, period) * close.iloc[-1]
    hl2 = (high + low) / 2
    basic_upper = hl2 + mult * atr
    basic_lower = hl2 - mult * atr
    # Simplified last direction
    if close.iloc[-1] > basic_upper.iloc[-1]:
        return 1.0
    elif close.iloc[-1] < basic_lower.iloc[-1]:
        return -1.0
    return 0.0

def _entropy_proxy(close: pd.Series, window: int = 20) -> float:
    """Simple entropy proxy on returns."""
    rets = close.pct_change().dropna().tail(window)
    if len(rets) < 5:
        return 0.0
    hist, _ = np.histogram(rets, bins=10)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p + 1e-8)))

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    if len(df) < 60:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    rsi_val = _rsi(close)
    macd_val = _macd_hist(close)
    tsi_val = _tsi_proxy(close)
    coppock_val = _coppock_proxy(close)
    obv_val = _obv_proxy(close, volume)
    wr_val = _williams_r(high, low, close)
    mfi_val = _mfi_proxy(high, low, close, volume)
    ema_cross_val = _ema_crossover_score(close)
    stoch_rsi_val = _stoch_rsi(close)
    atr_val = _atr_proxy(high, low, close)
    adx_val = _adx_proxy(high, low, close)
    cci_val = _cci_proxy(high, low, close)
    roc_val = _roc_proxy(close)
    bb_b_val = _bb_percent_b(close)
    keltner_val = _keltner_position(high, low, close)
    supertrend_val = _supertrend_proxy(high, low, close)
    entropy_val = _entropy_proxy(close)

    # Multi-window regime
    vol_short = close.pct_change().rolling(10).std().iloc[-1] or 0.02
    vol_med = close.pct_change().rolling(20).std().iloc[-1] or 0.02
    vol_long = close.pct_change().rolling(50).std().iloc[-1] or 0.02 if len(close) > 50 else vol_med
    regime = "ranging"
    if vol_short > 0.05 and vol_med > 0.04:
        regime = "high_vol"
    elif vol_med > 0.025 and close.iloc[-1] > close.iloc[-20] and adx_val > 25:
        regime = "trending"
    elif vol_med > 0.03:
        regime = "volatile_trending"

    # Volume confirmation (recent volume vs average) and simple delta
    vol_conf = volume.iloc[-5:].mean() / (volume.mean() + 1e-8)
    vol_delta = (volume.iloc[-1] - volume.iloc[-10:].mean()) / (volume.mean() + 1e-8) if len(volume) > 10 else 0.0

    # Funding proxy for perps
    funding_influence = 0.0
    if "funding_proxy" in df.columns and asset_class == "perp":
        funding_influence = float(np.tanh(df["funding_proxy"].iloc[-1] * 1000))

    # Asset-class specific base weights (refined for new indicators)
    weights = {
        "major": {"momentum": 0.20, "trend": 0.26, "vol": 0.09, "entropy": 0.06, "volume": 0.09, "mfi": 0.05, "ema": 0.05, "stoch": 0.04, "adx": 0.03, "cci": 0.03, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "high_vol": {"momentum": 0.28, "trend": 0.14, "vol": 0.10, "entropy": 0.06, "volume": 0.11, "mfi": 0.06, "ema": 0.05, "stoch": 0.04, "adx": 0.03, "cci": 0.03, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "meme": {"momentum": 0.33, "trend": 0.08, "vol": 0.10, "entropy": 0.06, "volume": 0.11, "mfi": 0.06, "ema": 0.05, "stoch": 0.04, "adx": 0.03, "cci": 0.04, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "stable": {"momentum": 0.08, "trend": 0.16, "vol": 0.24, "entropy": 0.13, "volume": 0.11, "mfi": 0.05, "ema": 0.04, "stoch": 0.03, "adx": 0.02, "cci": 0.03, "roc": 0.03, "bb": 0.04, "keltner": 0.02, "super": 0.02},
        "defi": {"momentum": 0.26, "trend": 0.16, "vol": 0.10, "entropy": 0.06, "volume": 0.11, "mfi": 0.06, "ema": 0.05, "stoch": 0.03, "adx": 0.02, "cci": 0.04, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "perp": {"momentum": 0.22, "trend": 0.22, "vol": 0.10, "entropy": 0.06, "volume": 0.11, "mfi": 0.05, "ema": 0.05, "stoch": 0.03, "adx": 0.02, "cci": 0.03, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "layer1": {"momentum": 0.16, "trend": 0.32, "vol": 0.10, "entropy": 0.06, "volume": 0.09, "mfi": 0.05, "ema": 0.05, "stoch": 0.02, "adx": 0.02, "cci": 0.03, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "layer2": {"momentum": 0.26, "trend": 0.16, "vol": 0.10, "entropy": 0.06, "volume": 0.11, "mfi": 0.06, "ema": 0.05, "stoch": 0.03, "adx": 0.02, "cci": 0.04, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "options_proxy": {"momentum": 0.29, "trend": 0.14, "vol": 0.15, "entropy": 0.06, "volume": 0.09, "mfi": 0.05, "ema": 0.05, "stoch": 0.02, "adx": 0.02, "cci": 0.03, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02},
        "yield": {"momentum": 0.14, "trend": 0.16, "vol": 0.18, "entropy": 0.13, "volume": 0.11, "mfi": 0.05, "ema": 0.04, "stoch": 0.03, "adx": 0.02, "cci": 0.03, "roc": 0.03, "bb": 0.04, "keltner": 0.02, "super": 0.02},
    }.get(asset_class, {"momentum": 0.22, "trend": 0.22, "vol": 0.10, "entropy": 0.06, "volume": 0.11, "mfi": 0.05, "ema": 0.05, "stoch": 0.03, "adx": 0.02, "cci": 0.03, "roc": 0.03, "bb": 0.03, "keltner": 0.02, "super": 0.02})

    # Scoring with volume and new indicators
    momentum_score = (np.tanh(rsi_val / 50 - 1) * 0.14 + np.tanh(tsi_val / 25) * 0.14 + np.tanh(coppock_val / 5) * 0.11 + np.tanh((wr_val + 50) / 50) * 0.11 + np.tanh(mfi_val / 50 - 1) * 0.11 + np.tanh(stoch_rsi_val / 50 - 1) * 0.11 + np.tanh(cci_val / 100) * 0.11 + np.tanh(roc_val / 5) * 0.09 + np.tanh(bb_b_val * 2 - 1) * 0.08)
    trend_score = np.tanh(macd_val * 10) * 0.40 + ema_cross_val * 0.22 + np.tanh((adx_val - 25) / 15) * 0.18 + np.tanh(cci_val / 150) * 0.08 + supertrend_val * 0.12
    vol_score = np.tanh((vol_med - 0.02) * 20) * -0.30 + np.tanh((atr_val - 0.02) * 30) * -0.20 + np.tanh((keltner_val - 0.5) * 2) * -0.15
    entropy_score = np.tanh((entropy_val - 2.5) * 2) * -0.3
    volume_score = np.tanh((vol_conf - 1) * 2) * 0.30 + obv_val * 0.30 + np.tanh(vol_delta * 2) * 0.15 + np.tanh(mfi_val / 50 - 1) * 0.15
    mfi_score = np.tanh(mfi_val / 50 - 1)
    ema_score = ema_cross_val
    stoch_score = np.tanh(stoch_rsi_val / 50 - 1)
    adx_score = np.tanh((adx_val - 20) / 15)
    cci_score = np.tanh(cci_val / 100)
    roc_score = np.tanh(roc_val / 5)
    bb_score = np.tanh(bb_b_val * 2 - 1)
    keltner_score = np.tanh((keltner_val - 0.5) * 2)
    super_score = supertrend_val

    score = (
        weights["momentum"] * momentum_score +
        weights["trend"] * trend_score +
        weights["vol"] * vol_score +
        weights["entropy"] * entropy_score +
        weights["volume"] * volume_score +
        weights["mfi"] * mfi_score +
        weights["ema"] * ema_score +
        weights["stoch"] * stoch_score +
        weights["adx"] * adx_score +
        weights["cci"] * cci_score +
        weights["roc"] * roc_score +
        weights.get("bb", 0) * bb_score +
        weights.get("keltner", 0) * keltner_score +
        weights.get("super", 0) * super_score +
        funding_influence * 0.05
    )

    # Anomaly veto / dampen (expanded for v181)
    if (abs(tsi_val) > 40 or abs(coppock_val) > 10 or entropy_val > 3.5 or vol_short > 0.08 or
        abs(wr_val) > 90 or abs(obv_val) > 0.8 or mfi_val > 85 or mfi_val < 15 or
        abs(ema_cross_val) > 0.9 or stoch_rsi_val > 90 or stoch_rsi_val < 10 or
        atr_val > 0.05 or adx_val < 15 or abs(cci_val) > 200 or abs(roc_val) > 15 or
        bb_b_val > 0.95 or bb_b_val < 0.05 or abs(keltner_val - 0.5) > 0.45):
        score *= 0.3

    adaptive_thresh = 0.08 if regime == "ranging" else 0.05 if regime == "trending" else 0.12
    if adx_val > 30:
        adaptive_thresh *= 0.9  # slightly lower threshold in strong trends

    signals = []
    last_close = float(close.iloc[-1])
    if score > adaptive_thresh:
        signals.append({
            "side": "buy",
            "asset_class": asset_class,
            "regime": regime,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi_val),
            "tsi": float(tsi_val),
            "coppock": float(coppock_val),
            "obv": float(obv_val),
            "williams_r": float(wr_val),
            "mfi": float(mfi_val),
            "ema_cross": float(ema_cross_val),
            "stoch_rsi": float(stoch_rsi_val),
            "atr": float(atr_val),
            "adx": float(adx_val),
            "cci": float(cci_val),
            "roc": float(roc_val),
            "bb_percent_b": float(bb_b_val),
            "keltner_pos": float(keltner_val),
            "supertrend": float(supertrend_val),
            "entropy": float(entropy_val),
            "vol_conf": float(vol_conf),
            "vol_delta": float(vol_delta),
            "funding_influence": float(funding_influence),
            "reason": "multi_factor_bullish_v181"
        })
    elif score < -adaptive_thresh:
        signals.append({
            "side": "sell",
            "asset_class": asset_class,
            "regime": regime,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi_val),
            "tsi": float(tsi_val),
            "coppock": float(coppock_val),
            "obv": float(obv_val),
            "williams_r": float(wr_val),
            "mfi": float(mfi_val),
            "ema_cross": float(ema_cross_val),
            "stoch_rsi": float(stoch_rsi_val),
            "atr": float(atr_val),
            "adx": float(adx_val),
            "cci": float(cci_val),
            "roc": float(roc_val),
            "bb_percent_b": float(bb_b_val),
            "keltner_pos": float(keltner_val),
            "supertrend": float(supertrend_val),
            "entropy": float(entropy_val),
            "vol_conf": float(vol_conf),
            "vol_delta": float(vol_delta),
            "funding_influence": float(funding_influence),
            "reason": "multi_factor_bearish_v181"
        })
    return signals
