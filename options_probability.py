"""
options_probability.py — 美股選擇權隱含機率模組（Massive API）

功能
  輸入：代號、目標價（可多個）、天數或日期
  輸出：
    1. 到期時 > / < 目標價的機率（Breeden–Litzenberger，含 skew）
    2. 期間內「曾碰觸」目標價的機率（障礙機率，GBM 封閉解）
    3. 風險中性機率密度 / 累積分佈圖、分位數、預期波動區間

方法
  - 每個到期日：取 OTM 合約（K<S 用 put、K>S 用 call）的 IV，對 log-moneyness 做二次擬合（smile）
  - 任意天數：在前後兩個到期日之間，以「總變異數 σ²T」對時間線性內插
  - 以擬合 IV 重建細格 call 價，數值微分得 CDF / PDF（比直接微分市場價穩定）

用法
  獨立執行： streamlit run options_probability.py
  整合 AI_T9： from options_probability import render_options_probability
               with tab_x: render_options_probability()
  API Key 讀取順序：st.secrets["MASSIVE_API_KEY"] → 環境變數 MASSIVE_API_KEY → 側欄輸入

注意：結果為「風險中性機率」，非真實世界機率；未計股利。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests

_erf = np.vectorize(math.erf, otypes=[float])


class norm:  # 取代 scipy.stats.norm，免額外依賴
    @staticmethod
    def cdf(x):
        r = 0.5 * (1.0 + _erf(np.asarray(x, float) / math.sqrt(2.0)))
        return float(r) if np.ndim(r) == 0 else r

BASE_URL = "https://api.massive.com"


# ════════════════════════════════════════════════════════════════
# 1. Massive 資料抓取
# ════════════════════════════════════════════════════════════════
def _get(url: str, api_key: str, params: dict | None = None) -> dict:
    params = dict(params or {})
    params["apiKey"] = api_key
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def fetch_option_chain(ticker: str, api_key: str, exp_from: str, exp_to: str) -> list[dict]:
    """抓 exp_from ~ exp_to 之間所有合約（自動翻頁）。"""
    url = f"{BASE_URL}/v3/snapshot/options/{ticker.upper()}"
    params = {"expiration_date.gte": exp_from, "expiration_date.lte": exp_to, "limit": 250}
    out: list[dict] = []
    data = _get(url, api_key, params)
    while True:
        out.extend(data.get("results", []) or [])
        nxt = data.get("next_url")
        if not nxt:
            break
        data = _get(nxt, api_key)
    return out


def fetch_spot(ticker: str, api_key: str, chain: list[dict] | None = None) -> float | None:
    """現價：優先用 chain 內 underlying_asset.price，否則用前一日收盤。"""
    for o in chain or []:
        p = (o.get("underlying_asset") or {}).get("price")
        if p:
            return float(p)
    try:
        d = _get(f"{BASE_URL}/v2/aggs/ticker/{ticker.upper()}/prev", api_key)
        res = d.get("results") or []
        if res:
            return float(res[0]["c"])
    except Exception:
        pass
    return None


# ════════════════════════════════════════════════════════════════
# 2. Black-Scholes 工具
# ════════════════════════════════════════════════════════════════
def bs_call(S, K, T, r, sigma):
    S, K, sigma = np.asarray(S, float), np.asarray(K, float), np.asarray(sigma, float)
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_price(S, K, T, r, sigma, cp):
    c = bs_call(S, K, T, r, sigma)
    return c if cp == "call" else c - S + K * math.exp(-r * T)


def implied_vol(price, S, K, T, r, cp):
    """二分法求 IV（Massive 沒給 IV 時備援）。"""
    intrinsic = max(0.0, (S - K * math.exp(-r * T)) if cp == "call" else (K * math.exp(-r * T) - S))
    if price <= intrinsic + 1e-6 or T <= 0:
        return None
    lo, hi = 1e-4, 5.0
    if float(bs_price(S, K, T, r, hi, cp)) < price:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(bs_price(S, K, T, r, mid, cp)) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ════════════════════════════════════════════════════════════════
# 3. 清洗 + 每個到期日擬合 smile
# ════════════════════════════════════════════════════════════════
@dataclass
class Smile:
    expiry: date
    T: float                 # 年
    coef: np.ndarray         # 總變異數 w(k) = IV²·T = poly(k), k = ln(K/S)
    k_min: float
    k_max: float
    n_points: int
    atm_iv: float = 0.0

    def __post_init__(self):
        d = np.polyder(self.coef)
        # 翼端外插：在端點保持 w、w′、w″ 連續（二階連續 → 密度不跳動），
        # 曲率再以指數衰減，最終斜率不超過 1（Lee 上限 2，取保守值）
        self.sL = float(np.clip(np.polyval(d, self.k_min), -1.0, 0.0))
        self.sR = float(np.clip(np.polyval(d, self.k_max), 0.0, 1.0))
        self.wL = float(np.polyval(self.coef, self.k_min))
        self.wR = float(np.polyval(self.coef, self.k_max))
        c2 = float(np.polyval(np.polyder(d), 0.0)) if len(self.coef) >= 3 else 0.0   # w″
        self.c2 = max(c2, 0.0)

        def _L(s):
            return 0.0 if self.c2 <= 0 else min(max(1.0 - abs(s), 0.0) / self.c2, 0.5)
        self.LL, self.LR = _L(self.sL), _L(self.sR)

    def _tail(self, x, L):
        if L <= 0:
            return 0.0 * x
        return self.c2 * L * L * (np.exp(-x / L) - 1 + x / L)

    def w(self, k):
        k = np.asarray(k, float)
        w = np.polyval(self.coef, np.clip(k, self.k_min, self.k_max))
        xl = np.maximum(self.k_min - k, 0)
        xr = np.maximum(k - self.k_max, 0)
        w = np.where(k < self.k_min, self.wL + self.sL * (k - self.k_min) + self._tail(xl, self.LL), w)
        w = np.where(k > self.k_max, self.wR + self.sR * (k - self.k_max) + self._tail(xr, self.LR), w)
        return np.maximum(w, (0.01**2) * self.T)

    def iv(self, k):
        return np.clip(np.sqrt(self.w(k) / self.T), 0.01, 5.0)


def chain_to_df(chain: list[dict], S: float, r: float, today: date,
                max_spread: float = 0.5, min_oi: int = 0) -> pd.DataFrame:
    rows = []
    stat = {"原始合約": len(chain), "非OTM": 0, "OI不足": 0, "價差過大": 0, "無IV也無價格": 0}
    for o in chain:
        d = o.get("details") or {}
        q = o.get("last_quote") or {}
        try:
            K = float(d["strike_price"])
            exp = datetime.strptime(d["expiration_date"], "%Y-%m-%d").date()
            cp = d["contract_type"]
        except Exception:
            continue
        # 只留 OTM（smile 由 OTM 組成）
        if (cp == "call" and K < S) or (cp == "put" and K > S):
            stat["非OTM"] += 1
            continue
        oi = o.get("open_interest")
        if oi is not None and oi < min_oi:     # 沒有 OI 欄位就不過濾
            stat["OI不足"] += 1
            continue
        # 價格：有報價用中價（並檢查價差）；無報價（Starter/Developer 方案）改用成交價/收盤價
        bid, ask = q.get("bid") or 0, q.get("ask") or 0
        mid = None
        if bid > 0 and ask >= bid:
            mid = (bid + ask) / 2
            if (ask - bid) / mid > max_spread:
                stat["價差過大"] += 1
                continue
        else:
            mid = ((o.get("last_trade") or {}).get("price")
                   or (o.get("day") or {}).get("close") or None)
        T = max((exp - today).days, 0.5) / 365.0
        iv = o.get("implied_volatility")
        if not iv or iv <= 0 or iv > 5:
            iv = implied_vol(mid, S, K, T, r, cp) if mid else None
        if not iv:
            stat["無IV也無價格"] += 1
            continue
        rows.append(dict(expiry=exp, T=T, K=K, cp=cp, mid=mid, iv=float(iv), oi=oi,
                         k=math.log(K / S)))
    df = pd.DataFrame(rows)
    df.attrs["stat"] = stat
    return df


def fit_smiles(df: pd.DataFrame, S: float, min_points: int = 6) -> list[Smile]:
    smiles = []
    for exp, g in df.groupby("expiry"):
        T = g["T"].iloc[0]
        # 限制 moneyness 在約 ±3 個標準差內，避免極端翼端雜訊
        atm_guess = g.loc[(g["k"]).abs().idxmin(), "iv"]
        band = 3 * atm_guess * math.sqrt(T) + 0.05
        g = g[g["k"].abs() <= band]
        if len(g) < min_points:
            continue
        k, tv = g["k"].to_numpy(), (g["iv"] ** 2 * T).to_numpy()
        wt = 1.0 / (1.0 + (k / (atm_guess * math.sqrt(T))) ** 2)   # ATM 權重較高，但翼端仍有份量
        deg = 2 if len(g) >= 8 else 1
        coef = np.polyfit(k, tv, deg, w=wt)
        # 去除離群點（殘差 > 3×MAD）後重擬合
        res = tv - np.polyval(coef, k)
        mad = np.median(np.abs(res - np.median(res))) + 1e-12
        keep = np.abs(res) <= 3 * 1.4826 * mad
        if keep.sum() >= min_points and keep.sum() < len(k):
            k, tv, wt = k[keep], tv[keep], wt[keep]
            coef = np.polyfit(k, tv, deg, w=wt)
        if deg == 2 and coef[0] < 0:               # 凹形 smile 不合理 → 退回線性
            coef = np.polyfit(k, tv, 1, w=wt)
        sm = Smile(exp, T, coef, float(k.min()), float(k.max()), len(k))
        sm.atm_iv = float(sm.iv(0.0))
        smiles.append(sm)
    return sorted(smiles, key=lambda s: s.T)


def iv_at(smiles: list[Smile], k, T: float):
    """任意 T 的 IV：總變異數對時間線性內插；範圍外以最近到期日的 IV 平移。"""
    k = np.asarray(k, float)
    if T <= smiles[0].T:
        return smiles[0].iv(k)
    if T >= smiles[-1].T:
        return smiles[-1].iv(k)
    for a, b in zip(smiles[:-1], smiles[1:]):
        if a.T <= T <= b.T:
            wa, wb = a.iv(k) ** 2 * a.T, b.iv(k) ** 2 * b.T
            w = wa + (wb - wa) * (T - a.T) / (b.T - a.T)
            return np.sqrt(np.maximum(w, 1e-8) / T)
    return smiles[-1].iv(k)


# ════════════════════════════════════════════════════════════════
# 4. 機率計算
# ════════════════════════════════════════════════════════════════
@dataclass
class Distribution:
    S: float
    T: float
    r: float
    K: np.ndarray
    sf: np.ndarray    # P(S_T > K)
    pdf: np.ndarray

    def p_above(self, x):
        return float(np.interp(x, self.K, self.sf))

    def quantile(self, q):
        cdf = 1 - self.sf
        return float(np.interp(q, cdf, self.K))


def risk_neutral_dist(smiles, S, T, r, n=1200) -> Distribution:
    sig0 = float(iv_at(smiles, 0.0, T))
    span = max(5 * sig0 * math.sqrt(T), 0.15)
    K = S * np.exp(np.linspace(-span, span, n))
    iv = iv_at(smiles, np.log(K / S), T)
    C = bs_call(S, K, T, r, iv)
    pdf = math.exp(r * T) * np.gradient(np.gradient(C, K), K)   # Breeden–Litzenberger
    pdf = np.clip(pdf, 0, None)
    # 尾端質量：grid 左側以下的機率 = 1 + e^{rT}·dC/dK(K0)
    tail_lo = float(np.clip(1 + math.exp(r * T) * (C[1] - C[0]) / (K[1] - K[0]), 0, 1))
    mass = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(K))])
    body = mass[-1] if mass[-1] > 0 else 1.0
    cdf = tail_lo + (1 - tail_lo) * mass / body if tail_lo < 1 else mass / body
    pdf = pdf * (1 - tail_lo) / body
    sf = np.clip(1 - cdf, 0, 1)
    return Distribution(S, T, r, K, sf, pdf)


def touch_prob(S, H, T, r, sigma) -> float:
    """GBM 下 [0,T] 內觸及障礙 H 的機率（反射原理封閉解）。"""
    if H == S:
        return 1.0
    nu = r - 0.5 * sigma**2
    b = math.log(H / S)
    st = sigma * math.sqrt(T)
    if H > S:
        p = norm.cdf((-b + nu * T) / st) + math.exp(2 * nu * b / sigma**2) * norm.cdf((-b - nu * T) / st)
    else:
        p = norm.cdf((b - nu * T) / st) + math.exp(2 * nu * b / sigma**2) * norm.cdf((b + nu * T) / st)
    return float(min(max(p, 0.0), 1.0))


def analyze(chain, S, targets, days, r=0.04, today=None, max_spread=0.5, min_oi=0, min_dte=3):
    today = today or date.today()
    df = chain_to_df(chain, S, r, today, max_spread, min_oi)
    if df.empty:
        st_ = df.attrs.get("stat", {})
        if st_.get("原始合約", 0) == 0:
            raise ValueError("API 沒回傳任何合約：請確認代號、方案是否含 Options Snapshot")
        raise ValueError("過濾後沒有可用合約。篩選統計：" +
                         "、".join(f"{k} {v}" for k, v in st_.items()) +
                         "。若多為「無IV也無價格」，代表方案不含 IV/報價或非交易時段資料為空。")
    # 排除即將到期合約（剩 1~2 天的 IV 年化後雜訊極大）；若目標期間本身很短則保留
    dte = (df["T"] * 365).round()
    if min_dte > 0 and (dte >= min_dte).any() and days >= min_dte:
        df = df[dte >= min_dte]
    smiles = fit_smiles(df, S)
    if not smiles:
        raise ValueError("沒有任何到期日有足夠合約可擬合 smile")
    T = days / 365.0
    dist = risk_neutral_dist(smiles, S, T, r)
    rows = []
    for H in targets:
        p_up = dist.p_above(H)
        sig_h = float(iv_at(smiles, math.log(H / S), T))
        p_end = p_up if H >= S else 1 - p_up
        # 碰觸機率：GBM 封閉解，再以 skew 調整（比值法），並不得低於到期機率
        bs_end = float(norm.cdf((math.log(S / H) + (r - sig_h**2 / 2) * T) / (sig_h * math.sqrt(T))))
        bs_end = bs_end if H >= S else 1 - bs_end
        p_touch = touch_prob(S, H, T, r, sig_h)
        if bs_end > 1e-9:
            p_touch = min(1.0, max(p_end, p_touch * p_end / bs_end))
        rows.append({
            "目標價": H,
            "距現價": f"{(H / S - 1) * 100:+.1f}%",
            "方向": "上漲" if H >= S else "下跌",
            "到期時越過機率": p_end,
            "期間內碰觸機率": p_touch,
            "該價位IV": sig_h,
        })
    return dict(df=df, smiles=smiles, dist=dist, table=pd.DataFrame(rows))


# ════════════════════════════════════════════════════════════════
# 5. Streamlit UI
# ════════════════════════════════════════════════════════════════
def _get_api_key(st):
    try:
        k = st.secrets.get("MASSIVE_API_KEY")
        if k:
            return k
    except Exception:
        pass
    return os.getenv("MASSIVE_API_KEY") or st.sidebar.text_input("Massive API Key", type="password")


def render_options_probability():
    import plotly.graph_objects as go
    import streamlit as st

    st.subheader("📈 選擇權隱含股價機率")
    api_key = _get_api_key(st)

    c1, c2, c3 = st.columns([1, 2, 1])
    ticker = c1.text_input("代號", "NVDA").upper().strip()
    targets_txt = c2.text_input("目標價（逗號分隔，可多個）", "")
    mode = c3.radio("期間", ["天數", "日期"], horizontal=True)
    if mode == "天數":
        days = st.number_input("未來天數（日曆日）", 1, 900, 30)
    else:
        d = st.date_input("目標日期", date.today() + timedelta(days=30))
        days = max((d - date.today()).days, 1)

    with st.expander("進階設定"):
        a1, a2, a3, a4, a5 = st.columns(5)
        r = a1.number_input("無風險利率", 0.0, 0.2, 0.04, 0.005, format="%.3f")
        max_spread = a2.number_input("最大買賣價差比", 0.05, 2.0, 0.5, 0.05)
        min_oi = a3.number_input("最低未平倉量", 0, 100000, 10)
        spot_override = a4.number_input("自訂現價（0=自動）", 0.0, 1e6, 0.0)
        min_dte = a5.number_input("排除剩餘天數 <", 0, 30, 3)

    if not st.button("計算", type="primary"):
        return
    if not api_key:
        st.error("請提供 Massive API Key")
        return

    with st.spinner("抓取選擇權鏈…"):
        today = date.today()
        exp_to = today + timedelta(days=int(days * 1.6) + 45)
        try:
            chain = fetch_option_chain(ticker, api_key, today.isoformat(), exp_to.isoformat())
        except requests.HTTPError as e:
            st.error(f"API 錯誤：{e}（Options Basic 方案無 snapshot 權限）")
            return
        S = spot_override or fetch_spot(ticker, api_key, chain)
    if not S:
        st.error("取不到現價，請在進階設定手動輸入")
        return

    try:
        targets = [float(x) for x in targets_txt.replace("，", ",").split(",") if x.strip()]
    except ValueError:
        st.error("目標價格式錯誤")
        return
    if not targets:
        targets = [round(S * m, 2) for m in (0.85, 0.9, 0.95, 1.05, 1.1, 1.15)]

    try:
        res = analyze(chain, S, targets, days, r, today, max_spread, min_oi, min_dte)
    except ValueError as e:
        st.error(str(e))
        return
    dist, smiles = res["dist"], res["smiles"]

    # ── 摘要
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("現價", f"{S:,.2f}")
    m2.metric("期間 ATM IV", f"{float(iv_at(smiles, 0.0, days / 365)) * 100:.1f}%")
    lo, hi = dist.quantile(0.16), dist.quantile(0.84)
    m3.metric("±1σ 區間 (68%)", f"{lo:,.1f} ~ {hi:,.1f}")
    m4.metric("中位數", f"{dist.quantile(0.5):,.2f}")

    tbl = res["table"].copy()
    for c in ["到期時越過機率", "期間內碰觸機率", "該價位IV"]:
        tbl[c] = tbl[c].map(lambda v: f"{v * 100:.1f}%")
    st.dataframe(tbl, hide_index=True, use_container_width=True)

    q = [0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95]
    st.caption("分位數： " + "　".join(f"P{int(x * 100)} = {dist.quantile(x):,.1f}" for x in q))

    # ── 圖
    mask = (dist.K > dist.quantile(0.003)) & (dist.K < dist.quantile(0.997))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dist.K[mask], y=dist.pdf[mask], name="機率密度",
                             fill="tozeroy", line=dict(color="#4C78A8")))
    fig.add_trace(go.Scatter(x=dist.K[mask], y=dist.sf[mask] * 100, name="P(股價 > K) %",
                             yaxis="y2", line=dict(color="#E45756", dash="dot")))
    fig.add_vline(x=S, line_color="gray", annotation_text="現價")
    for H in targets:
        fig.add_vline(x=H, line_color="#F58518", line_dash="dash", annotation_text=f"{H:g}")
    fig.update_layout(height=420, margin=dict(t=30, b=30),
                      xaxis_title="股價", yaxis=dict(title="密度", showticklabels=False),
                      yaxis2=dict(title="%", overlaying="y", side="right", range=[0, 100]),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("使用的到期日 / smile"):
        st.dataframe(pd.DataFrame([{
            "到期日": s.expiry, "天數": round(s.T * 365), "合約數": s.n_points,
            "ATM IV": f"{s.atm_iv * 100:.1f}%",
        } for s in smiles]), hide_index=True)

    st.caption("⚠️ 風險中性機率：反映市場定價（含避險溢價），非真實世界機率；下跌機率通常偏高。"
               "未計股利；跨財報的期間分佈會較寬。碰觸機率為 GBM 近似並以 skew 校正。")


if __name__ == "__main__":
    import streamlit as st
    st.set_page_config(page_title="選擇權隱含機率", layout="wide")
    render_options_probability()
