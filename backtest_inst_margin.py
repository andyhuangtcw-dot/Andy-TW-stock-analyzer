"""
三大法人同買 × 融資維持率 回測
資料來源：FinMind API (https://finmindtrade.com)

用法：
  pip install pandas numpy requests openpyxl
  python backtest_inst_margin.py --token 你的FinMindToken --start 2023-01-01 --end 2026-12-03
  python backtest_inst_margin.py --demo          # 用模擬資料測試流程

說明：
- 個股融資維持率官方不公布，這裡用「融資平均成本法」估算：
    每日新增融資以當日收盤價計入成本、減少時按平均成本扣除，
    維持率 = 收盤價 / (平均成本 × 融資成數) × 100%
  上市融資成數 60%、上櫃 50%（可用參數調整）。前 warmup 天只用來暖機成本，不產生訊號。
- 進場：訊號日隔天開盤價；出場：持有 H 個交易日後收盤價；扣除交易成本。
- 免費帳號 API 每小時有次數限制，資料會快取在 cache/ 資料夾，中斷後重跑會續抓。
"""
import argparse, os, time, json
import numpy as np
import pandas as pd
import requests

API = "https://api.finmindtrade.com/api/v4/data"
CACHE = "cache"

# ───────────────────────── 參數 ─────────────────────────
DEF = dict(
    hold_days=[5, 10, 20],      # 持有天數
    streak_n=3,                 # 三大連續同買天數
    mr_low=140.0,               # 低維持率門檻 (%)
    min_vol=500,                # 20日均量 (張) 下限
    min_margin=300,             # 融資餘額 (張) 下限，太少的維持率沒意義
    cost=0.585,                 # 來回交易成本 (%)：手續費0.1425%×2 + 證交稅0.3%
    loan_twse=0.6, loan_tpex=0.5,
    warmup=60,                  # 成本暖機天數
    cooldown=5,                 # 同一檔觸發後幾天內不重複計算
)

# ───────────────────────── 抓資料 ─────────────────────────
def fm_get(dataset, token, data_id=None, start=None, end=None, retry=5):
    p = {"dataset": dataset}
    if data_id: p["data_id"] = data_id
    if start: p["start_date"] = start
    if end: p["end_date"] = end
    h = {"Authorization": f"Bearer {token}"} if token else {}
    for i in range(retry):
        try:
            r = requests.get(API, params=p, headers=h, timeout=60)
            j = r.json()
            if j.get("status") == 200:
                return pd.DataFrame(j.get("data", []))
            if r.status_code == 402 or "upper limit" in str(j.get("msg", "")).lower():
                print("  達到 API 次數上限，等 10 分鐘…"); time.sleep(600); continue
            print("  API 回應:", j.get("msg")); time.sleep(3)
        except Exception as e:
            print("  連線錯誤:", e); time.sleep(5 * (i + 1))
    return pd.DataFrame()


def cached(name, fn):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    df = fn()
    if df is not None and len(df):
        df.to_pickle(f)
    return df


def load_universe(token, max_stocks=None, ids=None):
    info = cached("stock_info", lambda: fm_get("TaiwanStockInfo", token))
    info = info[info["type"].isin(["twse", "tpex"])]
    info = info[info["stock_id"].str.fullmatch(r"[1-9]\d{3}")]  # 排除 ETF/權證/特別股
    info = info.drop_duplicates("stock_id")[["stock_id", "stock_name", "type", "industry_category"]]
    if ids:
        info = info[info["stock_id"].isin(ids)]
    if max_stocks:
        info = info.head(max_stocks)
    return info.reset_index(drop=True)


def load_stock(sid, token, start, end):
    """回傳單一股票合併後的日資料"""
    px = cached(f"px_{sid}_{start}_{end}", lambda: fm_get("TaiwanStockPrice", token, sid, start, end))
    if px is None or px.empty:
        return None
    ins = cached(f"ins_{sid}_{start}_{end}", lambda: fm_get("TaiwanStockInstitutionalInvestorsBuySell", token, sid, start, end))
    mg = cached(f"mg_{sid}_{start}_{end}", lambda: fm_get("TaiwanStockMarginPurchaseShortSale", token, sid, start, end))
    return merge_stock(px, ins, mg)


def merge_stock(px, ins, mg):
    px = px.rename(columns={"Trading_Volume": "vol"})[["date", "stock_id", "open", "close", "vol"]].copy()
    px = px[px["close"] > 0]
    px["vol"] = px["vol"] / 1000  # 股 → 張
    # 法人：外資=Foreign_Investor+Foreign_Dealer_Self；自營商=Dealer_self+Dealer_Hedging
    if ins is not None and len(ins):
        ins = ins.copy()
        ins["net"] = (ins["buy"] - ins["sell"]) / 1000
        grp = {"Foreign_Investor": "f", "Foreign_Dealer_Self": "f", "Investment_Trust": "t",
               "Dealer_self": "d", "Dealer_Hedging": "d", "Dealer": "d"}
        ins["who"] = ins["name"].map(grp)
        ins = ins.dropna(subset=["who"]).pivot_table(index="date", columns="who", values="net", aggfunc="sum")
        px = px.merge(ins.reset_index(), on="date", how="left")
    for c in ["f", "t", "d"]:
        if c not in px: px[c] = 0.0
        px[c] = px[c].fillna(0.0)
    if mg is not None and len(mg):
        mg = mg[["date", "MarginPurchaseTodayBalance"]].rename(columns={"MarginPurchaseTodayBalance": "mbal"})
        px = px.merge(mg, on="date", how="left")
    else:
        px["mbal"] = np.nan
    return px.sort_values("date").reset_index(drop=True)

# ───────────────────────── 指標計算 ─────────────────────────
def margin_ratio(close, mbal, loan):
    """融資平均成本法估算維持率"""
    n = len(close); cost = np.full(n, np.nan)
    avg, prev = np.nan, np.nan
    for i in range(n):
        b, c = mbal[i], close[i]
        if np.isnan(b):
            cost[i] = avg; continue
        if np.isnan(prev) or np.isnan(avg) or prev <= 0:
            avg = c if b > 0 else np.nan
        elif b > prev:  # 新增融資以當日收盤計價
            avg = (avg * prev + c * (b - prev)) / b
        # 減少：平均成本不變
        prev = b; cost[i] = avg
    with np.errstate(invalid="ignore", divide="ignore"):
        return close / (cost * loan) * 100


def build_features(df, mtype, P):
    df = df.copy()
    loan = P["loan_twse"] if mtype == "twse" else P["loan_tpex"]
    df["mr"] = margin_ratio(df["close"].values, df["mbal"].values.astype(float), loan)
    df["buy3"] = (df["f"] > 0) & (df["t"] > 0) & (df["d"] > 0)
    df["streak"] = df["buy3"].astype(int).groupby((~df["buy3"]).cumsum()).cumsum()
    df["vol20"] = df["vol"].rolling(20).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["mbal_chg5"] = df["mbal"] - df["mbal"].shift(5)
    df["mr_min10"] = df["mr"].rolling(10).min()
    nxt_open = df["open"].shift(-1)
    for H in P["hold_days"]:
        df[f"r{H}"] = (df["close"].shift(-H) / nxt_open - 1) * 100 - P["cost"]
    df["valid"] = (np.arange(len(df)) >= P["warmup"]) & (df["vol20"] >= P["min_vol"])
    df["mok"] = df["mbal"] >= P["min_margin"]
    return df


def define_groups(df, P):
    v, lowmr = df["valid"], df["mok"] & (df["mr"] < P["mr_low"])
    st = df["streak"] >= P["streak_n"]
    trend = df["close"] > df["ma20"]
    mdown = df["mbal_chg5"] < 0
    rebound = df["mr"] > df["mr_min10"] * 1.03
    return {
        "0 基準：全部股票日": v,
        "1 三大單日同買": v & df["buy3"],
        f"2 三大連{P['streak_n']}日同買": v & st,
        "3 單日同買+低維持率": v & df["buy3"] & lowmr,
        f"4 連{P['streak_n']}日同買+低維持率": v & st & lowmr,
        "5 單日同買+融資減+站上MA20": v & df["buy3"] & mdown & trend,
        f"6 連{P['streak_n']}日同買+低維持率+融資減+維持率回升+站上MA20": v & st & lowmr & mdown & rebound & trend,
        "7 對照：低維持率(無法人條件)": v & lowmr,
    }


def apply_cooldown(mask, k):
    if k <= 0: return mask
    out = np.zeros(len(mask), bool); last = -10**9
    for i, m in enumerate(mask.values):
        if m and i - last > k:
            out[i] = True; last = i
    return pd.Series(out, index=mask.index)

# ───────────────────────── 主流程 ─────────────────────────
def run(stocks_data, P):
    rows = []
    for sid, (df, mtype, name) in stocks_data.items():
        f = build_features(df, mtype, P)
        for g, m in define_groups(f, P).items():
            m = m.fillna(False)
            if not g.startswith("0") and not g.startswith("7"):
                m = apply_cooldown(m, P["cooldown"])
            sel = f.loc[m, ["date", "close", "mr", "streak"] + [f"r{H}" for H in P["hold_days"]]].copy()
            sel["group"], sel["stock_id"], sel["name"] = g, sid, name
            rows.append(sel)
    sig = pd.concat(rows, ignore_index=True)
    # 市場同期平均報酬（用基準組），算超額報酬
    base = sig[sig["group"].str.startswith("0")]
    for H in P["hold_days"]:
        mkt = base.groupby("date")[f"r{H}"].mean().rename(f"m{H}")
        sig = sig.merge(mkt, on="date", how="left")
        sig[f"x{H}"] = sig[f"r{H}"] - sig[f"m{H}"]
    summ = []
    for g, d in sig.groupby("group"):
        row = {"組別": g, "訊號數": len(d), "股票數": d["stock_id"].nunique()}
        for H in P["hold_days"]:
            r = d[f"r{H}"].dropna(); x = d[f"x{H}"].dropna()
            row[f"{H}日勝率%"] = round((r > 0).mean() * 100, 1) if len(r) else np.nan
            row[f"{H}日平均%"] = round(r.mean(), 2) if len(r) else np.nan
            row[f"{H}日中位%"] = round(r.median(), 2) if len(r) else np.nan
            row[f"{H}日超額%"] = round(x.mean(), 2) if len(x) else np.nan
            row[f"{H}日贏大盤%"] = round((x > 0).mean() * 100, 1) if len(x) else np.nan
        summ.append(row)
    return pd.DataFrame(summ).sort_values("組別"), sig


def demo_data(n_stocks=150, n_days=700, seed=1):
    """模擬資料：只用來驗證程式流程，結果沒有參考價值"""
    rng = np.random.default_rng(seed); out = {}
    dates = pd.bdate_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")
    mkt = rng.normal(0.0003, 0.01, n_days)
    for k in range(n_stocks):
        sid = str(1101 + k)
        ret = mkt + rng.normal(0, 0.02, n_days)
        close = 50 * np.exp(np.cumsum(ret)); open_ = close * (1 + rng.normal(0, 0.005, n_days))
        vol = rng.lognormal(7.5, 0.5, n_days)
        flow = rng.normal(0, 1, (3, n_days)) + 0.3 * np.sign(np.r_[ret[1:], 0])[None, :]
        mbal = np.maximum(100, 3000 + np.cumsum(rng.normal(0, 40, n_days) + 300 * ret))
        df = pd.DataFrame(dict(date=dates, stock_id=sid, open=open_, close=close, vol=vol,
                               f=flow[0] * 100, t=flow[1] * 30, d=flow[2] * 50, mbal=mbal))
        out[sid] = (df, "twse" if k % 2 else "tpex", f"模擬{sid}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", default=os.getenv("FINMIND_TOKEN", ""))
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--max-stocks", type=int, default=None, help="只跑前 N 檔（先小量測試）")
    ap.add_argument("--ids", default=None, help="指定股票，逗號分隔，例如 2330,2317")
    ap.add_argument("--mr-low", type=float, default=DEF["mr_low"])
    ap.add_argument("--streak", type=int, default=DEF["streak_n"])
    ap.add_argument("--sleep", type=float, default=0.5, help="每次 API 呼叫間隔秒數")
    ap.add_argument("--out", default="回測結果_法人同買_融資維持率.xlsx")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    P = dict(DEF, mr_low=a.mr_low, streak_n=a.streak)

    if a.demo:
        data = demo_data()
    else:
        uni = load_universe(a.token, a.max_stocks, a.ids.split(",") if a.ids else None)
        print(f"股票數：{len(uni)}，期間 {a.start} ~ {a.end}")
        data = {}
        for i, r in uni.iterrows():
            had = os.path.exists(os.path.join(CACHE, f"px_{r.stock_id}_{a.start}_{a.end}.pkl"))
            df = load_stock(r.stock_id, a.token, a.start, a.end)
            if df is not None and len(df) > P["warmup"] + 30:
                data[r.stock_id] = (df, r.type, r.stock_name)
            if not had: time.sleep(a.sleep)
            if (i + 1) % 50 == 0: print(f"  已處理 {i+1}/{len(uni)}")

    summ, sig = run(data, P)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n" + summ.to_string(index=False))
    with pd.ExcelWriter(a.out) as w:
        summ.to_excel(w, sheet_name="摘要", index=False)
        pd.DataFrame([P]).T.rename(columns={0: "值"}).to_excel(w, sheet_name="參數")
        sig[~sig["group"].str.startswith("0") & ~sig["group"].str.startswith("7")] \
            .sort_values(["group", "date"]).to_excel(w, sheet_name="訊號明細", index=False)
    print(f"\n已輸出：{a.out}")


if __name__ == "__main__":
    main()
