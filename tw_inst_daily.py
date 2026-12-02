# -*- coding: utf-8 -*-
"""台股三大法人買賣超日報：抓 FinMind 全市場資料 → 產生 Excel → 用 Gmail 寄出
環境變數（放 GitHub Secrets）：FINMIND_TOKEN、GMAIL_USER、GMAIL_APP_PASSWORD、MAIL_TO（多個收件人用逗號分隔）
版本：2026-12-02（改 18:00 執行）
"""
import os, io, sys, time, smtplib, datetime as dt
from email.message import EmailMessage
import requests
import pandas as pd

API = 'https://api.finmindtrade.com/api/v4/data'
PERIODS = (1, 3, 5, 10, 20)
TOKEN = os.environ.get('FINMIND_TOKEN', '').strip()
TW = dt.timezone(dt.timedelta(hours=8))


def api(params, tries=3):
    params = dict(params, token=TOKEN)
    last = None
    for i in range(tries):
        try:
            r = requests.get(API, params=params, timeout=60)
            j = r.json()
            if j.get('status') == 200 or isinstance(j.get('data'), list):
                return j.get('data') or []
            last = RuntimeError(j.get('msg') or f'HTTP {r.status_code}')
        except Exception as e:  # noqa
            last = e
        time.sleep(3 * (i + 1))
    raise last


def trading_dates(n=20):
    end = dt.datetime.now(TW).date()
    rows = api({'dataset': 'TaiwanStockPrice', 'data_id': '2330', 'start_date': str(end - dt.timedelta(days=50)), 'end_date': str(end)})
    return sorted({r['date'] for r in rows})[-n:]


def load_day(date):
    inst = api({'dataset': 'TaiwanStockInstitutionalInvestorsBuySell', 'start_date': date, 'end_date': date})
    px = api({'dataset': 'TaiwanStockPrice', 'start_date': date, 'end_date': date})
    return inst, px


def build_day(inst, px, date):
    rows = {}
    for r in inst:
        nm, net = str(r.get('name', '')), (r.get('buy') or 0) - (r.get('sell') or 0)
        a = rows.setdefault(r['stock_id'], [0.0, 0.0, 0.0])
        if 'Foreign' in nm or '外資' in nm:
            a[0] += net
        elif 'Investment_Trust' in nm or '投信' in nm:
            a[1] += net
        elif 'Dealer' in nm or '自營' in nm:
            a[2] += net
    df = pd.DataFrame([(k, *v) for k, v in rows.items()], columns=['id', 'f', 't', 'd'])
    p = pd.DataFrame(px)
    if len(p):
        p = p[['stock_id', 'close', 'Trading_Volume']].rename(columns={'stock_id': 'id', 'Trading_Volume': 'vol'})
        df = df.merge(p, on='id', how='left')
    else:
        df['close'], df['vol'] = None, None
    df['date'] = date
    return df


def aggregate(D, dates, n, info):
    ds = dates[-n:]
    x = D[D.date.isin(ds)].copy()
    for k in ('f', 't', 'd'):
        x[k + '_amt'] = x[k] * x.close
    g = x.groupby('id').agg(f=('f', 'sum'), t=('t', 'sum'), d=('d', 'sum'), f_amt=('f_amt', 'sum'), t_amt=('t_amt', 'sum'),
                            d_amt=('d_amt', 'sum'), vol=('vol', 'sum'))
    last = D[D.date == dates[-1]].set_index('id').close
    base_i = len(dates) - n - 1
    base = D[D.date == dates[base_i]].set_index('id').close if base_i >= 0 else None
    g['close'] = last
    g['chg'] = (last / base - 1) * 100 if base is not None else float('nan')
    g['tot'] = g.f + g.t + g.d
    g['tot_amt'] = g.f_amt + g.t_amt + g.d_amt
    g['pct_vol'] = g.tot / g.vol * 100
    # 連買天數（外資、投信）
    piv = {k: D.pivot_table(index='id', columns='date', values=k, aggfunc='sum').reindex(columns=dates) for k in ('f', 't')}
    for k, col in (('f', 'f_streak'), ('t', 't_streak')):
        m = (piv[k].fillna(0) > 0).iloc[:, ::-1]
        g[col] = m.cumprod(axis=1).sum(axis=1).reindex(g.index).fillna(0).astype(int)
    g = g.join(info, how='left').reset_index()
    g = g[~g.id.str.match(r'^0') & (g.id.str.len() == 4)]          # 排除 ETF／權證／特別股
    g = g[(g[['f', 't', 'd']].abs().sum(axis=1) > 0)]
    return g


def to_sheet(g):
    out = pd.DataFrame({
        '代號': g['id'], '名稱': g['name'], '產業': g['ind'], '市場': g['mkt'], '收盤': g.close, '期間漲跌%': g.chg.round(2),
        '外資(億)': (g.f_amt / 1e8).round(2), '投信(億)': (g.t_amt / 1e8).round(2), '自營商(億)': (g.d_amt / 1e8).round(2), '三大合計(億)': (g.tot_amt / 1e8).round(2),
        '外資(張)': (g.f / 1000).round(0), '投信(張)': (g.t / 1000).round(0), '自營商(張)': (g.d / 1000).round(0), '三大合計(張)': (g.tot / 1000).round(0),
        '合計佔成交量%': g.pct_vol.round(2), '外資連買天數': g.f_streak, '投信連買天數': g.t_streak,
        '三大同買': ((g.f > 0) & (g.t > 0) & (g.d > 0)).map({True: '是', False: ''})})
    return out.sort_values('三大合計(億)', ascending=False)


def html_table(df, cols):
    th = ''.join(f'<th style="padding:4px 8px;border-bottom:1px solid #ccc;text-align:left">{c}</th>' for c in cols)
    trs = ''
    for _, r in df.iterrows():
        tds = ''
        for c in cols:
            v = r[c]
            color = ''
            if isinstance(v, (int, float)) and c not in ('代號', '收盤') and pd.notna(v):
                color = 'color:#c62828' if v > 0 else 'color:#2e7d32' if v < 0 else ''
                v = f'{v:+,.2f}' if '億' in c or '%' in c else f'{v:+,.0f}'
            tds += f'<td style="padding:4px 8px;border-bottom:1px solid #eee;{color}">{"" if pd.isna(v) else v}</td>'
        trs += f'<tr>{tds}</tr>'
    return f'<table style="border-collapse:collapse;font-size:13px">{"<tr>" + th + "</tr>"}{trs}</table>'


def main():
    if not TOKEN:
        sys.exit('缺少 FINMIND_TOKEN')
    today = dt.datetime.now(TW).date().isoformat()
    # 18:00 執行時法人資料通常已公布；萬一還沒有就等 15 分鐘再試（最多 2 次）
    for attempt in range(3):
        dates = trading_dates(max(PERIODS))
        inst_last, _ = load_day(dates[-1])
        if inst_last and dates[-1] == today:
            break
        if os.environ.get('FORCE_SEND'):
            break
        if dt.datetime.now(TW).weekday() >= 5:
            print('週末，不寄送'); return
        print(f'{today} 的資料還沒好（最新 {dates[-1]}，法人 {len(inst_last)} 筆），15 分鐘後重試')
        if attempt < 2:
            time.sleep(900)
    if dates[-1] != today and not os.environ.get('FORCE_SEND'):
        print(f'今天 {today} 不是交易日或資料到現在還沒公布，不寄送（手動執行時設 FORCE_SEND=1 可寄最新交易日）'); return
    info_rows = api({'dataset': 'TaiwanStockInfo'})
    info = pd.DataFrame(info_rows).drop_duplicates('stock_id').set_index('stock_id')
    info = pd.DataFrame({'name': info.stock_name, 'ind': info.industry_category,
                         'mkt': info.type.map({'twse': '上市', 'tpex': '上櫃'}).fillna(info.type)})
    frames = []
    for d in dates:
        inst, px = load_day(d)
        frames.append(build_day(inst, px, d))
        time.sleep(0.3)
    D = pd.concat(frames, ignore_index=True)
    aggs = {n: aggregate(D, dates, n, info) for n in PERIODS}
    # ── Excel ──
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as xw:
        summ = []
        for n in PERIODS:
            g = aggs[n]
            summ.append({'期間': f'近{n}日（{dates[-n]}～{dates[-1]}）', '外資(億)': round(g.f_amt.sum() / 1e8, 1), '投信(億)': round(g.t_amt.sum() / 1e8, 1),
                         '自營商(億)': round(g.d_amt.sum() / 1e8, 1), '三大合計(億)': round(g.tot_amt.sum() / 1e8, 1),
                         '三大同買檔數': int(((g.f > 0) & (g.t > 0) & (g.d > 0)).sum())})
        pd.DataFrame(summ).to_excel(xw, sheet_name='摘要', index=False)
        for n in PERIODS:
            to_sheet(aggs[n]).to_excel(xw, sheet_name=f'近{n}日', index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = 'C2'
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = 12
    xlsx = buf.getvalue()
    # ── 郵件內文 ──
    s5 = to_sheet(aggs[5]); s1 = to_sheet(aggs[1])
    cols = ['代號', '名稱', '產業', '期間漲跌%', '外資(億)', '投信(億)', '自營商(億)', '三大合計(億)', '外資連買天數', '投信連買天數']
    all3 = s5[s5['三大同買'] == '是'].head(15)
    body = (f'<div style="font-family:Arial,\'Microsoft JhengHei\',sans-serif">'
            f'<h3>台股三大法人買賣超日報｜{dates[-1]}</h3>'
            + html_table(pd.DataFrame(summ), list(summ[0].keys()))
            + '<h4>近1日 買超前15（三大合計金額）</h4>' + html_table(s1.head(15), cols)
            + '<h4>近1日 賣超前15</h4>' + html_table(s1.tail(15).iloc[::-1], cols)
            + '<h4>近5日 買超前15</h4>' + html_table(s5.head(15), cols)
            + '<h4>近5日 賣超前15</h4>' + html_table(s5.tail(15).iloc[::-1], cols)
            + '<h4>近5日 三大法人同買（依合計金額）</h4>' + html_table(all3, cols)
            + '<p style="color:#888;font-size:12px">金額＝每日淨買賣股數×當日收盤價加總（估算）。外資＝外資及陸資＋外資自營商；自營商＝自行買賣＋避險。'
              '已排除 ETF／權證。完整名單（近1/3/5/10/20日）見附件 Excel。</p></div>')
    user, pw = os.environ['GMAIL_USER'], os.environ['GMAIL_APP_PASSWORD']
    to = [x.strip() for x in os.environ.get('MAIL_TO', user).split(',') if x.strip()]
    msg = EmailMessage()
    msg['Subject'] = f'台股三大法人買賣超日報 {dates[-1]}'
    msg['From'], msg['To'] = user, ', '.join(to)
    msg.set_content('請用支援 HTML 的郵件程式開啟；完整資料見附件。')
    msg.add_alternative(body, subtype='html')
    msg.add_attachment(xlsx, maintype='application', subtype='vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                       filename=f'三大法人買賣超_{dates[-1]}.xlsx')
    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as s:
        s.login(user, pw)
        s.send_message(msg)
    print(f'已寄出 {dates[-1]} 日報給 {len(to)} 位收件人')


if __name__ == '__main__':
    main()
