import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, jsonify, request, Response

app = Flask(__name__)

# ------------------------------------------------------------------ CONFIG
TF = {"5s": 5, "15s": 15, "30s": 30, "1m": 60, "3m": 180, "5m": 300}

CRYPTO = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "LTCUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "TRXUSDT"
]

FOREX = {
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X",
    "AUD/USD": "AUDUSD=X", "USD/CAD": "CAD=X", "USD/CHF": "CHF=X",
    "NZD/USD": "NZDUSD=X", "EUR/GBP": "EURGBP=X", "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X", "AUD/JPY": "AUDJPY=X", "NZD/JPY": "NZDJPY=X",
    "CAD/JPY": "CADJPY=X", "CHF/JPY": "CHFJPY=X", "EUR/AUD": "EURAUD=X",
    "EUR/CAD": "EURCAD=X", "GBP/AUD": "GBPAUD=X", "AUD/CAD": "AUDCAD=X",
    "Gold (XAU)": "GC=F", "Silver (XAG)": "SI=F",
}

HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
MIN_CANDLES = 30
POOL = ThreadPoolExecutor(max_workers=12)


# ---------------------------------------------------------------- INDICATORS
def ema(vals, p):
    k = 2 / (p + 1)
    out = [vals[0]]
    for v in vals[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def rsi(closes, p=14):
    if len(closes) <= p:
        return 50.0
    gains = losses = 0.0
    for i in range(1, p + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0)
        losses += max(-d, 0)
    ag, al = gains / p, losses / p
    for i in range(p + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (p - 1) + max(d, 0)) / p
        al = (al * (p - 1) + max(-d, 0)) / p
    if al == 0:
        return 100.0
    return 100 - 100 / (1 + ag / al)


def macd(closes):
    e12, e26 = ema(closes, 12), ema(closes, 26)
    line = [a - b for a, b in zip(e12, e26)]
    sig = ema(line, 9)
    hist = [a - b for a, b in zip(line, sig)]
    return line, sig, hist


def bollinger(closes, p=20, dev=2):
    w = closes[-p:]
    m = sum(w) / p
    sd = (sum((x - m) ** 2 for x in w) / p) ** 0.5
    return m - dev * sd, m, m + dev * sd


def stochastic(cs, p=14):
    ks = []
    for i in range(p - 1, len(cs)):
        w = cs[i - p + 1:i + 1]
        hi, lo = max(x["h"] for x in w), min(x["l"] for x in w)
        ks.append(50.0 if hi == lo else (cs[i]["c"] - lo) / (hi - lo) * 100)
    k = ks[-1]
    d = sum(ks[-3:]) / len(ks[-3:])
    return k, d


def candle_pattern(cs):
    c, p = cs[-1], cs[-2]
    body = abs(c["c"] - c["o"])
    rng = (c["h"] - c["l"]) or 1e-12
    upper = c["h"] - max(c["c"], c["o"])
    lower = min(c["c"], c["o"]) - c["l"]
    bull, bear = c["c"] > c["o"], c["c"] < c["o"]
    p_bull, p_bear = p["c"] > p["o"], p["c"] < p["o"]

    if bull and p_bear and c["c"] >= p["o"] and c["o"] <= p["c"]:
        return 1.5, "Bullish Engulfing"
    if bear and p_bull and c["c"] <= p["o"] and c["o"] >= p["c"]:
        return -1.5, "Bearish Engulfing"
    if lower > 2 * body and upper < body * 0.8 + rng * 0.1 and body / rng < 0.4:
        return 1.0, "Hammer / Pin Bar (Bull)"
    if upper > 2 * body and lower < body * 0.8 + rng * 0.1 and body / rng < 0.4:
        return -1.0, "Shooting Star (Bear)"
    if body / rng < 0.1:
        return 0.0, "Doji (Indecision)"
    return (0.5, "Bullish Candle") if bull else (-0.5, "Bearish Candle")


# ---------------------------------------------------------------- SIGNAL ENGINE
def analyze(candles, secs):
    live_c = candles[-1]
    cs = candles[:-1]
    closes = [c["c"] for c in cs] + [live_c["c"]]
    reasons, score = [], 0.0

    e9, e21, e50 = ema(closes, 9)[-1], ema(closes, 21)[-1], ema(closes, 50)[-1]
    if e9 > e21:
        score += 1.0; reasons.append(["EMA 9 > EMA 21 (Short-Term Bullish)", 1.0])
    else:
        score -= 1.0; reasons.append(["EMA 9 < EMA 21 (Short-Term Bearish)", -1.0])

    if live_c["c"] > e50:
        score += 0.5; reasons.append(["Price Above EMA 50 (Macro Uptrend)", 0.5])
    else:
        score -= 0.5; reasons.append(["Price Below EMA 50 (Macro Downtrend)", -0.5])

    r = rsi(closes)
    if r < 30:
        score += 2.0; reasons.append([f"RSI ({r:.1f}) Oversold Reversal Zone", 2.0])
    elif r < 40:
        score += 1.0; reasons.append([f"RSI ({r:.1f}) Bullish Recovery Zone", 1.0])
    elif r > 70:
        score -= 2.0; reasons.append([f"RSI ({r:.1f}) Overbought Reversal Zone", -2.0])
    elif r > 60:
        score -= 1.0; reasons.append([f"RSI ({r:.1f}) Bearish Exhaustion Zone", -1.0])
    else:
        reasons.append([f"RSI ({r:.1f}) Neutral Range", 0.0])

    _, _, hist = macd(closes)
    if hist[-1] > 0 and hist[-1] > hist[-2]:
        score += 1.0; reasons.append(["MACD Histogram Positive & Expanding", 1.0])
    elif hist[-1] < 0 and hist[-1] < hist[-2]:
        score -= 1.0; reasons.append(["MACD Histogram Negative & Expanding", -1.0])
    else:
        reasons.append(["MACD Momentum Consolidating", 0.0])

    lo, mid, hi = bollinger(closes)
    if live_c["c"] <= lo:
        score += 1.0; reasons.append(["Price Touching Lower Bollinger Band", 1.0])
    elif live_c["c"] >= hi:
        score -= 1.0; reasons.append(["Price Touching Upper Bollinger Band", -1.0])
    else:
        reasons.append(["Price Within Bollinger Channel", 0.0])

    k, d = stochastic(cs + [live_c])
    if k < 20 and k > d:
        score += 1.0; reasons.append([f"Stochastic ({k:.0f}) Oversold Bull Cross", 1.0])
    elif k > 80 and k < d:
        score -= 1.0; reasons.append([f"Stochastic ({k:.0f}) Overbought Bear Cross", -1.0])
    else:
        reasons.append([f"Stochastic ({k:.0f}) Neutral", 0.0])

    ps, pname = candle_pattern(cs)
    score += ps
    reasons.append([f"Pattern: {pname}", ps])

    live_diff = live_c["c"] - live_c["o"]
    if live_diff > 0:
        score += 0.5; reasons.append(["Active Candle Buying Pressure", 0.5])
    elif live_diff < 0:
        score -= 0.5; reasons.append(["Active Candle Selling Pressure", -0.5])

    elapsed = time.time() % secs
    is_late = elapsed > (secs * 0.65)

    if is_late:
        sig = "WAIT"
        reasons.append(["Entry Window Closed (Waiting for Next Candle)", 0.0])
    elif score >= 2.2:
        sig = "BUY"
    elif score <= -2.2:
        sig = "SELL"
    else:
        sig = "WAIT"

    strength = 0 if sig == "WAIT" else min(100, int(abs(score) / 6.5 * 100))
    prev_close = cs[-1]["c"]
    chg_pct = ((live_c["c"] - prev_close) / prev_close * 100) if prev_close else 0.0

    return {
        "signal": sig,
        "score": round(score, 2),
        "strength": strength,
        "reasons": reasons,
        "rsi": round(r, 1),
        "chg_pct": round(chg_pct, 3),
        "history": closes[-30:],
        "candle_id": int(time.time() // secs),
    }


# ------------------------------------------------------------------ DATA FEEDS
def http_json(url):
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache"
    })
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())


def binance_klines(symbol, interval, limit):
    err = None
    for h in HOSTS:
        try:
            raw = http_json(f"{h}/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}")
            return [{"t": k[0], "o": float(k[1]), "h": float(k[2]),
                     "l": float(k[3]), "c": float(k[4]), "v": float(k[5])} for k in raw]
        except Exception as e:
            err = e
    raise RuntimeError(f"Binance: {err}")


def yahoo_1m(ticker):
    ts = int(time.time() * 1000)
    d = http_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1m&range=1d&_={ts}")
    res = d["chart"]["result"][0]
    meta = res.get("meta", {})
    live_price = meta.get("regularMarketPrice")
    q = res["indicators"]["quote"][0]
    out = []
    for i, t in enumerate(res["timestamp"]):
        o, h, l, c = q["open"][i], q["high"][i], q["low"][i], q["close"][i]
        if None in (o, h, l, c):
            continue
        out.append({"t": t * 1000, "o": o, "h": h, "l": l, "c": c, "v": 0.0})

    if out and live_price is not None:
        now_ms = int(time.time() * 1000)
        cur_bucket = (now_ms // 60000) * 60000
        if out[-1]["t"] == cur_bucket:
            out[-1]["c"] = live_price
            out[-1]["h"] = max(out[-1]["h"], live_price)
            out[-1]["l"] = min(out[-1]["l"], live_price)
        else:
            out.append({"t": cur_bucket, "o": out[-1]["c"], "h": live_price,
                        "l": live_price, "c": live_price, "v": 0.0})
    return out


def aggregate(candles, secs):
    buckets, order = {}, []
    for c in candles:
        k = (c["t"] // 1000) // secs
        if k not in buckets:
            buckets[k] = {"t": k * secs * 1000, "o": c["o"], "h": c["h"], "l": c["l"], "c": c["c"], "v": c["v"]}
            order.append(k)
        else:
            b = buckets[k]
            b["h"], b["l"], b["c"], b["v"] = max(b["h"], c["h"]), min(b["l"], c["l"]), c["c"], b["v"] + c["v"]
    return [buckets[k] for k in order]


def get_signal(market, name, secs):
    try:
        if market == "crypto":
            if secs < 60:
                cs = aggregate(binance_klines(name, "1s", 1000), secs)
            else:
                cs = binance_klines(name, {60: "1m", 180: "3m", 300: "5m"}[secs], 100)
        else:
            if secs < 60:
                return {"symbol": name, "error": "Crypto Only"}
            cs = aggregate(yahoo_1m(FOREX[name]), secs) if secs > 60 else yahoo_1m(FOREX[name])
        if len(cs) < MIN_CANDLES:
            return {"symbol": name, "error": f"Insufficient Data ({len(cs)})"}
        r = analyze(cs, secs)
        r["symbol"] = name
        r["price"] = cs[-1]["c"]
        return r
    except Exception as e:
        return {"symbol": name, "error": str(e)[:40]}


# ------------------------------------------------------------------ ROUTES
@app.route("/api/signals")
def api_signals():
    market = request.args.get("market", "crypto")
    tf = request.args.get("tf", "1m")
    secs = TF.get(tf, 60)
    names = CRYPTO if market == "crypto" else list(FOREX.keys())
    results = list(POOL.map(lambda n: get_signal(market, n, secs), names))
    results.sort(key=lambda x: (
        0 if x.get("signal") in ("BUY", "SELL") else 1,
        -(x.get("strength", -1))
    ))
    return jsonify({
        "server_time": time.time(),
        "secs": secs,
        "data": results
    })


@app.route("/manifest.json")
def manifest():
    return jsonify({
        "name": "Hunter Signal Pro",
        "short_name": "HunterSignal",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0b0e14",
        "theme_color": "#0b0e14",
        "icons": [{
            "src": "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><rect width='100' height='100' rx='22' fill='%232962ff'/><text x='50' y='68' font-size='55' text-anchor='middle' fill='white' font-family='Arial' font-weight='bold'>H</text></svg>",
            "sizes": "192x192",
            "type": "image/svg+xml"
        }]
    })


@app.route("/")
def index():
    return Response(HTML_UI, mimetype="text/html")


# ------------------------------------------------------------------ MOBILE PWA UI
HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<meta name="theme-color" content="#0b0e14">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="manifest" href="/manifest.json">
<title>Hunter Signal Pro</title>
<style>
  :root {
    --bg: #0b0e14; --card: #131722; --elev: #1e222d; --border: #2a2e39;
    --txt: #e6edf3; --muted: #787b86; --blue: #2962ff;
    --bull: #089981; --bull-bg: rgba(8,153,129,0.16);
    --bear: #f23645; --bear-bg: rgba(242,54,69,0.16);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }
  body { background: var(--bg); color: var(--txt); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; padding-bottom: 30px; }

  /* Header */
  .header { position: sticky; top: 0; z-index: 50; background: rgba(19,23,34,0.95); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); padding: 12px 14px; }
  .top-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .brand { font-size: 16px; font-weight: 800; letter-spacing: 0.5px; display: flex; align-items: center; gap: 8px; }
  .live-badge { font-size: 10px; background: var(--bull-bg); color: var(--bull); padding: 2px 7px; border-radius: 12px; font-weight: 700; }
  .sound-btn { background: var(--elev); border: 1px solid var(--border); color: var(--txt); padding: 5px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; }

  /* Tabs */
  .tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 8px; }
  .tab-btn { background: var(--elev); border: 1px solid var(--border); color: var(--muted); padding: 8px; border-radius: 8px; font-weight: 700; font-size: 12px; }
  .tab-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }

  .tf-row { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 2px; }
  .tf-btn { flex: 1; background: var(--elev); border: 1px solid var(--border); color: var(--muted); padding: 6px 0; border-radius: 7px; font-weight: 700; font-size: 12px; }
  .tf-btn.active { background: #26324d; color: #fff; border-color: var(--blue); }

  /* KPI Grid */
  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; padding: 12px 14px 6px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px; text-align: center; }
  .kpi-lbl { font-size: 10px; color: var(--muted); font-weight: 700; text-transform: uppercase; }
  .kpi-val { font-size: 17px; font-weight: 800; margin-top: 3px; }

  /* Timer Bar */
  .timer-wrap { margin: 6px 14px 12px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .timer-txt { display: flex; justify-content: space-between; font-size: 11px; font-weight: 700; margin-bottom: 6px; font-family: monospace; }
  .prog-track { height: 5px; background: var(--elev); border-radius: 4px; overflow: hidden; }
  .prog-fill { height: 100%; width: 0%; background: var(--bull); transition: width 0.25s linear, background 0.3s; }

  /* Signal Cards List */
  .list { padding: 0 14px; display: flex; flex-direction: column; gap: 8px; }
  .sig-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; display: flex; justify-content: space-between; align-items: center; transition: transform 0.1s; }
  .sig-card:active { transform: scale(0.98); }
  .sig-card.buy { border-left: 4px solid var(--bull); background: linear-gradient(90deg, rgba(8,153,129,0.12) 0%, var(--card) 60%); }
  .sig-card.sell { border-left: 4px solid var(--bear); background: linear-gradient(90deg, rgba(242,54,69,0.12) 0%, var(--card) 60%); }

  .sym-name { font-size: 15px; font-weight: 800; }
  .sym-price { font-size: 12px; color: var(--muted); font-family: monospace; margin-top: 3px; }
  .badge { padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 800; text-align: center; min-width: 105px; }
  .badge.buy { background: var(--bull-bg); color: var(--bull); border: 1px solid rgba(8,153,129,0.4); }
  .badge.sell { background: var(--bear-bg); color: var(--bear); border: 1px solid rgba(242,54,69,0.4); }
  .badge.wait { background: var(--elev); color: var(--muted); }
  .conf { font-size: 10px; color: var(--muted); text-align: center; margin-top: 4px; font-weight: 700; }

  /* Bottom Sheet Modal */
  .modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.75); z-index: 100; align-items: flex-end; }
  .modal.open { display: flex; }
  .sheet { background: var(--card); width: 100%; max-height: 82vh; border-radius: 20px 20px 0 0; border-top: 1px solid var(--border); padding: 16px; overflow-y: auto; }
  .sheet-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
  .close-btn { background: var(--elev); border: none; color: var(--txt); padding: 6px 12px; border-radius: 8px; font-weight: 700; }
  canvas { width: 100%; height: 120px; background: #0e121a; border-radius: 10px; margin-bottom: 12px; }
  .reason-item { font-size: 12px; padding: 7px 10px; border-radius: 6px; background: var(--elev); margin-bottom: 5px; display: flex; justify-content: space-between; font-family: monospace; }
  .pos { color: var(--bull); } .neg { color: var(--bear); } .neu { color: var(--muted); }
</style>
</head>
<body>

<div class="header">
  <div class="top-row">
    <div class="brand">◈ HUNTER SIGNAL <span class="live-badge">● LIVE</span></div>
    <button class="sound-btn" id="soundBtn" onclick="toggleSound()">🔔 Sound ON</button>
  </div>
  <div class="tabs">
    <button class="tab-btn active" id="mk-crypto" onclick="setMarket('crypto')">CRYPTO LIVE</button>
    <button class="tab-btn" id="mk-forex" onclick="setMarket('forex')">FOREX & METALS</button>
  </div>
  <div class="tf-row" id="tfRow">
    <button class="tf-btn" onclick="setTf('5s')">5S</button>
    <button class="tf-btn" onclick="setTf('15s')">15S</button>
    <button class="tf-btn" onclick="setTf('30s')">30S</button>
    <button class="tf-btn active" onclick="setTf('1m')">1M</button>
    <button class="tf-btn" onclick="setTf('3m')">3M</button>
    <button class="tf-btn" onclick="setTf('5m')">5M</button>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="kpi-lbl">BUY SIGNALS</div><div class="kpi-val pos" id="kpiBuy">0</div></div>
  <div class="kpi"><div class="kpi-lbl">SELL SIGNALS</div><div class="kpi-val neg" id="kpiSell">0</div></div>
  <div class="kpi"><div class="kpi-lbl">SENTIMENT</div><div class="kpi-val" id="kpiBias">NEUTRAL</div></div>
</div>

<div class="timer-wrap">
  <div class="timer-txt">
    <span id="timerStatus">ENTRY OPEN</span>
    <span id="timerClock">NEXT CANDLE: 00:00</span>
  </div>
  <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
</div>

<div class="list" id="signalList">
  <div style="text-align:center;color:var(--muted);padding:30px;">Scanning Live Markets...</div>
</div>

<!-- Detail Modal -->
<div class="modal" id="detailModal" onclick="if(event.target===this)closeModal()">
  <div class="sheet">
    <div class="sheet-hdr">
      <h3 id="modalTitle">ASSET</h3>
      <button class="close-btn" onclick="closeModal()">✕ Close</button>
    </div>
    <canvas id="sparkCanvas"></canvas>
    <div id="reasonsBox"></div>
  </div>
</div>

<script>
let market = 'crypto', tf = '1m', secs = 60, soundOn = true;
let latestData = [], prevSigs = {}, selectedSym = null;
const TF_MAP = {'5s':5, '15s':15, '30s':30, '1m':60, '3m':180, '5m':300};

function beep() {
  if (!soundOn) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    osc.type = 'sine'; osc.frequency.value = 880;
    osc.connect(ctx.destination); osc.start();
    setTimeout(() => osc.stop(), 140);
  } catch(e) {}
}

function toggleSound() {
  soundOn = !soundOn;
  document.getElementById('soundBtn').innerText = soundOn ? '🔔 Sound ON' : '🔕 Muted';
}

function setMarket(m) {
  market = m;
  document.getElementById('mk-crypto').classList.toggle('active', m === 'crypto');
  document.getElementById('mk-forex').classList.toggle('active', m === 'forex');
  if (m === 'forex' && secs < 60) setTf('1m');
  else fetchSignals();
}

function setTf(t) {
  if (market === 'forex' && TF_MAP[t] < 60) {
    alert('Forex supports 1M, 3M, and 5M timeframes only.');
    return;
  }
  tf = t; secs = TF_MAP[t];
  document.querySelectorAll('.tf-btn').forEach(b => b.classList.toggle('active', b.innerText.toLowerCase() === t));
  fetchSignals();
}

async function fetchSignals() {
  try {
    const res = await fetch(`/api/signals?market=${market}&tf=${tf}`);
    const json = await res.json();
    latestData = json.data || [];
    renderList();
    if (selectedSym) renderModal(selectedSym);
  } catch (e) {}
}

function renderList() {
  let buys = 0, sells = 0, html = '';
  latestData.forEach(item => {
    if (item.error) {
      html += `<div class="sig-card"><div><div class="sym-name">${item.symbol}</div><div class="sym-price">${item.error}</div></div><div class="badge wait">OFFLINE</div></div>`;
      return;
    }
    const sig = item.signal;
    if (sig === 'BUY') buys++;
    if (sig === 'SELL') sells++;

    const sigKey = `${sig}_${item.candle_id}`;
    if ((sig === 'BUY' || sig === 'SELL') && prevSigs[item.symbol] !== sigKey) {
      beep();
    }
    prevSigs[item.symbol] = sigKey;

    const cls = sig.toLowerCase();
    const label = sig === 'BUY' ? (item.strength >= 60 ? '▲ STRONG BUY' : '▲ BUY') :
                  sig === 'SELL' ? (item.strength >= 60 ? '▼ STRONG SELL' : '▼ SELL') : '● WAIT';
    const priceFmt = item.price < 100 ? item.price.toFixed(5) : item.price.toFixed(2);
    const chgSign = item.chg_pct >= 0 ? '+' : '';
    const chgCol = item.chg_pct >= 0 ? 'var(--bull)' : 'var(--bear)';

    html += `
      <div class="sig-card ${cls}" onclick="openModal('${item.symbol}')">
        <div>
          <div class="sym-name">${item.symbol}</div>
          <div class="sym-price">${priceFmt} <span style="color:${chgCol};margin-left:6px;">${chgSign}${item.chg_pct.toFixed(2)}%</span></div>
        </div>
        <div>
          <div class="badge ${cls}">${label}</div>
          <div class="conf">${sig !== 'WAIT' ? 'CONFIDENCE: ' + item.strength + '%' : 'RSI: ' + item.rsi}</div>
        </div>
      </div>`;
  });

  document.getElementById('signalList').innerHTML = html;
  document.getElementById('kpiBuy').innerText = buys;
  document.getElementById('kpiSell').innerText = sells;
  const biasEl = document.getElementById('kpiBias');
  if (buys > sells) { biasEl.innerText = 'BULLISH'; biasEl.style.color = 'var(--bull)'; }
  else if (sells > buys) { biasEl.innerText = 'BEARISH'; biasEl.style.color = 'var(--bear)'; }
  else { biasEl.innerText = 'NEUTRAL'; biasEl.style.color = 'var(--txt)'; }
}

function openModal(sym) {
  selectedSym = sym;
  document.getElementById('detailModal').classList.add('open');
  renderModal(sym);
}
function closeModal() {
  selectedSym = null;
  document.getElementById('detailModal').classList.remove('open');
}

function renderModal(sym) {
  const item = latestData.find(x => x.symbol === sym);
  if (!item || item.error) return;
  document.getElementById('modalTitle').innerText = `${sym} [${tf.toUpperCase()}] • ${item.signal} (${item.score > 0 ? '+' : ''}${item.score})`;

  const box = document.getElementById('reasonsBox');
  box.innerHTML = item.reasons.map(r => {
    const cls = r[1] > 0 ? 'pos' : r[1] < 0 ? 'neg' : 'neu';
    return `<div class="reason-item"><span>${r[0]}</span><span class="${cls}">${r[1] > 0 ? '+' : ''}${r[1].toFixed(1)}</span></div>`;
  }).join('');

  // Draw Sparkline
  const canvas = document.getElementById('sparkCanvas');
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.offsetWidth * 2;
  const h = canvas.height = 240;
  ctx.clearRect(0, 0, w, h);
  const pts = item.history || [];
  if (pts.length < 2) return;
  const mn = Math.min(...pts), mx = Math.max(...pts), span = (mx - mn) || 1e-9;
  ctx.strokeStyle = item.signal === 'BUY' ? '#089981' : item.signal === 'SELL' ? '#f23645' : '#2962ff';
  ctx.lineWidth = 4;
  ctx.beginPath();
  pts.forEach((v, i) => {
    const x = 20 + (w - 40) * (i / (pts.length - 1));
    const y = (h - 24) - ((v - mn) / span) * (h - 48);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

setInterval(() => {
  const now = Date.now() / 1000;
  const elapsed = now % secs;
  const left = Math.floor(secs - elapsed);
  const m = String(Math.floor(left / 60)).padStart(2, '0');
  const s = String(left % 60).padStart(2, '0');
  const pct = (elapsed / secs) * 100;

  document.getElementById('timerClock').innerText = `NEXT CANDLE: ${m}:${s}`;
  const st = document.getElementById('timerStatus');
  const fill = document.getElementById('progFill');
  fill.style.width = pct + '%';

  if (pct <= 50) { st.innerText = '● ENTRY WINDOW OPEN'; st.style.color = 'var(--bull)'; fill.style.background = 'var(--bull)'; }
  else if (pct <= 65) { st.innerText = '● CLOSING SOON'; st.style.color = '#f59e0b'; fill.style.background = '#f59e0b'; }
  else { st.innerText = '● ENTRY CLOSED (WAIT)'; st.style.color = 'var(--bear)'; fill.style.background = 'var(--bear)'; }
}, 250);

fetchSignals();
setInterval(() => fetchSignals(), market === 'crypto' ? 2000 : 3500);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)