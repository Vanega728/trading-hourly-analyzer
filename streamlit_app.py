import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
from datetime import datetime, timezone
from PIL import Image

st.set_page_config(page_title="Trading Hourly Analyzer PRO", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1500px}
[data-testid="stMetric"]{background:#111827;padding:14px;border:1px solid #263244;border-radius:12px}
.signal{padding:14px;border-radius:12px;background:#111827;border:1px solid #263244}
.small{color:#94a3b8;font-size:0.85rem}
</style>
""", unsafe_allow_html=True)

st.title("📈 TRADING HOURLY ANALYZER PRO")
st.caption("Terminal de análisis técnico · Forex + Crypto · Datos de mercado · Solo DEMO")
st.warning("MODO DEMO FIJO. Esta aplicación no se conecta a IQ Option, no ejecuta órdenes y no garantiza resultados. No uses sus señales con dinero real.")

BINANCE = "https://api.binance.com/api/v3/klines"
TWELVE = "https://api.twelvedata.com/time_series"

def get_binance(symbol, interval, limit=500):
    r = requests.get(BINANCE, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=12)
    r.raise_for_status()
    raw = r.json()
    cols = ["time","open","high","low","close","volume","close_time","quote_volume","trades","taker_base","taker_quote","ignore"]
    d = pd.DataFrame(raw, columns=cols)
    d["time"] = pd.to_datetime(d["time"], unit="ms", utc=True).dt.tz_convert("America/Bogota")
    for c in ["open","high","low","close","volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[["time","open","high","low","close","volume"]].dropna()

def get_forex(symbol, interval, api_key):
    r = requests.get(TWELVE, params={"symbol":symbol,"interval":interval,"outputsize":500,"timezone":"America/Bogota","apikey":api_key}, timeout=15)
    r.raise_for_status()
    payload = r.json()
    if "values" not in payload:
        raise ValueError(payload.get("message", "Twelve Data no devolvió velas. Comprueba API key y plan."))
    d = pd.DataFrame(payload["values"])
    d["time"] = pd.to_datetime(d["datetime"], errors="coerce")
    for c in ["open","high","low","close"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0) if "volume" in d.columns else pd.Series(0, index=d.index)
    return d[["time","open","high","low","close","volume"]].dropna().sort_values("time").reset_index(drop=True)

def indicators(d):
    x = d.copy()
    x["ema9"] = x["close"].ewm(span=9, adjust=False).mean()
    x["ema21"] = x["close"].ewm(span=21, adjust=False).mean()
    delta = x["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-10)
    x["rsi"] = 100 - (100 / (1 + rs))
    fast = x["close"].ewm(span=12, adjust=False).mean()
    slow = x["close"].ewm(span=26, adjust=False).mean()
    x["macd"] = fast - slow
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()
    return x

def evaluate(x, confirm=None):
    if len(x) < 60:
        return "NO OPERAR", "Datos insuficientes (mínimo 60 velas).", 0
    a = x.iloc[-1]
    prev = x.iloc[-2]
    long_ok = a.ema9 > a.ema21 and a.close > a.ema9 and a.rsi >= 52 and a.rsi <= 68 and a.macd > a.macd_signal and a.macd > prev.macd
    short_ok = a.ema9 < a.ema21 and a.close < a.ema9 and a.rsi <= 48 and a.rsi >= 32 and a.macd < a.macd_signal and a.macd < prev.macd
    if confirm is not None and len(confirm) >= 30:
        c = confirm.iloc[-1]
        long_ok = long_ok and c.ema9 > c.ema21
        short_ok = short_ok and c.ema9 < c.ema21
    if long_ok:
        return "CALL (DEMO)", "Tendencia, RSI y MACD alineados; confirmación superior positiva.", 4
    if short_ok:
        return "PUT (DEMO)", "Tendencia, RSI y MACD alineados; confirmación superior negativa.", 4
    return "NO OPERAR", "Los filtros estrictos no están alineados. Esperar otra oportunidad.", 0

with st.sidebar:
    st.header("⚙️ Configuración")
    market = st.selectbox("Mercado", ["Criptomonedas", "Forex"])
    if market == "Criptomonedas":
        asset = st.selectbox("Activo", ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT"])
        tf = st.selectbox("Temporalidad", ["30 segundos","1 minuto","5 minutos"])
    else:
        asset = st.selectbox("Par Forex", ["EUR/USD","GBP/USD","USD/JPY","EUR/JPY","AUD/USD"])
        tf = st.selectbox("Temporalidad", ["1 minuto","5 minutos"])
    refresh = st.selectbox("Actualización", ["Manual","Cada 30 segundos","Cada 60 segundos"])
    st.divider()
    st.caption("Zona horaria de presentación: Colombia (America/Bogota).")
    st.caption("Los datos OTC de IQ Option no se infieren de fuentes externas.")

if refresh != "Manual":
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=30000 if refresh == "Cada 30 segundos" else 60000, key="market_refresh")
    except Exception:
        st.info("Para actualización automática, instala streamlit-autorefresh (incluido en requirements).")

st.subheader("📡 Mercado")
api_key = st.secrets.get("TWELVE_DATA_API_KEY", "") if market == "Forex" else ""
try:
    if market == "Criptomonedas":
        if tf == "30 segundos":
            raw = get_binance(asset, "1s", 1000)
            raw = raw.set_index("time").resample("30s").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna().reset_index()
        else:
            raw = get_binance(asset, "1m" if tf == "1 minuto" else "5m", 500)
        confirm_raw = get_binance(asset, "5m", 200) if tf != "5 minutos" else None
    else:
        if not api_key:
            st.error("Falta TWELVE_DATA_API_KEY. Configúrala en Streamlit → App settings → Secrets. No pegues la clave en el código ni en GitHub.")
            st.stop()
        interval = "1min" if tf == "1 minuto" else "5min"
        raw = get_forex(asset, interval, api_key)
        confirm_raw = get_forex(asset, "5min", api_key) if tf == "1 minuto" else None
    data = indicators(raw)
    confirm = indicators(confirm_raw) if confirm_raw is not None else None
except Exception as e:
    st.error(f"No se pudieron obtener datos: {e}")
    st.info("Revisa la conexión, el símbolo y los límites del proveedor. No se mostrarán señales sin datos válidos.")
    st.stop()

if len(data) < 60:
    st.error("Historial insuficiente para aplicar los filtros.")
    st.stop()

signal, reason, score = evaluate(data, confirm)
last = data.iloc[-1]
m1,m2,m3,m4 = st.columns(4)
m1.metric("Activo", asset)
m2.metric("Último precio", f"{last.close:,.5f}")
m3.metric("RSI (14)", f"{last.rsi:.1f}")
m4.metric("Estado", signal)

fig = go.Figure()
fig.add_trace(go.Candlestick(x=data.time, open=data.open, high=data.high, low=data.low, close=data.close, name="Precio"))
fig.add_trace(go.Scatter(x=data.time,y=data.ema9,name="EMA 9",line=dict(width=1.5)))
fig.add_trace(go.Scatter(x=data.time,y=data.ema21,name="EMA 21",line=dict(width=1.5)))
fig.update_layout(height=560,template="plotly_dark",xaxis_rangeslider_visible=False,margin=dict(l=10,r=10,t=35,b=10),title=f"{asset} · {tf}")
st.plotly_chart(fig,use_container_width=True)

left,right = st.columns([1,1])
with left:
    st.markdown("### 🧭 Evaluación del motor")
    st.markdown(f'<div class="signal"><h2>{signal}</h2><p>{reason}</p><p class="small">Filtros: EMA 9/21 · RSI 14 · MACD · Confirmación 5m cuando aplica.</p></div>',unsafe_allow_html=True)
    st.metric("MACD", f"{last.macd:.6f}", f"{(last.macd-last.macd_signal):.6f} vs señal")
with right:
    st.markdown("### 📊 Datos de mercado")
    st.write(f"Última vela: {last.time}")
    st.write(f"Velas analizadas: {len(data)}")
    st.write("Fuente: Binance Spot" if market == "Criptomonedas" else "Fuente: Twelve Data")
    st.caption("El estado CALL/PUT es una condición técnica experimental para simulación, no una predicción ni una orden.")

st.divider()
st.subheader("🖼️ Analizador de capturas")
st.write("Carga una captura del gráfico para conservarla y revisarla junto con el contexto del activo. Esta versión muestra la imagen; todavía no ejecuta reconocimiento visual automático de patrones.")
uploaded = st.file_uploader("Subir captura del gráfico (PNG/JPG/JPEG)", type=["png","jpg","jpeg"], key="chart_image")
if uploaded:
    try:
        img = Image.open(uploaded)
        st.image(img, caption=f"Captura cargada: {uploaded.name}", use_container_width=True)
        st.info("La imagen se visualiza para inspección. No se extraen automáticamente precios, indicadores ni señales desde sus píxeles.")
    except Exception:
        st.error("No se pudo abrir la imagen.")

st.divider()
st.subheader("🕒 Rendimiento por horario")
st.write("El análisis horario se habilitará cuando importes un historial suficiente de operaciones demo. No se inventan resultados ni se etiqueta una hora como rentable sin datos.")
history = st.file_uploader("Importar historial de operaciones demo (CSV)", type=["csv"], key="history_csv")
if history:
    try:
        h = pd.read_csv(history)
        if not {"timestamp","result"}.issubset(h.columns):
            st.error("El CSV debe incluir timestamp y result (WIN/LOSS/DRAW).")
        else:
            h["timestamp"] = pd.to_datetime(h["timestamp"], errors="coerce")
            h["hour"] = h.timestamp.dt.hour
            h["result"] = h.result.astype(str).str.upper()
            h = h.dropna(subset=["timestamp"])
            h["win"] = (h.result == "WIN").astype(int)
            summary = h.groupby("hour").agg(operaciones=("result","size"), ganadoras=("win","sum"), acierto_pct=("win","mean")).reset_index()
            summary["acierto_pct"] *= 100
            st.dataframe(summary,use_container_width=True,hide_index=True)
    except Exception as e:
        st.error(f"Error leyendo historial: {e}")

st.caption("Trading Hourly Analyzer PRO · Construido para investigación y simulación. No conecta con IQ Option ni ejecuta operaciones. OTC requiere datos propios de IQ Option; las cotizaciones externas no son equivalentes.");
