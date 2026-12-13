import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
from datetime import datetime, timezone
from PIL import Image

st.set_page_config(page_title="Trading Hourly Analyzer PRO", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1500px}
[data-testid="stMetric"]{background:#111827;padding:13px;border:1px solid #273449;border-radius:12px}
[data-testid="stAlert"]{border-radius:12px}
h1{letter-spacing:-.7px}
.section-note{color:#94a3b8;font-size:.92rem}
.signal-card{padding:18px;border-radius:14px;background:#111827;border:1px solid #334155}
.signal-title{font-size:1.45rem;font-weight:750;margin-bottom:6px}
.pill{display:inline-block;padding:4px 9px;border-radius:20px;background:#1e293b;color:#cbd5e1;font-size:.8rem}
</style>
""", unsafe_allow_html=True)

st.title("📈 Trading Hourly Analyzer PRO")
st.caption("Centro de análisis técnico para Forex y criptomonedas · Entorno de simulación")

st.warning("MODO DEMO: esta herramienta no se conecta a IQ Option, no abre operaciones y no garantiza ganancias. No utilices sus resultados como instrucciones para operar con dinero real.")

BINANCE_BASES = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api-gcp.binance.com",
]
TWELVE_URL = "https://api.twelvedata.com/time_series"
BOGOTA = "America/Bogota"

def request_binance_klines(symbol, interval, limit=500, start_time=None):
    errors = []
    for base in BINANCE_BASES:
        try:
            params = {"symbol": symbol, "interval": interval, "limit": min(limit, 1000)}
            if start_time is not None:
                params["startTime"] = int(start_time)
            response = requests.get(
                f"{base}/api/v3/klines",
                params=params,
                headers={"User-Agent": "TradingHourlyAnalyzer/1.0"},
                timeout=12,
            )
            if response.status_code == 451:
                errors.append(f"{base}: acceso restringido (HTTP 451)")
                continue
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list) or not payload:
                raise ValueError("El proveedor devolvió una respuesta vacía.")
            columns = ["open_ms","open","high","low","close","volume","close_ms","quote_volume","trades","taker_base","taker_quote","ignore"]
            frame = pd.DataFrame(payload, columns=columns)
            frame["time"] = pd.to_datetime(frame["open_ms"], unit="ms", utc=True).dt.tz_convert(BOGOTA)
            for col in ["open","high","low","close","volume"]:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame["close_ms"] = pd.to_numeric(frame["close_ms"], errors="coerce")
            # Excluir la vela que todavía se está formando.
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            frame = frame[frame["close_ms"] < now_ms]
            return frame[["time","open","high","low","close","volume"]].dropna().reset_index(drop=True), base
        except Exception as exc:
            errors.append(f"{base}: {str(exc)[:160]}")
    raise RuntimeError("No se pudo acceder a las fuentes públicas de Binance. " + " | ".join(errors))

def get_crypto(symbol, timeframe):
    if timeframe == "30 segundos":
        # 60 velas de 30 s requieren al menos 1.800 velas de 1 s.
        # Binance limita cada respuesta REST a 1.000 velas, por lo que paginamos.
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        cursor = now_ms - (2200 * 1000)
        chunks = []
        source = None
        for _ in range(4):
            page, source = request_binance_klines(symbol, "1s", 1000, start_time=cursor)
            if page.empty:
                break
            chunks.append(page)
            last_open_ms = int(page["time"].iloc[-1].tz_convert("UTC").timestamp() * 1000)
            next_cursor = last_open_ms + 1000
            if next_cursor <= cursor or len(page) < 1000:
                break
            cursor = next_cursor
            if cursor >= now_ms:
                break
        if not chunks:
            raise ValueError("Binance no devolvió velas de 1 segundo para construir el gráfico de 30 segundos.")
        seconds = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["time"]).sort_values("time")
        seconds = seconds.set_index("time")
        bars = seconds.resample("30s", label="left", closed="left").agg({
            "open":"first","high":"max","low":"min","close":"last","volume":"sum"
        }).dropna().reset_index()
        # Solo conservar intervalos completos y descartar agrupaciones con huecos.
        cutoff = pd.Timestamp.now(tz=BOGOTA).floor("30s")
        bars = bars[bars["time"] < cutoff].reset_index(drop=True)
        return bars, source, "Binance · velas de 1 s paginadas y agrupadas en 30 s"
    interval = "1m" if timeframe == "1 minuto" else "5m"
    bars, source = request_binance_klines(symbol, interval, 500)
    return bars, source, "Binance · mercado Spot"

def get_forex(symbol, interval, api_key):
    response = requests.get(
        TWELVE_URL,
        params={"symbol":symbol,"interval":interval,"outputsize":500,"timezone":BOGOTA,"apikey":api_key},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise ValueError(payload.get("message", "Twelve Data no devolvió velas. Revisa tu clave API y el límite de tu plan."))
    frame = pd.DataFrame(payload["values"])
    frame["time"] = pd.to_datetime(frame["datetime"], errors="coerce")
    for col in ["open","high","low","close"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce").fillna(0) if "volume" in frame.columns else 0
    frame = frame[["time","open","high","low","close","volume"]].dropna().sort_values("time").reset_index(drop=True)
    # Evitar evaluar la última vela, que podría seguir abierta.
    if len(frame) > 1:
        frame = frame.iloc[:-1].reset_index(drop=True)
    return frame

def add_indicators(frame):
    x = frame.copy()
    x["ema9"] = x["close"].ewm(span=9, adjust=False).mean()
    x["ema21"] = x["close"].ewm(span=21, adjust=False).mean()
    delta = x["close"].diff()
    gains = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gains / losses.replace(0, 1e-10)
    x["rsi"] = 100 - (100 / (1 + rs))
    macd_fast = x["close"].ewm(span=12, adjust=False).mean()
    macd_slow = x["close"].ewm(span=26, adjust=False).mean()
    x["macd"] = macd_fast - macd_slow
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()
    return x

def evaluate_signal(frame):
    if len(frame) < 60:
        return "NO OPERAR", "Todavía no hay suficientes velas completas para evaluar con prudencia. Se requieren al menos 60.", "Esperar más datos"
    last = frame.iloc[-1]
    previous = frame.iloc[-2]
    call = (
        last.ema9 > last.ema21 and last.close > last.ema9 and
        52 <= last.rsi <= 68 and last.macd > last.macd_signal and
        last.macd > previous.macd
    )
    put = (
        last.ema9 < last.ema21 and last.close < last.ema9 and
        32 <= last.rsi <= 48 and last.macd < last.macd_signal and
        last.macd < previous.macd
    )
    if call:
        return "POSIBLE CALL · DEMO", "Los filtros EMA, RSI y MACD muestran alineación alcista en la última vela cerrada.", "Configuración técnica detectada"
    if put:
        return "POSIBLE PUT · DEMO", "Los filtros EMA, RSI y MACD muestran alineación bajista en la última vela cerrada.", "Configuración técnica detectada"
    return "NO OPERAR", "Los filtros no están alineados al mismo tiempo. Espera una nueva configuración.", "No hay confirmación suficiente"

with st.sidebar:
    st.header("⚙️ Ajustes del análisis")
    market = st.radio("Tipo de mercado", ["Criptomonedas","Forex"], horizontal=False)
    if market == "Criptomonedas":
        asset = st.selectbox("Activo", ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT"])
        timeframe = st.selectbox("Gráfico", ["30 segundos","1 minuto","5 minutos"])
        st.caption("30 s se construye agrupando velas públicas de 1 segundo. La disponibilidad depende del proveedor.")
    else:
        asset = st.selectbox("Par de divisas", ["EUR/USD","GBP/USD","USD/JPY","EUR/JPY","AUD/USD"])
        timeframe = st.selectbox("Gráfico", ["1 minuto","5 minutos"])
        st.caption("Forex utiliza datos de Twelve Data. La temporalidad de 30 s no está disponible en este conector.")
    refresh = st.selectbox("Actualizar pantalla", ["Manual","Cada 30 segundos","Cada 60 segundos"])
    st.divider()
    st.caption("Zona horaria de presentación: Colombia (UTC−5).")
    st.caption("Los precios externos no son cotizaciones OTC de IQ Option.")

if refresh != "Manual":
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=30000 if refresh == "Cada 30 segundos" else 60000, key="refresh_market")
    except Exception:
        st.info("No se pudo activar la actualización automática. Usa el botón Actualizar.")

api_key = ""
if market == "Forex":
    try:
        api_key = st.secrets.get("TWELVE_DATA_API_KEY", "")
    except Exception:
        api_key = ""
    if not api_key:
        st.info("Para consultar Forex, añade TWELVE_DATA_API_KEY en Streamlit → Manage app → Settings → Secrets. Nunca publiques la clave en GitHub.")

st.subheader("1. Estado del mercado")
if st.button("↻ Actualizar datos", type="primary"):
    st.cache_data.clear()

try:
    if market == "Criptomonedas":
        raw, provider_host, source_label = get_crypto(asset, timeframe)
    else:
        if not api_key:
            st.stop()
        interval = "1min" if timeframe == "1 minuto" else "5min"
        raw = get_forex(asset, interval, api_key)
        provider_host, source_label = "api.twelvedata.com", "Twelve Data · Forex"
    data = add_indicators(raw)
except Exception as exc:
    st.error("No se pudieron cargar los datos del mercado.")
    st.markdown("**Qué significa:** el proveedor rechazó la consulta o no respondió. No es una señal de compra ni de venta.")
    st.code(str(exc))
    st.markdown("**Qué puedes hacer:**")
    st.markdown("- Pulsa **Actualizar datos** una sola vez y espera.")
    st.markdown("- Si el error es HTTP 451, el proveedor está restringiendo el acceso desde la ubicación o red del servidor.")
    st.markdown("- Si estás consultando Forex, verifica la clave de Twelve Data y sus límites.")
    st.markdown("- No introduzcas credenciales de IQ Option; esta aplicación no las necesita.")
    st.stop()

if len(data) < 60:
    st.warning(f"Se recibieron {len(data)} velas completas. Necesitamos al menos 60 para evaluar los filtros. Por ahora: NO OPERAR.")
    st.stop()

signal, explanation, status = evaluate_signal(data)
last = data.iloc[-1]
col1,col2,col3,col4 = st.columns(4)
col1.metric("Instrumento", asset)
col2.metric("Último cierre", f"{last.close:,.5f}")
col3.metric("RSI (14)", f"{last.rsi:.1f}")
col4.metric("Resultado del filtro", "NO OPERAR" if signal == "NO OPERAR" else "SETUP DEMO")

st.caption(f"Fuente: {source_label} · Host: {provider_host} · Última vela cerrada: {last.time}")
st.markdown("### 2. Gráfico de precios")
st.caption("Velas japonesas: cada vela resume apertura, máximo, mínimo y cierre del intervalo seleccionado.")
chart = go.Figure()
chart.add_trace(go.Candlestick(x=data.time,open=data.open,high=data.high,low=data.low,close=data.close,name="Precio"))
chart.add_trace(go.Scatter(x=data.time,y=data.ema9,name="Media EMA 9",line=dict(width=1.5)))
chart.add_trace(go.Scatter(x=data.time,y=data.ema21,name="Media EMA 21",line=dict(width=1.5)))
chart.update_layout(height=540,template="plotly_dark",xaxis_rangeslider_visible=False,margin=dict(l=8,r=8,t=25,b=8),legend=dict(orientation="h",y=1.02),xaxis_title="Hora de Colombia",yaxis_title="Precio")
st.plotly_chart(chart,use_container_width=True)

st.markdown("### 3. Señal de entrada para simulación")
st.caption("La señal se calcula únicamente con velas cerradas. No se envía ninguna orden a IQ Option.")
if signal == "NO OPERAR":
    st.markdown(f'<div class="signal-card"><div class="signal-title">⏸️ NO ENTRAR</div><p>{explanation}</p><span class="pill">Acción: ESPERAR</span></div>',unsafe_allow_html=True)
    st.info("No hay una entrada demo válida ahora. Espera a que cierre una nueva vela y vuelve a analizar. No fuerces una operación.")
else:
    direction = "CALL ↑ (ALCISTA)" if "CALL" in signal else "PUT ↓ (BAJISTA)"
    next_bar = last.time + (pd.Timedelta(seconds=30) if timeframe == "30 segundos" else pd.Timedelta(minutes=1) if timeframe == "1 minuto" else pd.Timedelta(minutes=5))
    expiry_label = "30 segundos" if timeframe == "30 segundos" else "1 minuto" if timeframe == "1 minuto" else "5 minutos"
    st.markdown(f'<div class="signal-card"><div class="signal-title">🧪 ENTRADA DEMO: {direction}</div><p>{explanation}</p><span class="pill">Configuración técnica detectada</span></div>',unsafe_allow_html=True)
    st.success(f"Plan de simulación: observar la apertura de la siguiente vela ({next_bar.strftime('%H:%M:%S')} hora Colombia). Dirección detectada: {direction}. Duración de prueba: {expiry_label}.")
    st.warning("No copies esta señal a una cuenta real. Los precios del proveedor externo pueden diferir de IQ Option y la señal puede fallar; primero registra el resultado en demo.")
st.caption("La etiqueta CALL/PUT describe una condición técnica pasada, no garantiza el movimiento siguiente. No se calcula una probabilidad de éxito sin validación estadística independiente.")

with st.expander("¿Qué significan los indicadores?"):
    st.markdown("""
    - **EMA 9:** media móvil exponencial rápida; reacciona antes a los cambios recientes.
    - **EMA 21:** media móvil exponencial más lenta; ayuda a contextualizar la tendencia.
    - **RSI 14:** indicador de fuerza relativa, con escala de 0 a 100.
    - **MACD:** compara medias móviles para estudiar dirección y cambio de impulso.
    - **NO OPERAR:** los filtros no coinciden o no hay datos suficientes. Es un resultado válido y frecuente.
    """)
with st.expander("Ver valores técnicos"):
    st.dataframe(data[["time","close","ema9","ema21","rsi","macd","macd_signal"]].tail(20).sort_values("time",ascending=False),use_container_width=True,hide_index=True)

st.divider()
st.markdown("### 4. Analizar una captura de pantalla")
st.caption("Puedes adjuntar una captura de IQ Option para verla dentro del panel. Esta versión solo la muestra: todavía no interpreta automáticamente los píxeles ni extrae indicadores de la imagen.")
image_file = st.file_uploader("Seleccionar imagen PNG o JPG",type=["png","jpg","jpeg"],key="market_screenshot")
if image_file:
    try:
        picture = Image.open(image_file)
        st.image(picture,caption="Captura cargada para revisión visual",use_container_width=True)
    except Exception:
        st.error("No se pudo abrir la imagen. Prueba con PNG o JPG.")

st.divider()
st.markdown("### 5. Estadísticas por horario")
st.caption("Importa un historial de operaciones de práctica para estudiar en qué horas obtuviste mejores resultados. No asumimos que una hora será rentable en el futuro.")
csv_file = st.file_uploader("Historial demo en CSV (columnas: timestamp, result)",type=["csv"],key="demo_history")
if csv_file:
    try:
        history = pd.read_csv(csv_file)
        if not {"timestamp","result"}.issubset(history.columns):
            st.error("El archivo debe contener las columnas timestamp y result (WIN, LOSS o DRAW).")
        else:
            history["timestamp"] = pd.to_datetime(history["timestamp"],errors="coerce")
            history["result"] = history["result"].astype(str).str.upper().str.strip()
            history = history.dropna(subset=["timestamp"])
            history["hora"] = history["timestamp"].dt.hour
            history = history[history["result"].isin(["WIN","LOSS","DRAW"])]
            summary = history.groupby("hora").agg(
                operaciones=("result","size"),
                ganadoras=("result",lambda s:(s=="WIN").sum()),
                perdedoras=("result",lambda s:(s=="LOSS").sum()),
                empates=("result",lambda s:(s=="DRAW").sum())
            ).reset_index()
            summary["acierto_pct"] = np.where((summary.ganadoras+summary.perdedoras)>0,summary.ganadoras/(summary.ganadoras+summary.perdedoras)*100,np.nan)
            st.dataframe(summary,use_container_width=True,hide_index=True)
    except Exception as exc:
        st.error(f"No se pudo leer el historial: {exc}")

st.divider()
st.markdown("### Límites importantes")
st.markdown("""
- No hay conexión ni ejecución de órdenes en IQ Option.
- Forex y Crypto provienen de proveedores externos; sus precios pueden diferir de IQ Option, especialmente en activos OTC.
- Los datos pueden tener retrasos, interrupciones o restricciones geográficas.
- Las señales son reglas técnicas experimentales, no recomendaciones financieras ni porcentajes de acierto.
- Antes de considerar cualquier uso fuera de demo, se requiere backtesting, pruebas fuera de muestra y evaluación de costes y latencia.
""")
st.caption("Trading Hourly Analyzer PRO · Investigación y simulación únicamente.")
