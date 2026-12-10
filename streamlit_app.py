import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Trading Hourly Analyzer", page_icon="📊", layout="wide")
st.title("📊 Trading Hourly Analyzer")
st.caption("Analizador de horarios y resultados · MODO DEMO · Sin conexión a IQ Option ni ejecución de órdenes")
st.warning("Protege tu saldo real. Esta versión solo analiza registros que importes; no genera señales en vivo ni garantiza ganancias.")

REQUIRED = ["timestamp", "asset", "market", "direction", "duration_seconds", "result", "stake", "payout_rate"]
TEMPLATE = "timestamp,asset,market,direction,duration_seconds,result,stake,payout_rate\n"

with st.sidebar:
    st.header("Configuración")
    st.info("Zona horaria de análisis: America/Bogota")
    st.caption("Resultados calculados únicamente con los datos que proporciones.")

uploaded = st.file_uploader("Carga un CSV de operaciones DEMO", type=["csv"])
if uploaded is None:
    st.subheader("Comienza con tus propios datos")
    st.write("Sube un CSV con el historial de operaciones de práctica. No se inventan operaciones ni estadísticas.")
    st.download_button("Descargar plantilla CSV", data=TEMPLATE, file_name="plantilla_operaciones_demo.csv", mime="text/csv")
    st.markdown("""
    **Columnas requeridas**
    - **timestamp**: fecha y hora, por ejemplo 2026-12-10 09:30:00
    - **asset**: por ejemplo EURUSD-OTC
    - **market**: OTC, FOREX o CRYPTO
    - **direction**: CALL o PUT
    - **duration_seconds**: 30, 60, 180 o 300
    - **result**: WIN, LOSS o DRAW
    - **stake**: importe simulado de la operación
    - **payout_rate**: pago neto como proporción de la apuesta; 0.80 equivale a 80%
    """)
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"No se pudo leer el CSV: {exc}")
    st.stop()

missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    st.error("Faltan estas columnas: " + ", ".join(missing))
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
for col in ["stake", "payout_rate", "duration_seconds"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
for col in ["result", "market", "direction"]:
    df[col] = df[col].astype(str).str.upper().str.strip()
df = df.dropna(subset=["timestamp", "stake", "payout_rate", "duration_seconds"])
df = df[df["result"].isin(["WIN", "LOSS", "DRAW"])]
if df.empty:
    st.error("No hay filas válidas. Revisa las fechas, importes y resultados del CSV.")
    st.stop()

df["hour"] = df["timestamp"].dt.hour
df["net_pnl"] = 0.0
wins_mask = df["result"] == "WIN"
losses_mask = df["result"] == "LOSS"
df.loc[wins_mask, "net_pnl"] = df.loc[wins_mask, "stake"] * df.loc[wins_mask, "payout_rate"]
df.loc[losses_mask, "net_pnl"] = -df.loc[losses_mask, "stake"]
wins = int(wins_mask.sum())
losses = int(losses_mask.sum())
decided = wins + losses
win_rate = wins / decided * 100 if decided else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Operaciones válidas", f"{len(df)}")
c2.metric("Acierto (sin empates)", f"{win_rate:.1f}%" if decided else "Sin datos")
c3.metric("Resultado neto simulado", f"{df['net_pnl'].sum():,.2f}")
c4.metric("Activos", f"{df['asset'].nunique()}")

st.subheader("Filtros")
markets = sorted(df["market"].dropna().unique().tolist())
assets = sorted(df["asset"].dropna().unique().tolist())
durations = sorted(df["duration_seconds"].dropna().astype(int).unique().tolist())
f1, f2, f3 = st.columns(3)
selected_markets = f1.multiselect("Mercado", markets, default=markets)
selected_assets = f2.multiselect("Activo", assets, default=assets)
selected_durations = f3.multiselect("Duración (segundos)", durations, default=durations)
view = df[df["market"].isin(selected_markets) & df["asset"].isin(selected_assets) & df["duration_seconds"].isin(selected_durations)]
if view.empty:
    st.info("No hay operaciones para los filtros seleccionados.")
    st.stop()

st.subheader("Rendimiento por hora (hora registrada)")
hourly = view.groupby("hour").agg(
    operations=("result", "size"),
    wins=("result", lambda s: (s == "WIN").sum()),
    decided=("result", lambda s: s.isin(["WIN", "LOSS"]).sum()),
    net_pnl=("net_pnl", "sum")
).reset_index()
hourly["win_rate_pct"] = hourly.apply(lambda r: r["wins"] / r["decided"] * 100 if r["decided"] else 0, axis=1)
fig = px.bar(hourly, x="hour", y="net_pnl", hover_data=["operations", "win_rate_pct"],
             labels={"hour": "Hora (0–23)", "net_pnl": "Resultado neto simulado"},
             title="Resultado neto por hora")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Detalle por hora")
st.dataframe(hourly.rename(columns={"hour":"Hora","operations":"Operaciones","wins":"Ganadoras","net_pnl":"Resultado neto","win_rate_pct":"Acierto (%)"}), use_container_width=True, hide_index=True)
st.subheader("Historial filtrado")
st.dataframe(view.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
st.caption("Un porcentaje histórico no predice resultados futuros. OTC y Forex tradicional son mercados distintos y no deben mezclarse. Usa muestras suficientes y validación fuera de muestra.")
