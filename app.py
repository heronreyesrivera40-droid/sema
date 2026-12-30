import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import yfinance as yf
from datetime import datetime, timedelta

st.set_page_config(page_title="Gamma Real QQQ Hoy + 3D", layout="wide", page_icon="📊")

st.markdown("""
<style>
  .stApp { background-color: #0a0a0a; color: #e0e0e0; }
  h1, h2, h3 { color: #00ffaa; }
  .metric-card { background: #1a1a1a; padding: 14px; border-radius: 8px; border: 1px solid #333; text-align: center; }
  .metric-title { color: #888; font-size: 12px; }
  .metric-value { font-size: 20px; font-weight: bold; color: #ffaa00; }
</style>
""", unsafe_allow_html=True)

pio.templates.default = "plotly_dark"
st.markdown("<h1>📊 Gamma Real QQQ (Vencimiento HOY) + 3D</h1>", unsafe_allow_html=True)

if st.button("🔄 Actualizar datos", type="primary"):
    st.cache_data.clear()
    st.rerun()

# ===== 1. INTENTO DE CADENA DE OPCIONES DE HOY (con fallback) =====
qqq = yf.Ticker("QQQ")
spot = float(qqq.fast_info['last_price'])

hoy = datetime.now()
fechas_intento = [
    hoy.strftime("%Y-%m-%d"),
    (hoy - timedelta(days=1)).strftime("%Y-%m-%d"),
    (hoy - timedelta(days=3)).strftime("%Y-%m-%d"),
    (hoy + timedelta(days=1)).strftime("%Y-%m-%d"),
]

exp_usada = None
chain = None

for fecha in fechas_intento:
    try:
        c = qqq.option_chain(fecha)
        if c.calls is not None and not c.calls.empty:
            chain = c
            exp_usada = fecha
            break
    except Exception:
        continue

if chain is None:
    try:
        exps = qqq.options
        if exps:
            exp_usada = exps[0]
            chain = qqq.option_chain(exp_usada)
    except Exception:
        pass

# ===== 2. SI NO HAY OPCIONES, MOSTRAR SOLO PRECIO/VOLATILIDAD =====
if chain is None or chain.calls.empty:
    st.warning("No se pudo obtener la cadena de opciones de Yahoo en este momento. Mostrando análisis de precio/volumen de hoy.")
    df = yf.download("NQ=F", period="5d", interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    if df.empty:
        st.error("Tampoco se pudieron cargar datos de precio.")
        st.stop()
    spot_nq = float(df['Close'].iloc[-1])
    st.metric("Spot NQ", f"{spot_nq:.2f}")
    fig = go.Figure(data=[go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'])])
    fig.update_layout(template="plotly_dark", height=500, paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a')
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.stop()

# ===== 3. CÁLCULO DE NIVELES REALES =====
calls, puts = chain.calls, chain.puts

strikes = sorted(set(calls['strike']).union(set(puts['strike'])))
strikes = [s for s in strikes if abs(s - spot) < 15]
calls = calls[calls['strike'].isin(strikes)]
puts = puts[puts['strike'].isin(strikes)]

if not strikes:
    st.warning("No hay strikes cercanos al spot.")
    st.stop()

call_oi = calls.groupby('strike')['openInterest'].sum().reindex(strikes).fillna(0)
put_oi = puts.groupby('strike')['openInterest'].sum().reindex(strikes).fillna(0)

call_wall = strikes[int(np.argmax(call_oi.values))]
put_wall = strikes[int(np.argmax(put_oi.values))]

dolor = []
for K in strikes:
    dc = np.sum(np.maximum(K - np.array(strikes), 0) * call_oi.values)
    dp = np.sum(np.maximum(np.array(strikes) - K, 0) * put_oi.values)
    dolor.append(dc + dp)
max_pain = strikes[int(np.argmin(dolor))]

dist = np.abs(np.array(strikes) - spot)
peso = np.exp(-(dist ** 2) / 25)
gamma_total = (call_oi.values * peso - put_oi.values * peso) / 1e4
gamma_cum = np.cumsum(gamma_total)
flips = np.where(np.diff(np.sign(gamma_cum)))[0]
gamma_flip = strikes[flips[0]] if len(flips) > 0 else strikes[0]

# ===== 4. TARJETAS =====
st.markdown(f"### 📋 Gamma QQQ | Spot: {spot:.2f} | Exp usada: {exp_usada}")
c1, c2, c3, c4, c5 = st.columns(5)
def card(col, title, val, color="#ffaa00"):
    col.markdown(f"<div class='metric-card'><div class='metric-title'>{title}</div><div class='metric-value' style='color:{color}'>{val}</div></div>", unsafe_allow_html=True)

card(c1, "Spot QQQ", f"{spot:.2f}", "#00ffaa")
card(c2, "Call Wall", f"{call_wall:.2f}", "#ff3333")
card(c3, "Put Wall", f"{put_wall:.2f}", "#00ff88")
card(c4, "Max Pain", f"{max_pain:.2f}", "#ffaa00")
card(c5, "Gamma Flip", f"{gamma_flip:.2f}", "#ff00ff")

# ===== 5. GRÁFICOS 2D =====
fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                    subplot_titles=("DEX", "Gamma por Strike", "Gamma Acumulado"))
fig.add_trace(go.Bar(y=strikes, x=-put_oi.values, orientation='h', marker_color='#ffaa00', name='DEX'), row=1, col=1)
fig.add_trace(go.Bar(y=strikes, x=gamma_total, orientation='h',
                     marker_color=['#00ff88' if v > 0 else '#ff3333' for v in gamma_total], name='Gamma'), row=1, col=2)
fig.add_trace(go.Bar(y=strikes, x=gamma_cum, orientation='h', marker_color='#ffaa00', name='Gamma Acum.'), row=1, col=3)

fig.add_hline(y=spot, line_dash="dash", line_color="cyan", row=1, col=1, annotation_text=f"Spot {spot:.2f}", annotation_position="top")
fig.add_hline(y=call_wall, line_dash="dash", line_color="red", row=1, col=2, annotation_text=f"Call Wall {call_wall:.2f}", annotation_position="top")
fig.add_hline(y=put_wall, line_dash="dash", line_color="green", row=1, col=2, annotation_text=f"Put Wall {put_wall:.2f}", annotation_position="bottom")
fig.add_hline(y=max_pain, line_dash="dash", line_color="yellow", row=1, col=2, annotation_text=f"Max Pain {max_pain:.2f}", annotation_position="top")
fig.add_hline(y=gamma_flip, line_dash="dash", line_color="magenta", row=1, col=3, annotation_text=f"Gamma Flip {gamma_flip:.2f}", annotation_position="bottom")

fig.update_layout(template="plotly_dark", height=600,
                  paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
                  showlegend=False, margin=dict(l=30, r=30, t=40, b=30), font=dict(color='#fff'))
st.plotly_chart(fig, use_container_width=True, theme=None)

st.caption("Última actualización: " + pd.Timestamp.now().strftime("%H:%M:%S"))
