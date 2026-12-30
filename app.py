import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import yfinance as yf
from datetime import datetime, timedelta

st.set_page_config(page_title="Opciones HOY QQQ + Anomalías NDX", layout="wide", page_icon="📊")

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
st.markdown("<h1>📊 Opciones HOY (QQQ) + Anomalías NDX</h1>", unsafe_allow_html=True)

if st.button("🔄 Actualizar datos", type="primary"):
    st.cache_data.clear()
    st.rerun()

# ================= 1. CADENA DE OPCIONES QQQ CON YFINANCE =================
ticker = yf.Ticker("QQQ")
spot_qqq = float(ticker.fast_info['last_price'])

# Fecha de vencimiento: intentar hoy, si no, próximo viernes
hoy = datetime.now()
hoy_str = hoy.strftime("%Y-%m-%d")
dias = (4 - hoy.weekday()) % 7
if dias == 0:
    dias = 7
viernes = (hoy + timedelta(days=dias)).strftime("%Y-%m-%d")

chain = None
exp_usada = None
for exp in [hoy_str, viernes]:
    try:
        chain = ticker.option_chain(exp)
        exp_usada = exp
        break
    except Exception:
        continue

if chain is None:
    st.error("Yahoo Finance no devolvió la cadena de opciones. Prueba actualizar cuando el mercado esté abierto.")
    st.stop()

calls = chain.calls
puts = chain.puts

strikes = sorted(set(calls['strike']).union(set(puts['strike'])))
strikes = [s for s in strikes if abs(s - spot_qqq) < 15]

if not strikes:
    st.error("No hay strikes cercanos al spot.")
    st.stop()

call_oi = calls.set_index('strike')['openInterest'].reindex(strikes).fillna(0)
put_oi = puts.set_index('strike')['openInterest'].reindex(strikes).fillna(0)

call_wall = strikes[int(np.argmax(call_oi.values))]
put_wall = strikes[int(np.argmax(put_oi.values))]

dolor = []
for K in strikes:
    dc = np.sum(np.maximum(K - np.array(strikes), 0) * call_oi.values)
    dp = np.sum(np.maximum(np.array(strikes) - K, 0) * put_oi.values)
    dolor.append(dc + dp)
max_pain = strikes[int(np.argmin(dolor))]

dist = np.abs(np.array(strikes) - spot_qqq)
peso = np.exp(-(dist ** 2) / 25)
gamma_total = (call_oi.values * peso - put_oi.values * peso) / 1e4
gamma_cum = np.cumsum(gamma_total)
flips = np.where(np.diff(np.sign(gamma_cum)))[0]
gamma_flip = strikes[flips[0]] if len(flips) > 0 else strikes[0]

# ================= 2. TARJETAS =================
st.markdown(f"### 📋 Opciones HOY — QQQ | Spot: {spot_qqq:.2f} | Exp: {exp_usada}")
c1, c2, c3, c4, c5 = st.columns(5)
def card(col, title, val, color="#ffaa00"):
    col.markdown(f"<div class='metric-card'><div class='metric-title'>{title}</div><div class='metric-value' style='color:{color}'>{val}</div></div>", unsafe_allow_html=True)

card(c1, "Spot QQQ", f"{spot_qqq:.2f}", "#00ffaa")
card(c2, "Call Wall", f"{call_wall:.2f}", "#ff3333")
card(c3, "Put Wall", f"{put_wall:.2f}", "#00ff88")
card(c4, "Max Pain", f"{max_pain:.2f}", "#ffaa00")
card(c5, "Gamma Flip", f"{gamma_flip:.2f}", "#ff00ff")

# ================= 3. GRÁFICOS 2D =================
fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                    subplot_titles=("DEX por Strike", "Gamma por Strike", "Gamma Acumulado"))
fig.add_trace(go.Bar(y=strikes, x=-put_oi.values, orientation='h', marker_color='#ffaa00', name='DEX'), row=1, col=1)
fig.add_trace(go.Bar(y=strikes, x=gamma_total, orientation='h',
                     marker_color=['#00ff88' if v > 0 else '#ff3333' for v in gamma_total], name='Gamma'), row=1, col=2)
fig.add_trace(go.Bar(y=strikes, x=gamma_cum, orientation='h', marker_color='#ffaa00', name='Gamma Acum.'), row=1, col=3)

fig.add_hline(y=spot_qqq, line_dash="dash", line_color="cyan", row=1, col=1,
              annotation_text=f"Spot {spot_qqq:.2f}", annotation_position="top")
fig.add_hline(y=call_wall, line_dash="dash", line_color="red", row=1, col=2,
              annotation_text=f"Call Wall {call_wall:.2f}", annotation_position="top")
fig.add_hline(y=put_wall, line_dash="dash", line_color="green", row=1, col=2,
              annotation_text=f"Put Wall {put_wall:.2f}", annotation_position="bottom")
fig.add_hline(y=max_pain, line_dash="dash", line_color="yellow", row=1, col=2,
              annotation_text=f"Max Pain {max_pain:.2f}", annotation_position="top")
fig.add_hline(y=gamma_flip, line_dash="dash", line_color="magenta", row=1, col=3,
              annotation_text=f"Gamma Flip {gamma_flip:.2f}", annotation_position="bottom")

fig.update_layout(template="plotly_dark", height=600,
                  paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
                  showlegend=False, margin=dict(l=30, r=30, t=40, b=30),
                  font=dict(color='#fff'))
st.plotly_chart(fig, use_container_width=True, theme=None)

# ================= 4. ANOMALÍAS NDX =================
st.markdown("### 📈 Anomalías en Rendimientos Logarítmicos - NASDAQ 100")
df_ndx = yf.download("^NDX", period="10d", interval="15m", progress=False)
if isinstance(df_ndx.columns, pd.MultiIndex):
    df_ndx.columns = df_ndx.columns.get_level_values(0)
df_ndx = df_ndx.dropna()
df_ndx['Log_Ret'] = np.log(df_ndx['Close'] / df_ndx['Close'].shift(1))
df_ndx = df_ndx.dropna()

media = df_ndx['Log_Ret'].rolling(50).mean()
std = df_ndx['Log_Ret'].rolling(50).std()
upper = media + 2 * std
lower = media - 2 * std
anomalias = df_ndx[(df_ndx['Log_Ret'] > upper) | (df_ndx['Log_Ret'] < lower)]

fig_anom = go.Figure()
fig_anom.add_trace(go.Scatter(x=df_ndx.index, y=df_ndx['Log_Ret'], name='Log Return', line=dict(color='#888')))
fig_anom.add_trace(go.Scatter(x=df_ndx.index, y=upper, name='Upper', line=dict(color='#ff3333', dash='dash')))
fig_anom.add_trace(go.Scatter(x=df_ndx.index, y=lower, name='Lower', line=dict(color='#00ff88', dash='dash')))
fig_anom.add_trace(go.Scatter(x=anomalias.index, y=anomalias['Log_Ret'], mode='markers', name='Anomalías', marker=dict(color='#ffaa00', size=6)))
fig_anom.update_layout(template="plotly_dark", height=450,
                       paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
                       margin=dict(l=40, r=40, t=40, b=30))
st.plotly_chart(fig_anom, use_container_width=True, theme=None)

st.caption("Última actualización manual: " + pd.Timestamp.now().strftime("%H:%M:%S"))
