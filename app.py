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

if st.button("🔄 Actualizar datos de HOY", type="primary"):
    st.cache_data.clear()
    st.rerun()

# ===== 1. DESCARGA OPCIONES DE HOY =====
qqq = yf.Ticker("QQQ")
spot = float(qqq.fast_info['last_price'])
hoy = datetime.now().strftime("%Y-%m-%d")

try:
    expiraciones = qqq.options
except Exception:
    expiraciones = []

# Buscar vencimiento de hoy o el más cercano
exp_hoy = None
if hoy in expiraciones:
    exp_hoy = hoy
elif expiraciones:
    exp_hoy = expiraciones[0]

if exp_hoy is None:
    st.error("No hay cadena de opciones disponible en este momento. Intenta en horario de mercado.")
    st.stop()

chain = qqq.option_chain(exp_hoy)
calls, puts = chain.calls, chain.puts

# Strikes cercanos al spot
strikes = sorted(set(calls['strike']).union(set(puts['strike'])))
strikes = [s for s in strikes if abs(s - spot) < 15]
calls = calls[calls['strike'].isin(strikes)]
puts = puts[puts['strike'].isin(strikes)]

# OI por strike
call_oi = calls.groupby('strike')['openInterest'].sum().reindex(strikes).fillna(0)
put_oi = puts.groupby('strike')['openInterest'].sum().reindex(strikes).fillna(0)

# Niveles reales
call_wall = strikes[int(np.argmax(call_oi.values))]
put_wall = strikes[int(np.argmax(put_oi.values))]

# Max Pain real
dolor = []
for K in strikes:
    dc = np.sum(np.maximum(K - np.array(strikes), 0) * call_oi.values)
    dp = np.sum(np.maximum(np.array(strikes) - K, 0) * put_oi.values)
    dolor.append(dc + dp)
max_pain = strikes[int(np.argmin(dolor))]

# Gamma / DEX real con IV de cada contrato (Black-Scholes)
def bs_gamma(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return np.exp(-d1**2 / 2) / (np.sqrt(2*np.pi) * S * sigma * np.sqrt(T))

def bs_delta(S, K, T, r, sigma, tipo='call'):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return (1 if tipo == 'call' else -1) * (np.exp(-d1**2 / 2) / np.sqrt(2*np.pi)) * 0.5  # aprox DEX ponderado

# Tiempo hasta vencimiento (años)
try:
    exp_dt = datetime.strptime(exp_hoy, "%Y-%m-%d").replace(hour=16)
except Exception:
    exp_dt = datetime.now() + timedelta(hours=6)
T = max((exp_dt - datetime.now()).total_seconds() / (365 * 24 * 3600), 0.001)
r = 0.05

calls['Gamma'] = calls.apply(lambda x: bs_gamma(spot, x['strike'], T, r, x['impliedVolatility']), axis=1)
puts['Gamma'] = puts.apply(lambda x: bs_gamma(spot, x['strike'], T, r, x['impliedVolatility']), axis=1)
calls['DEX'] = calls.apply(lambda x: x['openInterest'] * 100 * bs_delta(spot, x['strike'], T, r, x['impliedVolatility'], 'call'), axis=1)
puts['DEX'] = puts.apply(lambda x: x['openInterest'] * 100 * bs_delta(spot, x['strike'], T, r, x['impliedVolatility'], 'put'), axis=1)

gamma_total = calls.groupby('strike')['Gamma'].sum().reindex(strikes).fillna(0).values - puts.groupby('strike')['Gamma'].sum().reindex(strikes).fillna(0).values
dex_total = calls.groupby('strike')['DEX'].sum().reindex(strikes).fillna(0).values + puts.groupby('strike')['DEX'].sum().reindex(strikes).fillna(0).values

gamma_cum = np.cumsum(gamma_total)
flips = np.where(np.diff(np.sign(gamma_cum)))[0]
gamma_flip = strikes[flips[0]] if len(flips) > 0 else strikes[0]

# ===== 2. TARJETAS =====
st.markdown(f"### 📋 Gamma Real QQQ | Spot: {spot:.2f} | Exp: {exp_hoy} (HOY)")
c1, c2, c3, c4, c5 = st.columns(5)
def card(col, title, val, color="#ffaa00"):
    col.markdown(f"<div class='metric-card'><div class='metric-title'>{title}</div><div class='metric-value' style='color:{color}'>{val}</div></div>", unsafe_allow_html=True)
card(c1, "Spot QQQ", f"{spot:.2f}", "#00ffaa")
card(c2, "Call Wall", f"{call_wall:.2f}", "#ff3333")
card(c3, "Put Wall", f"{put_wall:.2f}", "#00ff88")
card(c4, "Max Pain", f"{max_pain:.2f}", "#ffaa00")
card(c5, "Gamma Flip", f"{gamma_flip:.2f}", "#ff00ff")

# ===== 3. PANEL 3D (GEX / DEX / GAMMA ACUM) =====
fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                    subplot_titles=("DEX", "Gamma por Strike", "Gamma Acumulado"))
fig.add_trace(go.Bar(y=strikes, x=dex_total, orientation='h', marker_color='#ffaa00', name='DEX'), row=1, col=1)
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

# ===== 4. IV SURFACE 3D con datos reales de HOY =====
moneyness = np.linspace(0.8, 1.3, 15)
T_iv = [T]  # solo vencimiento HOY
iv_z = np.array([[calls['impliedVolatility'].mean() for m in moneyness]])
fig_iv = go.Figure(data=[go.Surface(x=moneyness, y=T_iv, z=iv_z, colorscale='Jet')])
fig_iv.update_layout(template="plotly_dark", height=450, width=900,
                     paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
                     scene=dict(xaxis=dict(title='Moneyness', color='#fff', backgroundcolor='#1a1a1a'),
                                yaxis=dict(title='T', color='#fff', backgroundcolor='#1a1a1a'),
                                zaxis=dict(title='IV', color='#fff', backgroundcolor='#1a1a1a'),
                                bgcolor='#1a1a1a'))
st.markdown("### 📉 IV Surface 3D (Vencimiento HOY)")
st.plotly_chart(fig_iv, use_container_width=False, theme=None)

st.caption("Última actualización: " + pd.Timestamp.now().strftime("%H:%M:%S"))
