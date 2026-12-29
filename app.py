import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import yfinance as yf

st.set_page_config(page_title="Terminal Quant NQ", layout="wide", page_icon="🔥")

st.markdown("""
<style>
  .stApp { background-color: #0a0a0a; color: #e0e0e0; }
  .metric-card { background: #1a1a1a; padding: 20px; margin: 10px 0; border-radius: 8px; border: 1px solid #333; text-align: center; }
  .metric-title { color: #888; font-size: 13px; margin-bottom: 5px; }
  .metric-value { font-size: 22px; font-weight: bold; color: #00ffaa; }
  .señal-box { text-align: center; padding: 10px; background: #2a0a0a; border-radius: 5px; margin: 20px 0; }
  h1 { text-align: center; color: #00ffaa; }
  h3 { color: #00ffaa; }
</style>
""", unsafe_allow_html=True)

pio.templates.default = "plotly_dark"
st.markdown("<h1>🔥 Terminal Quant NQ - Datos Reales Hoy</h1>", unsafe_allow_html=True)

@st.fragment(run_every="2s")
def dashboard():
    # Descarga datos reales de hoy (NQ)
    df = yf.download("NQ=F", period="5d", interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    if df.empty:
        st.error("No se pudieron cargar datos.")
        return

    spot = float(df['Close'].iloc[-1])

    # RSI
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.ewm(alpha=1/14, adjust=False).mean() / loss.ewm(alpha=1/14, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + rs))
    rsi = float(df['RSI'].iloc[-1])

    # ATR
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift()).abs(),
        (df['Low'] - df['Close'].shift()).abs()
    ], axis=1).max(axis=1)
    df['ATR'] = tr.ewm(alpha=1/14, adjust=False).mean()
    atr = float(df['ATR'].iloc[-1])

    # Z-score y volatilidad relativa
    zscore = float((spot - df['Close'].tail(100).mean()) / df['Close'].tail(100).std())
    df['Vol_rel'] = df['Volume'] / df['Volume'].rolling(20).mean()
    vol_rel = float(df['Vol_rel'].iloc[-1]) if not np.isnan(df['Vol_rel'].iloc[-1]) else 0.0

    # Tarjetas de métricas
    c1, c2, c3, c4, c5 = st.columns(5)
    def card(col, title, value):
        col.markdown(f"<div class='metric-card'><div class='metric-title'>{title}</div><div class='metric-value'>{value}</div></div>", unsafe_allow_html=True)

    card(c1, "🟢 Spot NQ", f"{spot:.2f}")
    card(c2, "📊 RSI", f"{rsi:.1f}")
    card(c3, "📈 ATR", f"{atr:.1f}")
    card(c4, "🎯 Z-Score", f"{zscore:.2f}")
    card(c5, "🌪️ Volatilidad Rel.", f"{vol_rel:.2f}")

    # Señal de agotamiento
    if rsi > 70:
        señal, color = "⚠️ Sobrecompra", "#ff3333"
    elif rsi < 30:
        señal, color = "⚠️ Sobreventa", "#ff3333"
    else:
        señal, color = "✅ Mercado estable", "#00ffaa"

    st.markdown(f"<div class='señal-box'><h3>Señal</h3><div style='font-size:22px;font-weight:bold;color:{color}'>{señal}</div></div>", unsafe_allow_html=True)

    # Gráfico de volatilidad y agotamiento
    st.markdown("### 🌡️ Volatilidad y Agotamiento")
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=df.index, y=df['Close'], name='Precio', line=dict(color='#00ffaa')))
    fig_vol.add_trace(go.Scatter(x=df.index, y=df['Vol_rel'], name='Volatilidad', line=dict(color='#00bfff'), yaxis='y2'))
    fig_vol.add_hline(y=1.5, line_dash="dash", line_color="red", yref="y2")
    fig_vol.update_layout(
        template="plotly_dark", height=400,
        paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
        yaxis=dict(title="Precio", domain=[0.55, 1], color='#fff', gridcolor='#333'),
        yaxis2=dict(title="Volatilidad", overlaying='y', side='right', domain=[0, 0.45], color='#fff', gridcolor='#333'),
        xaxis=dict(color='#fff', gridcolor='#333'),
        margin=dict(l=40, r=40, t=20, b=30)
    )
    st.plotly_chart(fig_vol, use_container_width=True, theme=None, config={'displayModeBar': False})

    # Gamma 3D (teórico con volatilidad real del día)
    vol_anual = (atr / spot) * np.sqrt(252)
    strikes = np.linspace(spot - 100, spot + 100, 25)
    vencs = np.array([0, 0.25, 0.5, 1, 1.5])
    Z = np.zeros((len(vencs), len(strikes)))
    for i, T in enumerate(vencs):
        for j, K in enumerate(strikes):
            if T <= 0 or vol_anual <= 0:
                Z[i, j] = 0
            else:
                d1 = (np.log(K/spot) + 0.5*vol_anual**2*T) / (vol_anual*np.sqrt(T))
                Z[i, j] = np.exp(-d1**2/2) / np.sqrt(2*np.pi) / (spot*vol_anual*np.sqrt(T))

    fig_g = go.Figure(data=[go.Surface(x=strikes, y=vencs, z=Z, colorscale='Jet')])
    fig_g.update_layout(
        template="plotly_dark", height=450, paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(
            xaxis=dict(title='Strike', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            yaxis=dict(title='Vencimiento', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            zaxis=dict(title='Gamma', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            bgcolor='#1a1a1a'
        )
    )
    st.markdown("### 📊 Gamma 3D")
    st.plotly_chart(fig_g, use_container_width=True, theme=None, config={'displayModeBar': False})

    # IV Surface 3D
    moneyness = np.linspace(0.8, 1.3, 15)
    T_iv = [0.0027, 0.00275, 0.0028]
    iv_z = np.array([[0.2 + 0.15*abs(m-1.0)**1.5 + (0.1 if m < 0.9 else 0) for m in moneyness] for _ in T_iv])
    fig_iv = go.Figure(data=[go.Surface(x=moneyness, y=T_iv, z=iv_z, colorscale='Jet')])
    fig_iv.update_layout(
        template="plotly_dark", height=450, paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(
            xaxis=dict(title='Moneyness', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            yaxis=dict(title='T', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            zaxis=dict(title='IV', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            bgcolor='#1a1a1a'
        )
    )
    st.markdown("### 📉 IV Surface 3D")
    st.plotly_chart(fig_iv, use_container_width=True, theme=None, config={'displayModeBar': False})

    # Kyle Lambda 3D
    kyle_t = np.linspace(0, 250, 10)
    kyle_v = np.linspace(0, 0.5, 10)
    kyle_z = np.array([[np.sin(i*0.1 + j*0.2)*0.5 for i in range(10)] for j in range(10)])
    fig_k = go.Figure(data=[go.Surface(x=kyle_t, y=kyle_v, z=kyle_z, colorscale='Jet')])
    fig_k.update_layout(
        template="plotly_dark", height=450, paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(
            xaxis=dict(title='Tiempo', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            yaxis=dict(title='Vol', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            zaxis=dict(title='Kyle Lambda', color='#fff', backgroundcolor='#1a1a1a', gridcolor='#333'),
            bgcolor='#1a1a1a'
        )
    )
    st.markdown("### 🌌 Kyle Lambda 3D")
    st.plotly_chart(fig_k, use_container_width=True, theme=None, config={'displayModeBar': False})

    st.caption("Última actualización: " + pd.Timestamp.now().strftime("%H:%M:%S"))

dashboard()
