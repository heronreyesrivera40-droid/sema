import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ===== 1. DESCARGA OPCIONES (con fallback) =====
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
        chain = qqq.option_chain(fecha)
        if chain.calls is not None and not chain.calls.empty:
            exp_usada = fecha
            break
    except Exception:
        continue

if chain is None or chain.calls.empty:
    # Último recurso: usar la primera expiración disponible en ticker.options
    try:
        expiraciones = qqq.options
        if expiraciones:
            exp_usada = expiraciones[0]
            chain = qqq.option_chain(exp_usada)
    except Exception:
        pass

if chain is None or chain.calls.empty:
    st.warning("No se pudo obtener la cadena de opciones de Yahoo. Se mostrará el análisis de precio/volumen de hoy.")
    # Fallback: mostrar solo precio y anomalías de QQQ/NDX
    df = yf.download("QQQ", period="5d", interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    st.line_chart(df['Close'])
    st.stop()

calls, puts = chain.calls, chain.puts
