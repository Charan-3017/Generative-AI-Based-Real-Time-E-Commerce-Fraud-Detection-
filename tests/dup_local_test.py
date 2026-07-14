import os
import pandas as pd
from datetime import datetime, timedelta

media = os.path.join(os.path.dirname(__file__), '..', 'media')
media = os.path.normpath(media)
os.makedirs(media, exist_ok=True)
user_csv = os.path.join(media, 'user_transactions_1.csv')

now = pd.Timestamp.utcnow()
rows = [
    {'amount': 5000.0, 'payment_method': 'credit_card', 'timestamp': (now - pd.Timedelta(seconds=30)).isoformat(), 'failed_attempts': 0}
]
pd.DataFrame(rows).to_csv(user_csv, index=False)
print('Wrote CSV to', user_csv)

# detection logic
amount = 5000.0
method = 'credit_card'

df_hist = pd.read_csv(user_csv)
if 'timestamp' in df_hist.columns:
    tx_time_col = 'timestamp'
elif 'date' in df_hist.columns:
    tx_time_col = 'date'
else:
    tx_time_col = None

if tx_time_col:
    df_hist[tx_time_col] = pd.to_datetime(df_hist[tx_time_col], errors='coerce')
    times = df_hist[tx_time_col].dropna().sort_values()
    current_ts = now
    dup_window_start = current_ts - pd.Timedelta(seconds=60)
    amt_col = df_hist['amount'].astype(float) if 'amount' in df_hist.columns else None
    pm_col = df_hist['payment_method'].astype(str).str.lower() if 'payment_method' in df_hist.columns else None
    time_mask = (df_hist[tx_time_col] >= dup_window_start) & (df_hist[tx_time_col] < current_ts)
    dup_mask = pd.Series([False] * len(df_hist))
    if amt_col is not None and pm_col is not None:
        try:
            dup_mask = time_mask & (amt_col == float(amount)) & (pm_col == method)
        except Exception:
            dup_mask = time_mask & (amt_col.round(2) == round(float(amount), 2)) & (pm_col == method)
    dup_count = int(dup_mask.sum())
else:
    dup_count = 0

print('dup_count =', dup_count)
print('\nCSV content:')
print(open(user_csv,'r',encoding='utf-8').read())
