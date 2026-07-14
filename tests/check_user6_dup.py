import os
import pandas as pd
from datetime import datetime

media = os.path.join(os.path.dirname(__file__), '..', 'media')
media = os.path.normpath(media)
user_csv = os.path.join(media, 'user_transactions_6.csv')
print('Checking', user_csv)

df_hist = pd.read_csv(user_csv)
print(df_hist)

# simulate incoming tx at 03:33:32.152808 (use last timestamp from file)
current_ts = pd.to_datetime('2026-02-19T03:33:32.152808')
amount = 4567.0
method = 'credit_card'

if 'timestamp' in df_hist.columns:
    tx_time_col = 'timestamp'
elif 'date' in df_hist.columns:
    tx_time_col = 'date'
else:
    tx_time_col = None

if tx_time_col:
    df_hist[tx_time_col] = pd.to_datetime(df_hist[tx_time_col], errors='coerce')
    dup_window_start = current_ts - pd.Timedelta(seconds=60)
    amt_col = df_hist['amount'].astype(float) if 'amount' in df_hist.columns else None
    pm_col = df_hist['payment_method'].astype(str).str.lower() if 'payment_method' in df_hist.columns else None
    time_mask = (df_hist[tx_time_col] >= dup_window_start) & (df_hist[tx_time_col] < current_ts)
    dup_mask = pd.Series([False]*len(df_hist))
    if amt_col is not None and pm_col is not None:
        dup_mask = time_mask & (amt_col == float(amount)) & (pm_col == method)
    dup_count = int(dup_mask.sum())
else:
    dup_count = 0

print('dup_count =', dup_count)
