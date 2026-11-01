"""Run:  python check_data.py   (after  set "CARA_DATA=your_link" ).  Shows exactly what CARA sees in your sheet."""
import sys

import pandas as pd

from cara.config import Config
from cara.data_layer import load_readings

cfg = Config()
if not cfg.data_source:
    sys.exit('CARA_DATA is not set. Run:  set "CARA_DATA=your_link"  and try again.')
raw = pd.read_csv(cfg.data_source)
print("Columns in your CSV:", list(raw.columns))
print("Rows:", len(raw))
need = [cfg.columns[k] for k in ("timestamp", "pm25", "pm10", "no2")]
missing = [c for c in need if c not in raw.columns]
if missing:
    sys.exit(f"MISSING columns: {missing}\n-> Wrong tab. Publish the 'agent' tab as CSV and use that link.")
print("First timestamp text:", raw[cfg.columns["timestamp"]].iloc[0], "| last:", raw[cfg.columns["timestamp"]].iloc[-1])
df = load_readings(cfg)
print("Rows with a readable timestamp:", len(df))
if df.empty:
    sys.exit("No timestamp could be read - tell Claude what the 'First timestamp text' above looks like.")
newest, now = df["timestamp"].max(), cfg.now()
print("Newest reading:", newest, "| now (IST):", now.floor("min"), "| age:", round((now - newest).total_seconds() / 3600, 1), "hours")
print(df.tail(3).to_string(index=False))
