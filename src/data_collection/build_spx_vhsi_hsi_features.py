"""Build cross-market daily features for predicting HSI T+1 return.

Inputs:
  data/spx_vhsi/spx_vhsi_daily.csv  (SPX + VHSI levels)
  Yahoo Finance ^HSI                (HSI close, downloaded on demand)

Output:
  data/features/spx_vhsi_hsi_features.csv

Key example feature/target pair:
  feature: spx_ret_t0  (SPX close-to-close return on date t)
  target : hsi_ret_t1  (HSI close-to-close return on next HSI trading day)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

DEFAULT_INPUT = Path("data/spx_vhsi/spx_vhsi_daily.csv")
DEFAULT_OUTPUT = Path("data/features/spx_vhsi_hsi_features.csv")
HSI_TICKER = "^HSI"


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df


def load_spx_vhsi(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = {"date", "spx_close", "vhsi_close"}
    missing = need.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    df["spx_close"] = pd.to_numeric(df["spx_close"], errors="coerce")
    df["vhsi_close"] = pd.to_numeric(df["vhsi_close"], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


def download_hsi(start: str, end: str | None = None) -> pd.DataFrame:
    raw = yf.download(
        HSI_TICKER,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
    )
    if raw.empty:
        raise ValueError(f"No data returned for {HSI_TICKER}")
    df = _flatten_columns(raw.reset_index())
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    out = df[[date_col, "Close"]].rename(columns={date_col: "date", "Close": "hsi_close"})
    out["date"] = pd.to_datetime(out["date"])
    out["hsi_close"] = pd.to_numeric(out["hsi_close"], errors="coerce")
    return out.dropna(subset=["hsi_close"]).sort_values("date").reset_index(drop=True)


def build_features(spx_vhsi: pd.DataFrame, hsi: pd.DataFrame) -> pd.DataFrame:
    df = spx_vhsi.merge(hsi, on="date", how="left").sort_values("date").reset_index(drop=True)

    df["spx_ret_t0"] = df["spx_close"].pct_change()
    df["spx_ret_lag1"] = df["spx_ret_t0"].shift(1)
    df["spx_ret_5d"] = df["spx_close"].pct_change(5)

    df["vhsi_ret_t0"] = df["vhsi_close"].pct_change()
    df["vhsi_chg_t0"] = df["vhsi_close"].diff()
    df["vhsi_level_z20"] = (
        (df["vhsi_close"] - df["vhsi_close"].rolling(20).mean()) / df["vhsi_close"].rolling(20).std()
    )

    df["hsi_ret_t0"] = df["hsi_close"].pct_change()
    # Prediction target: next HSI trading day return.
    df["hsi_ret_t1"] = df["hsi_ret_t0"].shift(-1)

    cols = [
        "date",
        "spx_close",
        "vhsi_close",
        "hsi_close",
        "spx_ret_t0",
        "spx_ret_lag1",
        "spx_ret_5d",
        "vhsi_ret_t0",
        "vhsi_chg_t0",
        "vhsi_level_z20",
        "hsi_ret_t0",
        "hsi_ret_t1",
    ]
    out = df[cols].copy()
    out["date"] = out["date"].dt.date.astype(str)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SPX/VHSI features with HSI T+1 target")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="path to spx_vhsi_daily.csv")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="output feature CSV path")
    parser.add_argument("--end", default=None, help="optional end date YYYY-MM-DD (exclusive)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    spx_vhsi = load_spx_vhsi(input_path)
    start = spx_vhsi["date"].min().date().isoformat()
    hsi = download_hsi(start=start, end=args.end)
    features = build_features(spx_vhsi=spx_vhsi, hsi=hsi)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)

    print(
        f"ok rows={len(features)} "
        f"date_range={features['date'].iloc[0]}..{features['date'].iloc[-1]} "
        f"-> {output_path}"
    )


if __name__ == "__main__":
    main()
