"""Download S&P 500 (SPX) and Hang Seng Volatility Index (VHSI) from Yahoo Finance.

Yahoo tickers:
  ^GSPC  S&P 500 index (SPX)
  ^HSIL  Hang Seng Volatility Index (VHSI)

Outputs:
  data/spx_vhsi/spx_daily.csv
  data/spx_vhsi/vhsi_daily.csv
  data/spx_vhsi/spx_vhsi_daily.csv   merged on date (outer join)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

SPX_TICKER = "^GSPC"
VHSI_TICKER = "^HSIL"
DEFAULT_OUT_DIR = Path("data/spx_vhsi")
DEFAULT_START = "2017-01-01"


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df


def download_close(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Return daily OHLCV; caller typically keeps date + Close."""
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
    )
    if raw.empty:
        raise ValueError(f"No data returned for {ticker!r}")
    df = _flatten_columns(raw.reset_index())
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


def to_level_series(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    out = df[["date", "Close"]].rename(columns={"Close": value_col}).copy()
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    return out.dropna(subset=[value_col]).reset_index(drop=True)


def fetch_spx_vhsi(
    start: str | None = DEFAULT_START,
    end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spx = to_level_series(download_close(SPX_TICKER, start=start, end=end), "spx_close")
    vhsi = to_level_series(download_close(VHSI_TICKER, start=start, end=end), "vhsi_close")
    merged = spx.merge(vhsi, on="date", how="outer").sort_values("date").reset_index(drop=True)
    merged["date"] = merged["date"].dt.date.astype(str)
    spx["date"] = spx["date"].dt.date.astype(str)
    vhsi["date"] = vhsi["date"].dt.date.astype(str)
    return spx, vhsi, merged


def save_outputs(
    out_dir: Path,
    spx: pd.DataFrame,
    vhsi: pd.DataFrame,
    merged: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    spx.to_csv(out_dir / "spx_daily.csv", index=False)
    vhsi.to_csv(out_dir / "vhsi_daily.csv", index=False)
    merged.to_csv(out_dir / "spx_vhsi_daily.csv", index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download SPX and VHSI from Yahoo Finance")
    p.add_argument("--start", default=DEFAULT_START, help="start date YYYY-MM-DD")
    p.add_argument("--end", default=None, help="end date YYYY-MM-DD (exclusive)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    spx, vhsi, merged = fetch_spx_vhsi(start=args.start, end=args.end)
    save_outputs(out_dir, spx, vhsi, merged)
    print(
        f"ok SPX ({SPX_TICKER}): {len(spx)} rows | "
        f"VHSI ({VHSI_TICKER}): {len(vhsi)} rows | "
        f"merged: {len(merged)} rows -> {out_dir}/"
    )


if __name__ == "__main__":
    main()
