"""Build daily HSI constituent panels from HKEX composition snapshots and changes.

Inputs (cleaned in place when run with --clean):
  data/hsi_composition/hsi_cons.csv          base list effective 2008-06-10
  data/hsi_composition/hsi_cons_change.csv   constituent add/delete events

Output:
  data/hsi_composition/hsi_cons_daily.csv    date, cons, cons_name
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

BASE_DATE = pd.Timestamp("2008-06-10")
DATA_DIR = Path("data/hsi_composition")
CONS_PATH = DATA_DIR / "hsi_cons.csv"
CHANGE_PATH = DATA_DIR / "hsi_cons_change.csv"
DAILY_PATH = DATA_DIR / "hsi_cons_daily.csv"
RAW_CONS_PATH = DATA_DIR / "_raw_hsi_cons.tsv"
RAW_CHANGE_PATH = DATA_DIR / "_raw_hsi_cons_change.tsv"
_CODE_NAME = re.compile(r"^(\d+)\s+(.+)$")

_ADD = re.compile(r"add", re.I)
_DELETE = re.compile(r"delete", re.I)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")


def _resolve_source(path: Path, raw_fallback: Path) -> Path:
    if not path.exists() or path.stat().st_size == 0:
        return raw_fallback
    text = _read_text(path)
    first = text.splitlines()[0] if text else ""
    if first.lower().startswith("effective_date,") and text.count("\n") <= 1:
        return raw_fallback
    return path


def clean_base_cons(path: Path = CONS_PATH) -> pd.DataFrame:
    """Parse base constituent snapshot (tab-separated code + English name)."""
    text = _read_text(path)
    first = text.splitlines()[0] if text else ""
    if first.lower().startswith("effective_date") or first.lower().startswith("stock_code"):
        df = pd.read_csv(path, dtype={"stock_code": int, "name_en": str})
        if "effective_date" not in df.columns:
            df.insert(0, "effective_date", BASE_DATE.date().isoformat())
        df["effective_date"] = pd.to_datetime(df["effective_date"]).dt.date.astype(str)
        return (
            df.drop_duplicates(subset=["stock_code"], keep="last")
            .sort_values("stock_code")
            .reset_index(drop=True)
        )

    rows: list[tuple[int, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("stock_code"):
            continue
        m = _CODE_NAME.match(line)
        if not m:
            continue
        rows.append((int(m.group(1)), m.group(2).strip()))

    df = pd.DataFrame(rows, columns=["stock_code", "name_en"])
    df.insert(0, "effective_date", BASE_DATE.date().isoformat())
    df = df.drop_duplicates(subset=["stock_code"], keep="last").sort_values("stock_code")
    return df.reset_index(drop=True)


def _parse_action(raw: str) -> str:
    if _ADD.search(raw):
        return "add"
    if _DELETE.search(raw):
        return "delete"
    raise ValueError(f"Unknown change action: {raw!r}")


def clean_cons_changes(path: Path = CHANGE_PATH) -> pd.DataFrame:
    """Parse HKEX constituent change table."""
    text = _read_text(path)
    first = text.splitlines()[0] if text else ""
    if first.lower().startswith("effective_date,"):
        df = pd.read_csv(path, parse_dates=["effective_date"])
        df["stock_code"] = df["stock_code"].astype(int)
        return df.sort_values(["effective_date", "action", "stock_code"]).reset_index(drop=True)

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame(
            columns=[
                "effective_date",
                "n_constituents",
                "action",
                "count_delta",
                "stock_code",
                "listing_place",
                "name_en",
            ]
        )

    # Skip bilingual header rows; data rows start with YYYY-MM-DD.
    data_lines = [ln for ln in lines if re.match(r"^\d{4}-\d{2}-\d{2}\t", ln)]
    rows: list[dict] = []
    for line in data_lines:
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        rows.append(
            {
                "effective_date": parts[0].strip(),
                "n_constituents": int(parts[1].strip()),
                "action": _parse_action(parts[2].strip()),
                "count_delta": parts[3].strip(),
                "stock_code": int(parts[4].strip()),
                "listing_place": parts[5].strip(),
                "name_en": parts[6].strip(),
            }
        )

    df = pd.DataFrame(rows)
    df["effective_date"] = pd.to_datetime(df["effective_date"])
    df = df.sort_values(["effective_date", "action", "stock_code"]).reset_index(drop=True)
    return df


def write_clean_files() -> tuple[pd.DataFrame, pd.DataFrame]:
    cons_src = _resolve_source(CONS_PATH, RAW_CONS_PATH)
    change_src = _resolve_source(CHANGE_PATH, RAW_CHANGE_PATH)
    base = clean_base_cons(cons_src)
    changes = clean_cons_changes(change_src)
    base.to_csv(CONS_PATH, index=False)
    changes.to_csv(CHANGE_PATH, index=False)
    return base, changes


def load_base_cons(path: Path = CONS_PATH) -> dict[int, str]:
    df = pd.read_csv(path, dtype={"stock_code": int, "name_en": str})
    return dict(zip(df["stock_code"], df["name_en"], strict=True))


def load_cons_changes(path: Path = CHANGE_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["effective_date"])
    df["stock_code"] = df["stock_code"].astype(int)
    return df.sort_values(["effective_date", "action", "stock_code"]).reset_index(drop=True)


def apply_changes(cons: dict[int, str], changes: pd.DataFrame) -> dict[int, str]:
    """Apply one day's events. Deletes run before adds (same-code relistings)."""
    updated = dict(cons)
    for action in ("delete", "add"):
        for row in changes[changes["action"] == action].itertuples(index=False):
            if action == "add":
                updated[int(row.stock_code)] = row.name_en
            else:
                updated.pop(int(row.stock_code), None)
    return updated


def build_daily_cons(
    end_date: pd.Timestamp | None = None,
    base_date: pd.Timestamp = BASE_DATE,
) -> pd.DataFrame:
    cons = load_base_cons()
    changes = load_cons_changes()

    if end_date is None:
        if changes.empty:
            end_date = pd.Timestamp.today().normalize()
        else:
            end_date = max(
                changes["effective_date"].max(),
                pd.Timestamp.today().normalize(),
            )

    future_changes = changes[changes["effective_date"] > base_date].copy()
    event_dates = sorted(future_changes["effective_date"].unique())

    records: list[dict] = []
    current = dict(cons)

    def snapshot(as_of: pd.Timestamp) -> None:
        codes = sorted(current)
        records.append(
            {
                "date": as_of.date().isoformat(),
                "cons": json.dumps(codes),
                "cons_name": json.dumps([current[c] for c in codes]),
            }
        )

    snapshot(base_date)
    prev = base_date
    for event_date in event_dates:
        day_start = prev + pd.Timedelta(days=1)
        day_end = event_date - pd.Timedelta(days=1)
        if day_start <= day_end:
            for d in pd.date_range(day_start, day_end, freq="D"):
                snapshot(d)

        day_changes = future_changes[future_changes["effective_date"] == event_date]
        current = apply_changes(current, day_changes)
        snapshot(event_date)
        prev = event_date

    day_start = prev + pd.Timedelta(days=1)
    if day_start <= end_date:
        for d in pd.date_range(day_start, end_date, freq="D"):
            snapshot(d)

    daily = pd.DataFrame(records)
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean HSI composition files and build daily panel.")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Rewrite hsi_cons.csv and hsi_cons_change.csv into structured CSV format.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Last calendar date in daily panel (YYYY-MM-DD). Default: today.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DAILY_PATH,
        help=f"Daily output path (default: {DAILY_PATH}).",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.clean or not CONS_PATH.exists() or CONS_PATH.stat().st_size < 10:
        base, changes = write_clean_files()
        print(f"Cleaned base constituents: {len(base)} rows -> {CONS_PATH}")
        print(f"Cleaned change events: {len(changes)} rows -> {CHANGE_PATH}")
    elif not CHANGE_PATH.exists() or CHANGE_PATH.stat().st_size < 10:
        write_clean_files()

    end = pd.Timestamp(args.end_date) if args.end_date else None
    daily = build_daily_cons(end_date=end)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output, index=False)

    n = len(daily)
    latest = daily.iloc[-1]
    latest_codes = json.loads(latest["cons"])
    print(f"Daily panel: {n} rows -> {args.output}")
    print(f"Latest ({latest['date'].date()}): {len(latest_codes)} constituents")


if __name__ == "__main__":
    main()
