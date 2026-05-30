# HSI HFT — STAT8020

Research project on **Hang Seng Index futures (HI1)** for HKU STAT8020. We use historical market data to study whether daily or intraday signals can predict HSI returns, and backtest simple trading rules.

## Idea

The project has two layers:

**1. Daily factor study** (`notebook/daily_feature.ipynb`)  
Build features from price, volume, southbound flow, short interest, and global risk (SPX / VHSI). Test if they predict **next-day HSI day-session return**, then evaluate a simple long/short strategy vs buy-and-hold.

**2. Intraday strategy** (`notebook/open_breakout.ipynb`)  
Use **1-minute HI1 bars** for an **opening 30m breakout** rule — momentum or reversal after the first 30 minutes, compared to a 90-day history of opening return and volume.

Day session is defined as **09:15–12:00** and **13:00–16:30** (HK time).

## Data

| Dataset | Path | Description |
|---------|------|-------------|
| HI1 1-min bars | `data/hsi_1min_bar/hi1_20170701_20200609.csv` | HSI futures OHLCV, Jul 2017 – Jun 2020 |
| Southbound flow | `southbound_flow_daily.csv` | Stock Connect buy/sell/net (HKD mn) |
| SPX & VHSI | `data/spx_vhsi/spx_vhsi_daily.csv` | US equity and HK vol index (daily) |
| HSI constituents | `data/hsi_composition/hsi_cons_daily.csv` | Index membership / weights by date |
| SFC short interest | `data/sfc_short_interest/*.csv` | Weekly short positions by stock (aggregated in notebooks) |

## Notebooks

All notebooks live in `notebook/`:

| Notebook | What it does |
|----------|----------------|
| `notebook/daily_feature.ipynb` | Main factor study + walk-forward model + strategy backtest |
| `notebook/open_breakout.ipynb` | Opening 30-minute breakout strategy |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Open notebooks from `notebook/` with the **project root** as the working directory so paths like `data/` resolve correctly.
