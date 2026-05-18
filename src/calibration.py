"""Calibrate Ames 2006-2010 model predictions to today's dollars.

Why this exists
---------------
The Ames Housing dataset (Dean De Cock) covers sales from 2006 through mid-2010,
so any model trained on it natively produces predictions in late-2000s dollars.
To answer the question "how does the model compare to real life?" we apply an
external housing-price-index multiplier sourced from the FHFA.

Source
------
FHFA All-Transactions House Price Index for the Ames, IA MSA (code 11180).
Downloaded from the FHFA quarterly-datasets endpoint:
    https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_metro.csv
Also available on FRED as ATNHPIUS11180Q:
    https://fred.stlouisfed.org/series/ATNHPIUS11180Q

Methodology
-----------
1. The training data has 2,930 sales between 2006-Q1 and 2010-Q3. The mean
   YrSold is 2007.79, the median is 2008. We compute the SALES-WEIGHTED average
   FHFA HPI across each year a sale occurred (using each year's annual mean of
   the 4 quarterly HPI values, with 2010 truncated to Q1+Q2 to reflect that the
   dataset ends mid-year).
2. The "today" HPI is the most recent quarterly value available at the time of
   the demo: 2025 Q4 = 317.37.
3. Multiplier = HPI_today / HPI_training_weighted_avg

This gives a single scalar that scales every dollar value the model produces
into 2025 Q4 dollars. It is intentionally simple — a single MSA-wide multiplier
does not capture neighborhood-level divergence, but it is the standard FHFA
methodology and is fully reproducible from the cited dataset.

Limitations to flag in the talk
-------------------------------
- One scalar can't model neighborhood-by-neighborhood price drift since 2010.
- HPI tracks repeat-sales appreciation, not new-construction premiums.
- Some Ames neighborhoods (NridgHt, StoneBr) may have outperformed the MSA index.
"""

from __future__ import annotations

from dataclasses import dataclass

# ─── Source data (hardcoded for reproducibility — see module docstring) ─────

# FHFA HPI for Ames, IA MSA (11180), all-transactions, not seasonally adjusted.
# Each value is the annual mean of that year's four quarterly HPI values.
# 2010 is truncated to (Q1 + Q2) / 2 because the Ames dataset ends mid-2010.
_ANNUAL_HPI: dict[int, float] = {
    2006: 163.485,
    2007: 167.6825,
    2008: 167.49,
    2009: 167.9625,
    2010: 164.905,  # Q1+Q2 only
}

# Number of Ames-dataset sales in each year (from data/AmesHousing.csv).
_SALES_BY_YEAR: dict[int, int] = {
    2006: 625,
    2007: 694,
    2008: 622,
    2009: 648,
    2010: 341,
}

# Most recent FHFA HPI value available for Ames, IA MSA.
LATEST_HPI: float = 317.37
LATEST_HPI_PERIOD: str = "2025 Q4"
SOURCE_URL: str = (
    "https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_metro.csv"
)


def _weighted_training_hpi() -> float:
    total_sales = sum(_SALES_BY_YEAR.values())
    return sum(_SALES_BY_YEAR[y] * _ANNUAL_HPI[y] for y in _SALES_BY_YEAR) / total_sales


TRAINING_AVG_HPI: float = _weighted_training_hpi()
MULTIPLIER: float = LATEST_HPI / TRAINING_AVG_HPI


@dataclass(frozen=True)
class Calibration:
    multiplier: float
    training_avg_hpi: float
    latest_hpi: float
    latest_period: str
    source_url: str

    @property
    def percent_growth(self) -> float:
        return (self.multiplier - 1) * 100


CALIBRATION = Calibration(
    multiplier=MULTIPLIER,
    training_avg_hpi=TRAINING_AVG_HPI,
    latest_hpi=LATEST_HPI,
    latest_period=LATEST_HPI_PERIOD,
    source_url=SOURCE_URL,
)


def to_today_dollars(price_2010: float) -> float:
    """Inflate an Ames-era model prediction to the latest FHFA HPI period."""
    return price_2010 * MULTIPLIER
