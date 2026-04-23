#!/usr/bin/env python3
"""
Canadian Macro Analysis
-----------------------
Analyzes the relationship between inflation, unemployment, and interest rates.

Expected input files inside a data/ folder:
    data/inflation.csv
    data/unemployment.csv
    data/interest_rate.csv

Each CSV should contain at least:
    - one date column
    - one numeric value column

Example acceptable formats:
    Date,Inflation
    2015-01-01,1.2

    REF_DATE,VALUE
    2015-01,1.2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm


def ensure_directories(base_dir: Path) -> tuple[Path, Path]:
    visuals_dir = base_dir / "visuals"
    results_dir = base_dir / "results"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    return visuals_dir, results_dir


def find_date_column(df: pd.DataFrame) -> Optional[str]:
    possible_names = [
        "Date", "date", "REF_DATE", "ref_date", "Month", "month",
        "TIME", "time", "Period", "period"
    ]
    for col in possible_names:
        if col in df.columns:
            return col

    for col in df.columns:
        try:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() >= max(3, len(df) // 2):
                return col
        except Exception:
            continue
    return None


def find_value_column(df: pd.DataFrame, exclude_col: str) -> Optional[str]:
    preferred_names = [
        "Inflation", "inflation",
        "Unemployment", "unemployment",
        "InterestRate", "interest_rate", "Interest", "interest",
        "VALUE", "Value", "value"
    ]

    for col in preferred_names:
        if col in df.columns and col != exclude_col:
            return col

    numeric_candidates = []
    for col in df.columns:
        if col == exclude_col:
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() >= max(3, len(df) // 2):
            numeric_candidates.append(col)

    return numeric_candidates[0] if numeric_candidates else None


def load_series(csv_path: Path, value_name: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing file: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"File is empty: {csv_path}")

    date_col = find_date_column(df)
    if date_col is None:
        raise ValueError(f"Could not find a date column in {csv_path.name}")

    value_col = find_value_column(df, exclude_col=date_col)
    if value_col is None:
        raise ValueError(f"Could not find a numeric value column in {csv_path.name}")

    out = df[[date_col, value_col]].copy()
    out.columns = ["Date", value_name]

    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out[value_name] = pd.to_numeric(out[value_name], errors="coerce")

    out = out.dropna(subset=["Date", value_name]).sort_values("Date")

    # Standardize to month start for safer merges if dates are monthly
    out["Date"] = out["Date"].dt.to_period("M").dt.to_timestamp()

    # If duplicates exist for the same month, average them
    out = out.groupby("Date", as_index=False)[value_name].mean()

    return out


def merge_data(
    inflation_path: Path,
    unemployment_path: Path,
    interest_path: Path
) -> pd.DataFrame:
    inflation = load_series(inflation_path, "Inflation")
    unemployment = load_series(unemployment_path, "Unemployment")
    interest = load_series(interest_path, "InterestRate")

    df = inflation.merge(unemployment, on="Date", how="inner")
    df = df.merge(interest, on="Date", how="inner")
    df = df.sort_values("Date").reset_index(drop=True)

    if df.empty:
        raise ValueError("Merged dataset is empty. Check whether the date ranges overlap.")

    return df


def save_cleaned_data(df: pd.DataFrame, results_dir: Path) -> None:
    output_path = results_dir / "merged_macro_data.csv"
    df.to_csv(output_path, index=False)


def plot_time_series(df: pd.DataFrame, visuals_dir: Path) -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Inflation"], label="Inflation")
    plt.plot(df["Date"], df["Unemployment"], label="Unemployment")
    plt.plot(df["Date"], df["InterestRate"], label="Interest Rate")
    plt.title("Canada Macro Trends Over Time")
    plt.xlabel("Date")
    plt.ylabel("Rate / Percentage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(visuals_dir / "macro_trends.png", dpi=300)
    plt.close()


def plot_phillips_curve(df: pd.DataFrame, visuals_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(df["Unemployment"], df["Inflation"])
    plt.title("Phillips Curve Test: Inflation vs Unemployment")
    plt.xlabel("Unemployment Rate")
    plt.ylabel("Inflation Rate")
    plt.tight_layout()
    plt.savefig(visuals_dir / "phillips_curve.png", dpi=300)
    plt.close()


def plot_interest_vs_inflation(df: pd.DataFrame, visuals_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(df["InterestRate"], df["Inflation"])
    plt.title("Interest Rate vs Inflation")
    plt.xlabel("Interest Rate")
    plt.ylabel("Inflation Rate")
    plt.tight_layout()
    plt.savefig(visuals_dir / "interest_vs_inflation.png", dpi=300)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, visuals_dir: Path) -> None:
    corr = df[["Inflation", "Unemployment", "InterestRate"]].corr()

    plt.figure(figsize=(6, 5))
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(visuals_dir / "correlation_heatmap.png", dpi=300)
    plt.close()


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    corr_matrix = df[["Inflation", "Unemployment", "InterestRate"]].corr()
    return corr_matrix


def lag_analysis(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    results = []

    for lag in lags:
        temp = df.copy()
        temp[f"InterestRate_Lag_{lag}"] = temp["InterestRate"].shift(lag)

        valid = temp[["Inflation", f"InterestRate_Lag_{lag}"]].dropna()
        corr = (
            valid["Inflation"].corr(valid[f"InterestRate_Lag_{lag}"])
            if not valid.empty else np.nan
        )

        results.append({
            "LagMonths": lag,
            "Correlation_Inflation_vs_LaggedInterest": corr
        })

    return pd.DataFrame(results)


def run_regression(df: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    reg_df = df[["Inflation", "InterestRate", "Unemployment"]].dropna().copy()

    X = reg_df[["InterestRate", "Unemployment"]]
    X = sm.add_constant(X)
    y = reg_df["Inflation"]

    model = sm.OLS(y, X).fit()
    return model


def write_summary(
    df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    lag_df: pd.DataFrame,
    model: sm.regression.linear_model.RegressionResultsWrapper,
    results_dir: Path
) -> None:
    summary_path = results_dir / "analysis_summary.txt"

    inflation_unemployment_corr = corr_matrix.loc["Inflation", "Unemployment"]
    inflation_interest_corr = corr_matrix.loc["Inflation", "InterestRate"]

    strongest_lag_row = lag_df.iloc[
        lag_df["Correlation_Inflation_vs_LaggedInterest"].abs().idxmax()
    ] if not lag_df["Correlation_Inflation_vs_LaggedInterest"].isna().all() else None

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("CANADIAN MACRO ANALYSIS SUMMARY\n")
        f.write("=" * 40 + "\n\n")

        f.write(f"Observation count: {len(df)}\n")
        f.write(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}\n\n")

        f.write("1. CORRELATION RESULTS\n")
        f.write("-" * 25 + "\n")
        f.write(corr_matrix.to_string())
        f.write("\n\n")

        f.write("Interpretation:\n")
        f.write(f"- Inflation vs Unemployment correlation: {inflation_unemployment_corr:.4f}\n")
        f.write(f"- Inflation vs Interest Rate correlation: {inflation_interest_corr:.4f}\n\n")

        f.write("2. LAG ANALYSIS\n")
        f.write("-" * 25 + "\n")
        f.write(lag_df.to_string(index=False))
        f.write("\n\n")

        if strongest_lag_row is not None:
            f.write(
                f"Strongest lag relationship appears at {int(strongest_lag_row['LagMonths'])} months "
                f"with correlation {strongest_lag_row['Correlation_Inflation_vs_LaggedInterest']:.4f}\n\n"
            )

        f.write("3. REGRESSION RESULTS\n")
        f.write("-" * 25 + "\n")
        f.write(model.summary().as_text())
        f.write("\n\n")

        f.write("4. SIMPLE TAKEAWAYS\n")
        f.write("-" * 25 + "\n")
        f.write(
            "Use the correlations, lag analysis, and regression coefficients together.\n"
            "Do not rely on one number alone. For your report, discuss whether:\n"
            "- the Phillips Curve appears weak or strong,\n"
            "- interest rates seem to affect inflation with delay,\n"
            "- recent years look different from earlier periods.\n"
        )


def print_console_summary(
    df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    lag_df: pd.DataFrame,
    model: sm.regression.linear_model.RegressionResultsWrapper
) -> None:
    print("\nCANADIAN MACRO ANALYSIS COMPLETE")
    print("=" * 40)
    print(f"Rows analyzed: {len(df)}")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

    print("\nCorrelation matrix:")
    print(corr_matrix.round(4))

    print("\nLag analysis:")
    print(lag_df.round(4).to_string(index=False))

    print("\nRegression coefficients:")
    print(model.params.round(4))

    print("\nP-values:")
    print(model.pvalues.round(4))

    print("\nR-squared:")
    print(round(model.rsquared, 4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Canadian macroeconomic analysis.")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=".",
        help="Base project directory containing data/ folder. Default: current directory."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir).resolve()

    data_dir = base_dir / "data"
    visuals_dir, results_dir = ensure_directories(base_dir)

    inflation_path = data_dir / "inflation.csv"
    unemployment_path = data_dir / "unemployment.csv"
    interest_path = data_dir / "interest_rate.csv"

    df = merge_data(inflation_path, unemployment_path, interest_path)
    save_cleaned_data(df, results_dir)

    plot_time_series(df, visuals_dir)
    plot_phillips_curve(df, visuals_dir)
    plot_interest_vs_inflation(df, visuals_dir)
    plot_correlation_heatmap(df, visuals_dir)

    corr_matrix = compute_correlations(df)
    corr_matrix.to_csv(results_dir / "correlation_matrix.csv")

    lag_df = lag_analysis(df, lags=[3, 6, 9, 12])
    lag_df.to_csv(results_dir / "lag_analysis.csv", index=False)

    model = run_regression(df)

    with open(results_dir / "regression_summary.txt", "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())

    write_summary(df, corr_matrix, lag_df, model, results_dir)
    print_console_summary(df, corr_matrix, lag_df, model)

    print("\nSaved files:")
    print(f"- {results_dir / 'merged_macro_data.csv'}")
    print(f"- {results_dir / 'correlation_matrix.csv'}")
    print(f"- {results_dir / 'lag_analysis.csv'}")
    print(f"- {results_dir / 'regression_summary.txt'}")
    print(f"- {results_dir / 'analysis_summary.txt'}")
    print(f"- {visuals_dir / 'macro_trends.png'}")
    print(f"- {visuals_dir / 'phillips_curve.png'}")
    print(f"- {visuals_dir / 'interest_vs_inflation.png'}")
    print(f"- {visuals_dir / 'correlation_heatmap.png'}")


if __name__ == "__main__":
    main()