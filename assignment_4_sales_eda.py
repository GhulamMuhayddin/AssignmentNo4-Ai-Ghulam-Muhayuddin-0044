"""
Assignment No. 4 — Sales Data Exploratory Analysis
Course: CS-3703 Artificial Intelligence

How to use:
1. Download the Sample Superstore dataset as a CSV file.
2. Put the CSV in the same folder as this script. Recommended filename:
   Sample - Superstore.csv
3. Install dependencies: pip install -r requirements.txt
4. Run: python assignment_4_sales_eda.py

The script creates:
- outputs/cleaned_superstore.csv
- outputs/summary_statistics.csv
- outputs/eda_report.md
- outputs/charts/*.png

Note: Results are calculated from the dataset you provide. No results are hard-coded.
"""

from pathlib import Path
import sys
import warnings

import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"

# Add another filename here if your downloaded dataset has a different name.
PREFERRED_FILES = [
    "Sample - Superstore.csv",
    "Sample Superstore.csv",
    "superstore.csv",
    "train.csv",
]

REQUIRED_COLUMNS = ["Sales", "Profit", "Quantity", "Discount"]


def find_dataset():
    """Find a CSV beside this script, or accept a path from the command line."""
    if len(sys.argv) > 1:
        path = Path(sys.argv[1]).expanduser()
        if path.exists() and path.is_file():
            return path
        raise FileNotFoundError(f"Dataset file not found: {path}")

    for filename in PREFERRED_FILES:
        candidate = BASE_DIR / filename
        if candidate.exists():
            return candidate

    csv_files = [p for p in BASE_DIR.glob("*.csv") if OUTPUT_DIR not in p.parents]
    if len(csv_files) == 1:
        return csv_files[0]
    if len(csv_files) > 1:
        names = "\n".join(f" - {p.name}" for p in csv_files)
        raise FileNotFoundError(
            "More than one CSV was found. Run the script with the exact file path:\n"
            "python assignment_4_sales_eda.py \"filename.csv\"\nFound:\n" + names
        )
    raise FileNotFoundError(
        "Dataset CSV not found. Download the Sample Superstore CSV and place it "
        "in this folder, or run:\n"
        'python assignment_4_sales_eda.py "path/to/your_dataset.csv"'
    )


def standardize_columns(df):
    """Normalize common column-name variations without changing the source file."""
    rename_map = {}
    normalized = {str(c).strip().lower().replace("_", " "): c for c in df.columns}
    aliases = {
        "order date": ["order date", "orderdate"],
        "ship date": ["ship date", "shipdate"],
        "sales": ["sales", "sale"],
        "profit": ["profit"],
        "quantity": ["quantity", "qty"],
        "discount": ["discount"],
        "region": ["region"],
        "category": ["category"],
        "sub category": ["sub category", "subcategory", "sub-category"],
        "segment": ["segment", "customer segment"],
        "product name": ["product name", "product"],
        "customer name": ["customer name", "customer"],
        "order id": ["order id", "orderid"],
    }
    for standard, choices in aliases.items():
        for choice in choices:
            if choice in normalized:
                original = normalized[choice]
                if original != standard:
                    rename_map[original] = standard
                break
    return df.rename(columns=rename_map)


def load_and_clean(path):
    # sep=None lets pandas detect comma/tab delimiters in common CSV exports.
    try:
        raw = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding="latin-1", sep=None, engine="python")

    original_rows, original_cols = raw.shape
    raw.columns = [str(c).strip() for c in raw.columns]
    df = standardize_columns(raw)

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(missing_required)
            + "\nAvailable columns: "
            + ", ".join(map(str, df.columns))
        )

    duplicate_count = int(df.duplicated().sum())
    missing_before = df.isna().sum()

    # Convert numeric analysis fields safely.
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(r"[$,]", "", regex=True).str.strip(),
            errors="coerce",
        )

    # Parse dates if available.
    for col in ["order date", "ship date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Remove fully duplicated records; retain rows with other missing fields.
    df = df.drop_duplicates().copy()

    # Count and remove rows without core numeric measures.
    missing_core_rows = int(df[REQUIRED_COLUMNS].isna().any(axis=1).sum())
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()

    # Negative sales/quantity are unusual in this assignment dataset. Do not
    # silently delete them; retain them and flag them for review in the report.
    df["order year"] = df["order date"].dt.year if "order date" in df.columns else pd.NA
    df["order month"] = (
        df["order date"].dt.to_period("M").astype(str)
        if "order date" in df.columns else pd.NA
    )

    cleaning = {
        "original_rows": original_rows,
        "original_columns": original_cols,
        "duplicate_rows_removed": duplicate_count,
        "rows_removed_for_missing_core_measures": missing_core_rows,
        "missing_values_before_cleaning": missing_before.to_dict(),
        "rows_after_cleaning": len(df),
        "columns_after_cleaning": len(df.columns),
    }
    return df, cleaning


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(CHART_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


def make_charts(df):
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sales and profit by region
    if "region" in df.columns:
        grouped = df.groupby("region")[["sales", "profit"]].sum().sort_values("sales")
        ax = grouped.plot(kind="bar", figsize=(9, 5))
        ax.set_title("Total Sales and Profit by Region")
        ax.set_xlabel("Region")
        ax.set_ylabel("Amount")
        ax.legend(["Sales", "Profit"])
        save_chart("01_region_sales_profit.png")

    # 2. Sales and profit by product category
    if "category" in df.columns:
        grouped = df.groupby("category")[["sales", "profit"]].sum().sort_values("sales")
        ax = grouped.plot(kind="bar", figsize=(9, 5))
        ax.set_title("Total Sales and Profit by Category")
        ax.set_xlabel("Category")
        ax.set_ylabel("Amount")
        ax.legend(["Sales", "Profit"])
        save_chart("02_category_sales_profit.png")

    # 3. Monthly trend
    if "order date" in df.columns and df["order date"].notna().any():
        monthly = (
            df.dropna(subset=["order date"])
              .set_index("order date")
              .resample("MS")[["sales", "profit"]].sum()
        )
        ax = monthly.plot(figsize=(11, 5), marker="o")
        ax.set_title("Monthly Sales and Profit Trend")
        ax.set_xlabel("Order month")
        ax.set_ylabel("Amount")
        ax.legend(["Sales", "Profit"])
        save_chart("03_monthly_trend.png")

    # 4. Discount versus profit
    plt.figure(figsize=(8, 5))
    plt.scatter(df["discount"], df["profit"], alpha=0.35)
    plt.title("Relationship Between Discount and Profit")
    plt.xlabel("Discount")
    plt.ylabel("Profit")
    save_chart("04_discount_vs_profit.png")

    # 5. Distribution of sales
    plt.figure(figsize=(8, 5))
    plt.hist(df["sales"].dropna(), bins=35)
    plt.title("Distribution of Sales per Record")
    plt.xlabel("Sales")
    plt.ylabel("Number of records")
    save_chart("05_sales_distribution.png")

    # 6. Profit by sub-category
    if "sub category" in df.columns:
        grouped = df.groupby("sub category")["profit"].sum().sort_values()
        ax = grouped.plot(kind="barh", figsize=(10, 8))
        ax.set_title("Total Profit by Sub-Category")
        ax.set_xlabel("Total profit")
        ax.set_ylabel("Sub-category")
        save_chart("06_profit_by_subcategory.png")


def money(value):
    return f"${value:,.2f}"


def build_report(df, cleaning, dataset_path):
    total_sales = df["sales"].sum()
    total_profit = df["profit"].sum()
    total_quantity = df["quantity"].sum()
    avg_discount = df["discount"].mean()
    profit_margin = (total_profit / total_sales * 100) if total_sales else 0
    corr = df[["discount", "profit"]].corr().iloc[0, 1]
    negative_profit = df[df["profit"] < 0]
    negative_share = len(negative_profit) / len(df) * 100 if len(df) else 0

    lines = [
        "# Assignment No. 4 — Sales Data Exploratory Analysis",
        "",
        "## 1. Dataset inspection and preparation",
        f"- Dataset used: `{dataset_path.name}`",
        f"- Original dimensions: {cleaning['original_rows']:,} rows × {cleaning['original_columns']:,} columns",
        f"- Cleaned dimensions: {cleaning['rows_after_cleaning']:,} rows × {cleaning['columns_after_cleaning']:,} columns",
        f"- Duplicate rows removed: {cleaning['duplicate_rows_removed']:,}",
        f"- Rows removed because a required numeric measure was missing: {cleaning['rows_removed_for_missing_core_measures']:,}",
        "- Numeric fields converted to numeric data types; date fields parsed where available.",
        "- Fully duplicated rows were removed. Other missing values were retained and should be reviewed before analyses that use those fields.",
        "- Negative sales or quantity values, if present, were retained for investigation rather than automatically deleted.",
        "",
        "### Missing values before cleaning",
    ]
    for col, count in cleaning["missing_values_before_cleaning"].items():
        lines.append(f"- {col}: {int(count):,}")

    lines += [
        "",
        "## 2. Summary statistics",
        f"- Total sales: **{money(total_sales)}**",
        f"- Total profit: **{money(total_profit)}**",
        f"- Total quantity: **{total_quantity:,.0f}**",
        f"- Average discount: **{avg_discount:.2%}**",
        f"- Overall profit margin: **{profit_margin:.2f}%**",
        f"- Correlation between discount and profit: **{corr:.3f}**",
        "",
        "### Numeric summary",
        df[["sales", "profit", "quantity", "discount"]].describe().round(2).to_markdown(),
        "",
        "## 3. Evidence-based insights",
    ]

    insight_no = 1
    if "region" in df.columns:
        by_region = df.groupby("region")[["sales", "profit"]].sum()
        top_sales_region = by_region["sales"].idxmax()
        top_profit_region = by_region["profit"].idxmax()
        lines.append(
            f"{insight_no}. **Regional performance:** {top_sales_region} has the highest total sales "
            f"({money(by_region.loc[top_sales_region, 'sales'])}); {top_profit_region} has the highest "
            f"total profit ({money(by_region.loc[top_profit_region, 'profit'])}). "
            "See `01_region_sales_profit.png`."
        )
        insight_no += 1

    if "category" in df.columns:
        by_cat = df.groupby("category")[["sales", "profit"]].sum()
        top_cat = by_cat["sales"].idxmax()
        low_profit_cat = by_cat["profit"].idxmin()
        lines.append(
            f"{insight_no}. **Category performance:** {top_cat} generates the highest sales "
            f"({money(by_cat.loc[top_cat, 'sales'])}). {low_profit_cat} has the lowest total category "
            f"profit ({money(by_cat.loc[low_profit_cat, 'profit'])}). "
            "Sales leadership and profit leadership should be evaluated separately. "
            "See `02_category_sales_profit.png`."
        )
        insight_no += 1

    lines.append(
        f"{insight_no}. **Discount and profitability:** the record-level correlation between discount "
        f"and profit is {corr:.3f}. This measures association, not causation. "
        "Check `04_discount_vs_profit.png` and compare discount bands before changing pricing."
    )
    insight_no += 1

    lines += [
        "",
        "## 4. Unexpected result to investigate",
        f"- {len(negative_profit):,} records ({negative_share:.1f}% of cleaned records) have negative profit.",
        "- These may reflect genuinely unprofitable transactions, heavy discounts, returns/adjustments, or data issues. "
        "Inspect the affected products, regions, discounts, and order details before deciding.",
    ]

    if "sub category" in df.columns:
        sub = df.groupby("sub category")["profit"].sum().sort_values()
        lines.append(
            f"- Lowest-profit sub-category: **{sub.index[0]}** ({money(sub.iloc[0])}). "
            "Review its discounting, costs, and sales mix."
        )

    lines += [
        "",
        "## 5. Practical recommendations",
        "1. **Review discount strategy:** compare profit margin and order volume across discount levels; "
        "set discount limits only after checking product-level margins and customer response.",
        "2. **Focus on profitable growth:** use the regional and category charts to prioritize areas with "
        "strong profit, while investigating high-sales/low-profit areas before increasing promotions.",
        "",
        "Additional data that would strengthen these recommendations: product cost, returns, shipping cost, "
        "promotion/campaign details, customer acquisition cost, and inventory availability.",
        "",
        "## 6. Limitations and reflection",
        "- Findings describe patterns in the provided dataset and do not prove cause and effect.",
        "- The dataset may not include costs beyond recorded profit, returns, or marketing expenses.",
        "- Dataset versions can differ; all figures in this report are generated from the CSV used in this run.",
        "- Analysis choice reflection: duplicate rows were removed, while negative-profit records were retained. "
        "This avoids hiding potentially meaningful business losses; it also means unusual records need follow-up validation.",
        "",
        "## Charts",
        "- `charts/01_region_sales_profit.png`",
        "- `charts/02_category_sales_profit.png`",
        "- `charts/03_monthly_trend.png` (when order dates are available)",
        "- `charts/04_discount_vs_profit.png`",
        "- `charts/05_sales_distribution.png`",
        "- `charts/06_profit_by_subcategory.png` (when sub-category is available)",
        "",
    ]

    (OUTPUT_DIR / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = find_dataset()
    print(f"Loading dataset: {dataset_path}")
    df, cleaning = load_and_clean(dataset_path)

    if df.empty:
        raise ValueError("No rows remain after cleaning. Check the CSV and required columns.")

    # Save prepared data and numeric summary.
    df.to_csv(OUTPUT_DIR / "cleaned_superstore.csv", index=False)
    df[["sales", "profit", "quantity", "discount"]].describe().to_csv(
        OUTPUT_DIR / "summary_statistics.csv"
    )

    make_charts(df)
    build_report(df, cleaning, dataset_path)

    print("\nAnalysis completed successfully.")
    print(f"Cleaned rows: {len(df):,}")
    print(f"Total sales: ${df['sales'].sum():,.2f}")
    print(f"Total profit: ${df['profit'].sum():,.2f}")
    print(f"Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
