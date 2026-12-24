from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data"

# Kaggle dataset files
FILES = [
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
    "sample_submission.csv"
]

def validate_dataset():
    print("=" * 70)
    print("DEMANDIQ - DATASET VALIDATION")
    print("=" * 70)

    if not DATA_DIR.exists():
        print(f"ERROR: Dataset folder not found: {DATA_DIR}")
        return

    summary = []

    for filename in FILES:
        file_path = DATA_DIR / filename

        print(f"\n{'=' * 70}")
        print(f"FILE: {filename}")
        print("=" * 70)

        if not file_path.exists():
            print(f"ERROR: {filename} is missing!")
            continue

        try:
            df = pd.read_csv(file_path, low_memory=False)

            print(f"Rows: {len(df):,}")
            print(f"Columns: {len(df.columns)}")
            print(f"Memory Usage: {df.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB")

            print("\nColumn Names:")
            print(df.columns.tolist())

            print("\nData Types:")
            print(df.dtypes)

            print("\nMissing Values:")
            print(df.isnull().sum())

            print(f"\nDuplicate Rows: {df.duplicated().sum():,}")

            print("\nFirst 5 Records:")
            print(df.head())

            # Additional checks for date columns
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                print("\nDate Range:")
                print("Start:", df["date"].min())
                print("End:  ", df["date"].max())

            # Additional checks for sales data
            if filename == "train.csv" and "sales" in df.columns:
                print("\nSales Statistics:")
                print(df["sales"].describe())

                print("\nZero Sales Records:", (df["sales"] == 0).sum())
                print("Negative Sales Records:", (df["sales"] < 0).sum())

                print("\nUnique Stores:", df["store_nbr"].nunique())
                print("Unique Product Families:", df["family"].nunique())

            if filename == "test.csv":
                if "store_nbr" in df.columns:
                    print("\nUnique Stores:", df["store_nbr"].nunique())

                if "family" in df.columns:
                    print("Unique Product Families:", df["family"].nunique())

            # Save summary information
            summary.append({
                "file_name": filename,
                "row_count": len(df),
                "column_count": len(df.columns),
                "duplicate_rows": int(df.duplicated().sum()),
                "missing_values": int(df.isnull().sum().sum()),
                "memory_mb": round(
                    df.memory_usage(deep=True).sum() / (1024 ** 2), 2
                )
            })

        except Exception as error:
            print(f"ERROR while reading {filename}: {error}")

    # Save dataset profile
    if summary:
        summary_df = pd.DataFrame(summary)
        output_path = OUTPUT_DIR / "dataset_profile.csv"
        summary_df.to_csv(output_path, index=False)

        print("\n" + "=" * 70)
        print("DATASET VALIDATION COMPLETED")
        print("=" * 70)

        print(summary_df.to_string(index=False))
        print(f"\nProfile saved to: {output_path}")

    else:
        print("\nNo dataset files were successfully processed.")


if __name__ == "__main__":
    validate_dataset()