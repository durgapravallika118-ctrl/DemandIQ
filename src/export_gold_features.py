
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dotenv import load_dotenv
from databricks import sql

# Load Databricks credentials
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Configuration
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "sales_features_gold.parquet"
BATCH_SIZE = 100_000
TABLE_NAME = "workspace.gold.sales_features_gold"

connection = None
cursor = None
writer = None

try:
    print("=" * 65)
    print("DEMANDIQ - GOLD FEATURE EXPORT")
    print("=" * 65)

    connection = sql.connect(
        server_hostname=os.getenv("DATABRICKS_SERVER_HOSTNAME"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_ACCESS_TOKEN")
    )

    cursor = connection.cursor()

    # Verify expected record count
    cursor.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
    expected_rows = cursor.fetchone()[0]
    print(f"Expected records: {expected_rows:,}")

    # Retrieve all Gold features
    cursor.execute(f"SELECT * FROM {TABLE_NAME}")

    columns = [description[0] for description in cursor.description]
    print(f"Columns: {len(columns)}")
    print(f"Output: {OUTPUT_FILE}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    batch_number = 0

    while True:
        rows = cursor.fetchmany(BATCH_SIZE)

        if not rows:
            break

        batch_number += 1

        dataframe = pd.DataFrame(
            [tuple(row) for row in rows],
            columns=columns
        )

        table = pa.Table.from_pandas(
            dataframe,
            preserve_index=False
        )

        if writer is None:
            writer = pq.ParquetWriter(
                OUTPUT_FILE,
                table.schema,
                compression="snappy"
            )

        else:
            table = table.cast(writer.schema)

        writer.write_table(table)

        total_rows += len(rows)

        print(
            f"Batch {batch_number}: "
            f"{len(rows):,} rows | "
            f"Total: {total_rows:,}"
        )

    if writer is not None:
        writer.close()
        writer = None

    print("\nEXPORT COMPLETED")
    print(f"Expected rows: {expected_rows:,}")
    print(f"Exported rows: {total_rows:,}")

    if total_rows != expected_rows:
        raise ValueError("Export row count does not match Gold table!")

    print(f"File size: {OUTPUT_FILE.stat().st_size / (1024**2):.2f} MB")
    print("GOLD DATA EXPORT VERIFIED")

except Exception as error:
    print("\nEXPORT FAILED:", str(error))
    raise

finally:
    if writer is not None:
        writer.close()

    if cursor is not None:
        cursor.close()

    if connection is not None:
        connection.close()
