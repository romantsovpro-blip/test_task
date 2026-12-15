import argparse
import logging
from pathlib import Path

from common import create_spark, publish_table


logger = logging.getLogger(__name__)

DATA_DIR = Path("/usr/local/airflow/data")


def load_raw(year: int):
    """Загрузка исходных данных за указанный год в RAW."""

    input_path = DATA_DIR / f"raw_{year}.csv"
    target_table = f"covid_{year}"

    if not input_path.is_file():
        raise FileNotFoundError(f"Source file not found: {input_path}")

    spark = create_spark(f"LoadRaw_{year}")

    try:
        df = (
            spark.read
            .option("header", "true")
            .option("delimiter", ";")
            .option("inferSchema", "false")
            .option("mode", "FAILFAST")
            .csv(str(input_path))
        )

        row_count = df.count()

        if row_count == 0:
            raise ValueError(f"Source file is empty: {input_path}")

        logger.info(
            "Source: %s | Rows: %s | Columns: %s",
            input_path.name,
            row_count,
            len(df.columns),
        )

        publish_table(df, "raw", target_table)

        logger.info(
            "Successfully loaded %s rows into raw.%s",
            row_count,
            target_table,
        )

    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load yearly COVID data into RAW"
    )

    parser.add_argument("--year", type=int, required=True)

    args = parser.parse_args()

    load_raw(args.year)