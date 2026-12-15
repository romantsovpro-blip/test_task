import argparse
import logging
import re
from datetime import datetime
from functools import reduce

from pyspark.sql import functions as F

from common import create_spark, read_table, publish_table


logger = logging.getLogger(__name__)


def parse_date(column_name):
    """Распознавание даты в заголовке столбца."""

    for date_format in ("%m/%d/%y", "%m.%d.%Y"):
        try:
            return datetime.strptime(
                column_name, date_format
            ).date()
        except ValueError:
            continue

    return None


def transform_year(spark, year):
    """Преобразование годовой RAW-таблицы."""

    df = read_table(spark, "raw", f"covid_{year}")

    date_columns = {
        column: parse_date(column)
        for column in df.columns
        if parse_date(column) is not None
    }

    if not date_columns:
        raise ValueError(f"No date columns found for {year}")

    # Нормализация названий географических полей
    df = df.withColumnRenamed(
        "Country/Region", "country"
    ).withColumnRenamed(
        "Province/State", "province"
    )

    # Преобразование широкого формата в длинный
    df = df.unpivot(
    ids=["country", "province"],
    values=[
        F.col(f"`{column}`")
        for column in date_columns
    ],
    variableColumnName="source_date",
    valueColumnName="source_value",
    )

    # Преобразование форматов дат
    date_mapping = F.create_map(
        *[
            item
            for column, report_date in date_columns.items()
            for item in (
                F.lit(column),
                F.lit(report_date.isoformat()),
            )
        ]
    )

    df = df.withColumn(
        "report_date",
        F.element_at(
            date_mapping, F.col("source_date")
        ).cast("date"),
    )

    # Некорректные числовые значения сохраняем как NULL
    df = df.withColumn(
        "cumulative_cases",
        F.when(
            F.trim(F.col("source_value")).rlike(r"^[0-9]+$"),
            F.trim(F.col("source_value")).cast("long"),
        ),
    )

    return df.select(
        F.trim(F.col("country")).alias("country"),
        F.when(
            F.trim(F.col("province")) != "",
            F.trim(F.col("province")),
        ).alias("province"),
        "report_date",
        "cumulative_cases",
    )


def build_stage(years):
    """Формирование единой таблицы STAGE."""

    spark = create_spark("BuildCovidStage")

    try:
        frames = [
            transform_year(spark, year)
            for year in years
        ]

        stage_df = reduce(
            lambda left, right: left.unionByName(right),
            frames,
        ).cache()

        row_count = stage_df.count()

        invalid_count = stage_df.filter(
            F.col("cumulative_cases").isNull()
        ).count()

        duplicate_count = (
            stage_df
            .groupBy("country", "province", "report_date")
            .count()
            .filter(F.col("count") > 1)
            .count()
        )

        logger.info("STAGE rows: %s", row_count)
        logger.info("Missing or invalid values: %s", invalid_count)
        logger.info("Duplicate keys: %s", duplicate_count)

        if row_count == 0:
            raise ValueError("STAGE dataset is empty")

        if duplicate_count > 0:
            raise ValueError("Duplicate STAGE keys detected")

        publish_table(stage_df, "stage", "covid_daily")

        logger.info("STAGE successfully published")

    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    build_stage(args.years)