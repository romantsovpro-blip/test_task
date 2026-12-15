import logging

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from common import create_spark, read_table, publish_tables


logger = logging.getLogger(__name__)


def calculate_daily_cases(df):
    """Расчёт дневного прироста заболевших."""

    window = (
        Window
        .partitionBy("country", "province")
        .orderBy("report_date")
    )

    df = (
        df
        .withColumn(
            "previous_cases",
            F.lag("cumulative_cases").over(window),
        )
        .withColumn(
            "row_number",
            F.row_number().over(window),
        )
        .withColumn(
            "daily_cases",
            F.when(
                F.col("row_number") == 1,
                F.col("cumulative_cases"),
            ).otherwise(
                F.col("cumulative_cases")
                - F.col("previous_cases")
            ),
        )
        .withColumn(
            "year",
            F.year("report_date"),
        )
        .withColumn(
            "month",
            F.month("report_date"),
        )
    )

    return df


def build_monthly(df):
    """Агрегация количества заболевших по месяцам."""

    return (
        df
        .groupBy(
            "country",
            "province",
            "year",
            "month",
        )
        .agg(
            F.sum("daily_cases").alias("cases"),
            F.count("*").alias("days_count"),
            F.count(
                F.when(
                    F.col("daily_cases").isNull(), 1
                )
            ).alias("missing_days"),
        )
    )


def build_yearly(monthly_df):
    """Агрегация месячной статистики по годам."""

    return (
        monthly_df
        .groupBy(
            "country",
            "province",
            "year",
        )
        .agg(
            F.sum("cases").alias("cases"),
            F.sum("days_count").alias("days_count"),
            F.sum("missing_days").alias("missing_days"),
        )
    )


def build_mart():
    """Формирование и публикация аналитических витрин."""

    spark = create_spark("BuildCovidMart")

    try:
        stage_df = read_table(
            spark, "stage", "covid_daily"
        )

        daily_df = calculate_daily_cases(stage_df).cache()

        daily_count = daily_df.count()

        if daily_count == 0:
            raise ValueError("STAGE dataset is empty")

        negative_count = daily_df.filter(
            F.col("daily_cases") < 0
        ).count()

        missing_count = daily_df.filter(
            F.col("daily_cases").isNull()
        ).count()

        monthly_df = build_monthly(daily_df).cache()
        yearly_df = build_yearly(monthly_df).cache()

        logger.info("Daily records: %s", daily_count)
        logger.info("Negative corrections: %s", negative_count)
        logger.info("Missing daily values: %s", missing_count)
        logger.info("Monthly records: %s", monthly_df.count())
        logger.info("Yearly records: %s", yearly_df.count())

        publish_tables([
            (monthly_df, "mart", "covid_monthly"),
            (yearly_df, "mart", "covid_yearly"),
        ])

        logger.info("MART successfully published")

    finally:
        spark.stop()


if __name__ == "__main__":
    build_mart()