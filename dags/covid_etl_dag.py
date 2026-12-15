import re
from pathlib import Path
from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.providers.apache.spark.operators.spark_submit import (
    SparkSubmitOperator,
)


DATA_DIR = Path("/usr/local/airflow/data")
SCRIPTS_DIR = "/usr/local/airflow/dags/spark_scripts"

POSTGRES_ENV = {
    "POSTGRES_HOST": "{{ conn.postgres_dwh.host }}",
    "POSTGRES_PORT": "{{ conn.postgres_dwh.port }}",
    "POSTGRES_DB": "{{ conn.postgres_dwh.schema }}",
    "POSTGRES_USER": "{{ conn.postgres_dwh.login }}",
    "POSTGRES_PASSWORD": "{{ conn.postgres_dwh.password }}",
}

DEFAULT_ARGS = {
    "owner": "data_engineering",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


@dag(
    dag_id="covid_etl",
    description="COVID cases ETL: RAW -> STAGE -> MART",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=2,
    default_args=DEFAULT_ARGS,
    tags=["covid", "etl", "spark", "postgres"],
)
def covid_etl():

    @task
    def discover_years():
        """Определение доступных годов по исходным файлам."""

        years = set()

        for file in DATA_DIR.glob("raw_*.csv"):
            match = re.fullmatch(
                r"raw_(\d{4})\.csv", file.name
            )

            if match:
                years.add(int(match.group(1)))

        if not years:
            raise ValueError("No source CSV files found")

        return sorted(years)

    @task
    def prepare_raw_arguments(years):
        """Подготовка аргументов для динамических RAW-задач."""

        return [
            ["--year", str(year)]
            for year in years
        ]

    @task
    def prepare_stage_arguments(years):
        """Подготовка аргументов для STAGE."""

        return ["--years", *map(str, years)]

    years = discover_years()

    raw_arguments = prepare_raw_arguments(years)
    stage_arguments = prepare_stage_arguments(years)

    load_raw = SparkSubmitOperator.partial(
        task_id="load_raw",
        application=f"{SCRIPTS_DIR}/load_raw.py",
        conn_id="spark_default",
        env_vars=POSTGRES_ENV,
        verbose=False,
        max_active_tis_per_dag=2,
    ).expand(
        application_args=raw_arguments,
    )

    build_stage = SparkSubmitOperator(
        task_id="build_stage",
        application=f"{SCRIPTS_DIR}/build_stage.py",
        application_args=stage_arguments,
        conn_id="spark_default",
        env_vars=POSTGRES_ENV,
        verbose=False,
    )

    build_mart = SparkSubmitOperator(
        task_id="build_mart",
        application=f"{SCRIPTS_DIR}/build_mart.py",
        conn_id="spark_default",
        env_vars=POSTGRES_ENV,
        verbose=False,
    )

    load_raw >> build_stage >> build_mart


covid_etl()