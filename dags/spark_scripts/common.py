import os
import logging
from uuid import uuid4

import psycopg2
from psycopg2 import sql
from pyspark.sql import SparkSession


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_spark(app_name):
    """Создание SparkSession."""

    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.jars", "/opt/spark/jars/postgresql-42.7.0.jar")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


def get_postgres_config():
    """Получение параметров подключения из окружения."""

    return {
        "host": os.environ["POSTGRES_HOST"],
        "port": int(os.environ["POSTGRES_PORT"]),
        "dbname": os.environ["POSTGRES_DB"],
        "user": os.environ["POSTGRES_USER"],
        "password": os.environ["POSTGRES_PASSWORD"],
    }


def get_postgres_connection():
    """Создание подключения к PostgreSQL."""

    return psycopg2.connect(**get_postgres_config())


def get_jdbc_options():
    """Формирование параметров JDBC."""

    config = get_postgres_config()

    return {
        "url": (
            f"jdbc:postgresql://{config['host']}:"
            f"{config['port']}/{config['dbname']}"
        ),
        "user": config["user"],
        "password": config["password"],
        "driver": "org.postgresql.Driver",
    }


def read_table(spark, schema, table):
    """Чтение таблицы PostgreSQL через JDBC."""

    logger.info("Reading table %s.%s", schema, table)

    return (
        spark.read
        .format("jdbc")
        .options(**get_jdbc_options())
        .option("dbtable", f"{schema}.{table}")
        .load()
    )


def publish_tables(tables):
    """
    Атомарная публикация одной или нескольких таблиц.

    tables:
        список кортежей (DataFrame, schema, table).
    """

    staged_tables = []
    connection = get_postgres_connection()

    try:
        # Загрузка данных в промежуточные таблицы
        for df, schema, table in tables:

            staging_table = f"_load_{uuid4().hex}"

            staged_tables.append(
                (schema, table, staging_table)
            )

            logger.info(
                "Loading %s.%s into %s",
                schema,
                table,
                staging_table,
            )

            (
                df.write
                .format("jdbc")
                .options(**get_jdbc_options())
                .option("dbtable", f"{schema}.{staging_table}")
                .mode("errorifexists")
                .save()
            )

        # Публикация всех таблиц в одной транзакции
        with connection:
            with connection.cursor() as cursor:

                for schema, table, staging_table in staged_tables:

                    cursor.execute(
                        sql.SQL("DROP TABLE IF EXISTS {}.{}").format(
                            sql.Identifier(schema),
                            sql.Identifier(table),
                        )
                    )

                    cursor.execute(
                        sql.SQL(
                            "ALTER TABLE {}.{} RENAME TO {}"
                        ).format(
                            sql.Identifier(schema),
                            sql.Identifier(staging_table),
                            sql.Identifier(table),
                        )
                    )

        logger.info("All tables published successfully")

    except Exception:
        connection.rollback()
        logger.exception("Table publication failed")
        raise

    finally:
        # Удаление оставшихся промежуточных таблиц
        try:
            with connection:
                with connection.cursor() as cursor:

                    for schema, _, staging_table in staged_tables:

                        cursor.execute(
                            sql.SQL(
                                "DROP TABLE IF EXISTS {}.{}"
                            ).format(
                                sql.Identifier(schema),
                                sql.Identifier(staging_table),
                            )
                        )

        except Exception:
            logger.exception("Staging tables cleanup failed")

        finally:
            connection.close()


def publish_table(df, schema, table):
    """Атомарная публикация одной таблицы."""

    publish_tables([(df, schema, table)])