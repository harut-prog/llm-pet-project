from datetime import UTC, datetime, timedelta

from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.sdk import DAG
from kubernetes import client as k8s
from kubernetes.client import V1EnvFromSource, V1SecretEnvSource

# Spark один раз считает статистики по корпусу; CPU-поды строят три shortlist из этих статистик.
# Лимит CPU-пода оставлен по прежнему замеру RSS на 300 запросах: 1 347 МБ.
MEMORY_LIMIT = "2Gi"
MEMORY_REQUEST = "1Gi"

S3_SECRET_ENV = [V1EnvFromSource(secret_ref=V1SecretEnvSource(name="s3-credentials"))]

ENV = {
    "MLFLOW_TRACKING_URI": "http://mlflow.llmops.svc.cluster.local:5000",
    "S3_ENDPOINT": "http://rustfs.llmops.svc.cluster.local:9000",
    "MLFLOW_S3_ENDPOINT_URL": "http://rustfs.llmops.svc.cluster.local:9000",
}


def bm25_task(task_id: str, part: str, queries: int, k: int = 20) -> KubernetesPodOperator:
    return KubernetesPodOperator(
        task_id=task_id,
        name=f"msmarco-bm25-{part}",
        namespace="llmops",
        in_cluster=True,
        image="llmops-api:dev",
        cmds=["python", "-m", "llmproject.msmarco_bm25"],
        arguments=["--s3", "--part", part, "--k", str(k), "--queries", str(queries)],
        env_vars=ENV,
        env_from=S3_SECRET_ENV,
        container_resources=k8s.V1ResourceRequirements(
            requests={"cpu": "1", "memory": MEMORY_REQUEST},
            limits={"cpu": "2", "memory": MEMORY_LIMIT},
        ),
        get_logs=True,
        startup_timeout_seconds=300,
        execution_timeout=timedelta(minutes=90),
        on_finish_action="delete_pod",
    )


def spark_corpus_stats_task() -> KubernetesPodOperator:
    return KubernetesPodOperator(
        task_id="spark_corpus_stats",
        name="msmarco-corpus-stats",
        namespace="llmops",
        in_cluster=True,
        image="llmops-spark:corpus-stats",
        cmds=["/opt/spark/bin/spark-submit"],
        arguments=["/opt/app/src/llmproject/msmarco_corpus_stats.py"],
        env_vars={"S3_ENDPOINT": ENV["S3_ENDPOINT"]},
        env_from=S3_SECRET_ENV,
        container_resources=k8s.V1ResourceRequirements(
            requests={"cpu": "2", "memory": "3Gi"},
            limits={"cpu": "2", "memory": "4Gi"},
        ),
        get_logs=True,
        startup_timeout_seconds=300,
        execution_timeout=timedelta(minutes=90),
        on_finish_action="delete_pod",
    )


# pilot (1–300) и holdout (301–600) — два среза dev; dl19 — 43 оценённых запроса.
with DAG("msmarco_pipeline", start_date=datetime(2026, 1, 1, tzinfo=UTC),
         schedule=None, catchup=False, max_active_runs=1):
    stats = spark_corpus_stats_task()
    for part, queries in (("pilot", 300), ("holdout", 300), ("dl19", 200)):
        stats >> bm25_task(f"bm25_{part}", part, queries)
