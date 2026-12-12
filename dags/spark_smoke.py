from datetime import UTC, datetime, timedelta

from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.sdk import DAG

with DAG(
    dag_id="spark_smoke",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
):
    KubernetesPodOperator(
        task_id="spark_pi",
        name="spark-submit",
        namespace="llmops",
        in_cluster=True,
        service_account_name="spark",
        image="apache/spark:4.0.1-python3",
        cmds=["/opt/spark/bin/spark-submit"],
        arguments=[
            "--master", "k8s://https://kubernetes.default.svc:443",
            "--deploy-mode", "cluster",
            "--name", "airflow-spark-smoke",
            "--conf", "spark.kubernetes.namespace=llmops",
            "--conf", "spark.kubernetes.authenticate.driver.serviceAccountName=spark",
            "--conf", "spark.kubernetes.container.image=apache/spark:4.0.1-python3",
            "--conf", "spark.kubernetes.submission.waitAppCompletion=true",
            "--conf", "spark.executor.instances=1",
            "--conf", "spark.driver.memory=512m",
            "--conf", "spark.executor.memory=512m",
            "--conf", "spark.kubernetes.driver.request.cores=250m",
            "--conf", "spark.kubernetes.executor.request.cores=250m",
            "local:///opt/spark/examples/src/main/python/pi.py",
            "10",
        ],
        get_logs=True,
        startup_timeout_seconds=300,
        execution_timeout=timedelta(minutes=10),
        on_finish_action="delete_pod",
    )