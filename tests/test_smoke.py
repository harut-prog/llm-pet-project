import base64
import json
import subprocess
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import boto3
import pytest
from botocore.config import Config

pytestmark = pytest.mark.integrations


def kubectl(*args):
    return subprocess.run(
        ["kubectl", "--context", "kind-llm-recs", "-n", "llmops", *args],
        check=True, capture_output=True, text=True, timeout=60,
    ).stdout.strip()


def request(host, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(f"http://127.0.0.1{path}", data=data, headers={
        "Host": host, "Content-Type": "application/json",
    })
    with build_opener(ProxyHandler({})).open(req, timeout=30) as response:
        return response.read()


@pytest.mark.parametrize(("host", "path"), [
    ("mlflow.localhost", "/health"),
    ("airflow.localhost", "/api/v2/monitor/health"),
    ("grafana.localhost", "/api/health"),
    ("langfuse.localhost", "/api/public/health"),
])
def test_health(host, path):
    body = request(host, path)
    assert body
    if host == "airflow.localhost":
        health = json.loads(body)
        for component in ("metadatabase", "scheduler", "dag_processor"):
            assert health[component]["status"] == "healthy", health


@pytest.mark.parametrize("database", ["airflow", "mlflow", "langfuse"])
def test_postgres_service_login(database):
    # Read the password inside the pod; never put it in command output or arguments.
    result = kubectl("exec", "statefulset/postgres", "--", "sh", "-ec",
                     f'export PGPASSWORD="${{{database.upper()}_PASSWORD}}"; '
                     f'psql -h postgres -U {database} -d {database} -v ON_ERROR_STOP=1 -tAc "SELECT 1"')
    assert result == "1"


def test_clickhouse_query():
    result = kubectl("exec", "statefulset/clickhouse", "--", "sh", "-ec",
                     'clickhouse-client --user "$CLICKHOUSE_USER" --password "$CLICKHOUSE_PASSWORD" '
                     '--database "$CLICKHOUSE_DB" --query "SELECT 1"')
    assert result == "1"


def test_s3_roundtrip():
    secret = json.loads(kubectl("get", "secret", "s3-credentials", "-o", "json"))["data"]
    s3 = boto3.client(
        "s3", endpoint_url="http://127.0.0.1", region_name="us-east-1",
        aws_access_key_id=base64.b64decode(secret["AWS_ACCESS_KEY_ID"]).decode(),
        aws_secret_access_key=base64.b64decode(secret["AWS_SECRET_ACCESS_KEY"]).decode(),
        config=Config(
            s3={"addressing_style": "path"}, proxies={},
            connect_timeout=5, read_timeout=15, retries={"max_attempts": 1},
        ),
    )

    def ingress_host(request, **kwargs):
        # Sign the same Host that Traefik uses to route to RustFS; bypass DNS.
        request.headers["Host"] = "s3.localhost"

    s3.meta.events.register("before-sign.s3", ingress_host)
    for bucket in ("dvc", "mlflow-artifacts", "langfuse-events"):
        s3.head_bucket(Bucket=bucket)
    key = f"smoke/{uuid4().hex}.txt"
    try:
        s3.put_object(Bucket="dvc", Key=key, Body=b"llmops smoke")
        response = s3.get_object(Bucket="dvc", Key=key)
        with response["Body"] as body:
            assert body.read() == b"llmops smoke"
    finally:
        s3.delete_object(Bucket="dvc", Key=key)


def test_mlflow_run():
    def api(method, payload):
        return json.loads(request("mlflow.localhost", f"/api/2.0/mlflow/{method}", payload))

    experiment = api("experiments/create", {"name": f"smoke-{uuid4().hex}"})["experiment_id"]
    run_id = None
    try:
        run_id = api("runs/create", {"experiment_id": experiment})["run"]["info"]["run_id"]
        api("runs/log-metric", {"run_id": run_id, "key": "smoke", "value": 1.0, "timestamp": 0, "step": 0})
        run = json.loads(request("mlflow.localhost", f"/api/2.0/mlflow/runs/get?run_id={run_id}"))["run"]
        assert any(m["key"] == "smoke" and m["value"] == 1.0 for m in run["data"]["metrics"])
    finally:
        if run_id:
            api("runs/delete", {"run_id": run_id})
        api("experiments/delete", {"experiment_id": experiment})
