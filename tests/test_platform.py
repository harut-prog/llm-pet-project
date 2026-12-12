from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "platform"
MANIFESTS = [
    "namespaces.yaml", "postgres.yaml", "s3.yaml", "clickhouse.yaml",
    "mlflow.yaml", "airflow.yaml", "ingress.yaml",
]


@pytest.fixture(scope="module")
def resources():
    return [
        resource
        for name in MANIFESTS
        for resource in yaml.safe_load_all((PLATFORM / name).read_text(encoding="utf-8"))
        if resource
    ]


def test_yaml_files_parse():
    for path in PLATFORM.glob("*.yaml"):
        assert list(yaml.safe_load_all(path.read_text(encoding="utf-8"))), path


def test_workload_selectors_and_volumes(resources):
    claims = {(r["metadata"]["namespace"], r["metadata"]["name"])
              for r in resources if r["kind"] == "PersistentVolumeClaim"}
    for resource in resources:
        if resource["kind"] not in {"Deployment", "StatefulSet"}:
            continue
        spec = resource["spec"]
        template = spec["template"]
        namespace = resource["metadata"]["namespace"]
        assert spec["selector"]["matchLabels"].items() <= template["metadata"]["labels"].items()
        volumes = {v["name"]: v for v in template["spec"].get("volumes", [])}
        for volume in volumes.values():
            if "persistentVolumeClaim" in volume:
                assert (namespace, volume["persistentVolumeClaim"]["claimName"]) in claims
        for container in template["spec"]["containers"]:
            for mount in container.get("volumeMounts", []):
                assert mount["name"] in volumes


def test_service_selectors_and_ingress_ports(resources):
    workloads = [r for r in resources if r["kind"] in {"Deployment", "StatefulSet"}]
    services = {(r["metadata"]["namespace"], r["metadata"]["name"]): r
                for r in resources if r["kind"] == "Service"}
    # These services are rendered by Helm, outside the raw Kubernetes manifests.
    helm_services = {("monitoring", "monitoring-grafana"): {80}, ("llmops", "langfuse-web"): {3000}}
    for (namespace, name), service in services.items():
        assert any(
            w["metadata"]["namespace"] == namespace
            and service["spec"]["selector"].items() <= w["spec"]["template"]["metadata"]["labels"].items()
            for w in workloads
        ), name
    for ingress in resources:
        if ingress["kind"] != "Ingress":
            continue
        for rule in ingress["spec"]["rules"]:
            for path in rule["http"]["paths"]:
                backend = path["backend"]["service"]
                key = (ingress["metadata"]["namespace"], backend["name"])
                ports = helm_services[key] if key in helm_services else {
                    p["port"] for p in services[key]["spec"]["ports"]
                }
                assert backend["port"]["number"] in ports


def test_mlflow_uses_postgres_and_s3(resources):
    deployment = next(r for r in resources if r["kind"] == "Deployment" and r["metadata"]["name"] == "mlflow")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env = {e["name"]: e for e in container["env"]}
    assert "--artifacts-destination=s3://mlflow-artifacts" in container["command"]
    assert env["MLFLOW_S3_ENDPOINT_URL"]["value"] == "http://rustfs.llmops.svc.cluster.local:9000"
    assert env["MLFLOW_BACKEND_STORE_URI"]["valueFrom"]["secretKeyRef"] == {
        "name": "mlflow-credentials", "key": "uri",
    }


def test_langfuse_reuses_storage():
    values = yaml.safe_load((PLATFORM / "langfuse-values.yaml").read_text(encoding="utf-8"))
    for name in ("postgresql", "clickhouse", "s3"):
        assert values[name]["deploy"] is False
    assert values["clickhouse"]["cluster"]["enabled"] is False
    assert values["s3"]["bucket"] == "langfuse-events"
