#!/usr/bin/env bash
set -euo pipefail
CLUSTER=${CLUSTER:-llm-recs}
export MSYS_NO_PATHCONV=1

cd "$(dirname "$0")/.."

echo "== кластер $CLUSTER"
kind get clusters | grep -qx "$CLUSTER" || kind create cluster --name "$CLUSTER" --config platform/kind-config.yaml
kubectl config use-context "kind-$CLUSTER" >/dev/null

kubectl apply -f platform/namespaces.yaml

echo "== готовые Secrets"
kubectl -n llmops get secret postgres-credentials s3-credentials clickhouse-credentials \
  mlflow-credentials airflow-metadata langfuse-credentials \
  redis-credentials grafana-credentials >/dev/null

echo "== локальный образ MLflow"
docker image inspect llmops-mlflow:dev >/dev/null 2>&1 || \
  docker build -f platform/Dockerfile.mlflow -t llmops-mlflow:dev .

echo "== сборка Spark для статистик корпуса MS MARCO"
docker build -f platform/Dockerfile.spark -t llmops-spark:corpus-stats .

echo "== сборка API и BM25-подов"
docker build -f platform/Dockerfile.api -t llmops-api:dev .

echo "== образы, скачанные заранее (docker pull), кладём прямо в узел"
# kind load docker-image падает на мультиплатформенных образах, если Docker Desktop хранит их в containerd
# ("content digest ... not found"), поэтому через архив одной платформы
ARCH=$(docker version --format '{{.Server.Arch}}')
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
ARCHIVE="$TMP/image.tar"
if command -v cygpath >/dev/null 2>&1; then
  ARCHIVE=$(cygpath -w "$ARCHIVE")
fi
for img in llmops-mlflow:dev llmops-api:dev postgres:17.2-alpine apache/airflow:3.3.2 rustfs/rustfs:1.0.7 clickhouse/clickhouse-server:26.9-alpine apache/spark:4.0.1-python3 grafana/grafana:13.2.2-distroless llmops-spark:corpus-stats; do
  if docker image inspect "$img" >/dev/null 2>&1; then
    docker save --platform "linux/$ARCH" "$img" -o "$ARCHIVE"
    kind load image-archive "$ARCHIVE" --name "$CLUSTER" >/dev/null
    echo "  $img"
  fi
done
rm -rf "$TMP"

echo "== PostgreSQL, S3, ClickHouse"
kubectl apply -f platform/postgres.yaml -f platform/s3.yaml -f platform/clickhouse.yaml
kubectl -n llmops rollout status statefulset/postgres --timeout=15m
kubectl -n llmops rollout status deployment/rustfs --timeout=15m
kubectl -n llmops rollout status statefulset/clickhouse --timeout=15m

echo "== DAG, Spark RBAC, MLflow, Airflow"
kubectl -n llmops create configmap airflow-dags --from-file=dags/ \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f platform/spark-rbac.yaml -f platform/mlflow.yaml -f platform/airflow.yaml
kubectl -n llmops rollout status deployment/mlflow deployment/airflow --timeout=15m

echo "== Traefik, Prometheus и Grafana"
helm repo add traefik https://traefik.github.io/charts >/dev/null 2>&1 || true
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null 2>&1 || true
helm repo add metrics-server https://kubernetes-sigs.github.io/metrics-server/ >/dev/null 2>&1 || true
helm repo add langfuse https://langfuse.github.io/langfuse-k8s >/dev/null
helm repo update traefik prometheus-community metrics-server langfuse
kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -
# Secret привязан к namespace: Grafana читает его из monitoring, а исходный хранится в llmops.
kubectl -n llmops get secret grafana-credentials -o json | \
  python -c 'import json,sys; s=json.load(sys.stdin); print(json.dumps({"apiVersion":"v1","kind":"Secret","metadata":{"name":"grafana-credentials","namespace":"monitoring"},"type":s["type"],"data":s["data"]}))' | \
  kubectl apply -f -
helm upgrade --install metrics-server metrics-server/metrics-server --version 3.14.0 \
  -n kube-system -f platform/metrics-server-values.yaml --wait --timeout 5m
helm upgrade --install traefik traefik/traefik --version 41.6.0 \
  -n traefik --create-namespace -f platform/traefik-values.yaml --wait --timeout 5m
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack --version 91.5.2 \
  -n monitoring --create-namespace -f platform/monitoring-values.yaml --wait --timeout 15m
kubectl wait --for=condition=Established crd/servicemonitors.monitoring.coreos.com --timeout=180s
kubectl apply -f platform/ingress.yaml

echo "== ждём поды"
kubectl -n monitoring rollout status deploy/monitoring-grafana --timeout=15m

echo "== бакеты в S3"
S3_KEY=$(kubectl -n llmops get secret s3-credentials -o jsonpath='{.data.AWS_ACCESS_KEY_ID}' | base64 -d)
S3_SECRET=$(kubectl -n llmops get secret s3-credentials -o jsonpath='{.data.AWS_SECRET_ACCESS_KEY}' | base64 -d)
for bucket in dvc mlflow-artifacts langfuse-events; do
  BUCKET_READY=false
  for i in $(seq 1 30); do
    code=$(curl --noproxy '*' --resolve s3.localhost:80:127.0.0.1 \
      --connect-timeout 5 --max-time 15 -s -o /dev/null -w '%{http_code}' \
      -X PUT --aws-sigv4 "aws:amz:us-east-1:s3" \
      --user "$S3_KEY:$S3_SECRET" "http://s3.localhost/$bucket") || code=000
    case $code in 200|204|409) echo "бакет $bucket есть ($code)"; BUCKET_READY=true; break ;; esac
    sleep 2
  done
  test "$BUCKET_READY" = true || { echo "Ошибка: бакет $bucket не создан" >&2; exit 1; }
  curl --noproxy '*' --resolve s3.localhost:80:127.0.0.1 \
    --connect-timeout 5 --max-time 15 -fsSI --aws-sigv4 "aws:amz:us-east-1:s3" \
    --user "$S3_KEY:$S3_SECRET" "http://s3.localhost/$bucket" >/dev/null
done

echo "== Airflow Variables"
kubectl -n llmops exec deploy/airflow -- airflow variables set s3_access_key "$S3_KEY" >/dev/null
kubectl -n llmops exec deploy/airflow -- airflow variables set s3_secret_key "$S3_SECRET" >/dev/null

unset S3_KEY S3_SECRET

echo "== Langfuse"
helm upgrade --install langfuse langfuse/langfuse --version 2.3.0 \
  -n llmops -f platform/langfuse-values.yaml --wait --timeout 15m

echo
echo "Готово:  http://mlflow.localhost  http://airflow.localhost  http://grafana.localhost"
echo "         http://langfuse.localhost http://s3-console.localhost/rustfs/console/index.html"
