#!/bin/sh
# Тестовый SSH-сервер: authorized_keys из ConfigMap, sshd на 2222, мок vLLM на 8000.
set -e

mkdir -p /root/.ssh
chmod 700 /root/.ssh
if [ -f /keys/authorized_keys ]; then
  cp /keys/authorized_keys /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
fi

# мок vLLM: отдаёт перестановку 1..K, K берётся из промпта
python3 /mock_vllm.py --host 0.0.0.0 --port 8000 --mode identity_k &

exec /usr/sbin/sshd -D -e -p 2222 \
  -o PermitRootLogin=yes \
  -o PasswordAuthentication=no \
  -o PubkeyAuthentication=yes \
  -o AllowTcpForwarding=yes \
  -o GatewayPorts=no
