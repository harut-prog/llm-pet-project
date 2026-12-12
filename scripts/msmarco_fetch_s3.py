"""Скачивание файлов из S3 (s3://dvc) в локальный каталог — для воспроизводимых прогонов.

Учётные данные не имеют значений по умолчанию: скрипт требует AWS_ACCESS_KEY_ID и
AWS_SECRET_ACCESS_KEY из окружения (локально — из вашего профиля/сессии, в кластере —
из секрета s3-credentials).

Пример:
  export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
  uv run python scripts/msmarco_fetch_s3.py --dest /tmp/msmarco-eval \
      msmarco/derived/dl19-short20.jsonl
"""

import argparse
import os
import sys

import boto3
from botocore.config import Config


def credentials() -> tuple[str, str]:
    access = os.getenv("AWS_ACCESS_KEY_ID")
    secret = os.getenv("AWS_SECRET_ACCESS_KEY")
    missing = [name for name, value in (("AWS_ACCESS_KEY_ID", access), ("AWS_SECRET_ACCESS_KEY", secret)) if not value]
    if missing:
        sys.exit(
            "нет учётных данных S3: не заданы " + ", ".join(missing) + ". "
            "Экспортируйте их в окружение (значения по умолчанию в скрипте намеренно отсутствуют)."
        )
    return access, secret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="каталог, куда скачивать")
    ap.add_argument("--bucket", default="dvc")
    ap.add_argument("keys", nargs="+", help="ключи в бакете, например msmarco/derived/dl19-short20.jsonl")
    args = ap.parse_args()

    access, secret = credentials()
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT", "http://s3.localhost"),
        region_name="us-east-1",
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        config=Config(s3={"addressing_style": "path"}),
    )
    os.makedirs(args.dest, exist_ok=True)
    for key in args.keys:
        target = os.path.join(args.dest, os.path.basename(key))
        s3.download_file(args.bucket, key, target)
        print(f"s3://{args.bucket}/{key} -> {target} ({os.path.getsize(target) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
