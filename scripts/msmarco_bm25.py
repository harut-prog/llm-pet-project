"""CLI-обёртка: логика живёт в llmproject.msmarco_bm25 (её запускает DAG в поде)."""

import sys

from llmproject.msmarco_bm25 import main

if __name__ == "__main__":
    sys.exit(main())
