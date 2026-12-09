"""Build the three database copies and the synthetic preference dataset.

    python generate_dataset.py            # writes data/dataset.jsonl and data/dataset_stats.json
    python generate_dataset.py --rebuild-db
"""
from __future__ import annotations

import argparse
import json
import time

from sqlrm import dataset
from sqlrm.config import DATASET_PATH, DATASET_STATS_PATH
from sqlrm.db import ensure_dbs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild-db", action="store_true", help="regenerate the SQLite databases first")
    args = parser.parse_args()

    start = time.time()
    paths = ensure_dbs(rebuild=args.rebuild_db)
    print(f"Databases: {', '.join(p.name for p in paths)}")
    rows, stats = dataset.build()
    dataset.save(rows, stats)
    print(f"\nWrote {len(rows)} examples to {DATASET_PATH.relative_to(DATASET_PATH.parents[1])} "
          f"in {time.time() - start:.1f}s")
    print(json.dumps({k: stats[k] for k in [
        "examples_by_split", "templates_by_split", "bad_variants", "bad_by_category", "bad_by_quality",
        "share_bad_longer_than_good", "share_bad_shorter_than_good", "instances_skipped"]}, indent=2))
    print(f"Full stats: {DATASET_STATS_PATH.relative_to(DATASET_STATS_PATH.parents[1])}")


if __name__ == "__main__":
    main()
