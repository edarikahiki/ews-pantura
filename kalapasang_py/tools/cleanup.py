"""Delete run folders and cache older than cleanup.keep_days.

python tools/cleanup.py --location jakarta [--days 10] [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import delete_old_runs, load_config  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--location", default="jakarta")
    p.add_argument("--days", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    delete_old_runs(load_config(a.location), a.days, dry_run=a.dry_run)
