"""Run the knowledge-base ingestion for sources that are due (or forced).

    python scripts/kb_refresh.py                      # all due sources in every data/sources/*_sources.csv
    python scripts/kb_refresh.py --registry data/sources/lung_cancer_sources.csv   # one specialty only
    python scripts/kb_refresh.py --source S005 S016   # only these (ignores the schedule)
    python scripts/kb_refresh.py --all                # ignore refresh intervals
    python scripts/kb_refresh.py --no-index           # fetch + version only (no embedding keys needed)
    python scripts/kb_refresh.py --all --reindex      # also rebuild the chunks of unchanged pages (same ids)

Schedule it daily (Windows Task Scheduler / cron / Azure Container Apps Job); each source is only
re-checked when its refresh interval has passed. Admins can also trigger it from the app
(Knowledge Base page).
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.kb.runner import run_refresh  # noqa: E402
from medassist.observability import quiet_library_logs, shutdown_telemetry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", help="one registry CSV (default: every data/sources/*_sources.csv)")
    ap.add_argument("--source", nargs="*", help="source codes, e.g. S005")
    ap.add_argument("--all", action="store_true", help="refresh even if not due")
    ap.add_argument("--no-index", action="store_true", help="do not embed/index (no API keys needed)")
    ap.add_argument("--reindex", action="store_true",
                    help="rebuild the chunks of unchanged live pages too (after a change to how chunks are written)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for h in logging.getLogger().handlers:  # custom events go to Application Insights, not the console
        h.addFilter(lambda r: not r.name.startswith("medassist.events"))
    quiet_library_logs()

    try:
        totals = run_refresh(
            registry=Path(args.registry) if args.registry else None, codes=args.source, only_due=not args.all, index=not args.no_index,
            reindex=args.reindex,
            on_outcome=lambda o: print(f"{o.source_code:5} {o.action:15} {o.detail:28} {o.url}", flush=True),
        )
        print("\nSummary:", dict(totals))
    finally:
        shutdown_telemetry()


if __name__ == "__main__":
    main()
