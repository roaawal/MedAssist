"""Human review of fetched knowledge before it goes live.

    python scripts/kb_review.py list                         # pending versions
    python scripts/kb_review.py show 12                      # print a version's extracted text
    python scripts/kb_review.py approve 12 --by "Dr. Sara"   # index this version (replaces live one)
    python scripts/kb_review.py approve-source S011 --by "Dr. Sara"
    python scripts/kb_review.py reject 12 --by "Dr. Sara"
    python scripts/kb_review.py sources                      # registry status overview
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy import select  # noqa: E402

from medassist.db.models import KnowledgeDocument, KnowledgeSource, ReviewStatus  # noqa: E402
from medassist.db.session import init_db, session_scope  # noqa: E402
from medassist.kb.index import kb_for  # noqa: E402
from medassist.kb.pipeline import approve, reject  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "show", "approve", "approve-source", "reject", "sources"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--by", default="reviewer")
    a = ap.parse_args()
    init_db()

    with session_scope() as db:
        if a.cmd == "sources":
            for s in db.scalars(select(KnowledgeSource).order_by(KnowledgeSource.source_code)):
                n = sum(1 for d in s.documents if d.is_current)
                live = sum(1 for d in s.documents if d.indexed_chunk_ids)
                print(f"{s.source_code:5} {s.reuse_policy.value:20} {s.url_status:12} pages={n} live={live}  {s.title[:60]}")
        elif a.cmd == "list":
            q = select(KnowledgeDocument).where(KnowledgeDocument.review_status == ReviewStatus.pending,
                                                KnowledgeDocument.is_current.is_(True))
            for d in db.scalars(q):
                print(f"#{d.id:<4} {d.source.source_code} v{d.version} {len(d.content_markdown):>7} chars  "
                      f"licence: {d.source.license_note[:50]}\n       {d.url}")
        elif a.cmd == "show":
            d = db.get(KnowledgeDocument, int(a.target))
            print(f"{d.title}\n{d.url}\nv{d.version} · {d.review_status.value}\n\n{d.content_markdown}")
        else:
            from medassist.rag.vectorstore import get_vectorstore

            if a.cmd == "approve-source":
                src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == a.target))
                docs = [d for d in src.documents if d.is_current and d.review_status == ReviewStatus.pending]
            else:
                docs = [db.get(KnowledgeDocument, int(a.target))]
            for d in docs:
                vs = get_vectorstore(kb_for(d.source))
                if a.cmd == "reject":
                    reject(d, a.by, vs)
                    print(f"rejected #{d.id}")
                else:
                    print(f"approved #{d.id}: {approve(db, d, a.by, vs)} chunks indexed")


if __name__ == "__main__":
    main()
