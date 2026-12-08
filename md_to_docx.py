"""Экспорт краткого Markdown-отчёта в DOCX, PDF и HTML.

    python md_to_docx.py [output/report/brief_report.md]
"""

import argparse
from pathlib import Path

from reporting import export_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path(__file__).resolve().parent / "output/report/brief_report.md")
    args = parser.parse_args()
    for path in export_documents(args.source):
        print(path)


if __name__ == "__main__":
    main()
