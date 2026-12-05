"""Build the updated DATA 298B final report (Word).

    python3 docs/final_report/build_report.py

Figures: fig/ (charts.py, arch.py, diagrams2.py), shots/ (Risk Console screenshots),
team_figs/ (figures reused from the team's November report).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib import Report  # noqa: E402
import part1, part2, part3, part4  # noqa: E402

OUT = HERE.parent / "Team3_Final_Report_Updated.docx"


def main() -> None:
    r = Report()
    toc_anchor, fig_anchor, tab_anchor = part1.front(r)
    part1.chapter1(r)
    part1.chapter2(r)
    part2.chapter3(r)
    part2.chapter4(r)
    part3.chapter5(r)
    part3.chapter6(r)
    part4.chapter7(r)
    part4.references(r)
    part4.appendix_a(r)
    part4.appendix_b(r)
    part4.appendix_c(r)
    r.fill_toc(toc_anchor)
    r.fill_caption_list(fig_anchor, "Figure")
    r.fill_caption_list(tab_anchor, "Table")
    r.save(OUT)
    print(f"wrote {OUT}")
    for n, t in r.figures:
        print(f"Figure {n}: {t}")
    for n, t in r.tables:
        print(f"Table {n}: {t}")


if __name__ == "__main__":
    main()
