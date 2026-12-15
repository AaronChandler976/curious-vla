"""Copy an analysis-generated LaTeX table body into report/main.tex between marker comments
(\\input cannot start a tabular row in current LaTeX).

  python hpc/fill_report_table.py results/analysis_controls/controls_table.tex controls_table
"""
import sys
from pathlib import Path

body, name = Path(sys.argv[1]).read_text().rstrip("\n"), sys.argv[2]
tex = Path(sys.argv[3] if len(sys.argv) > 3 else "report/main.tex")
s = tex.read_text()
a, b = f"%% BEGIN {name}\n", f"%% END {name}\n"
i, j = s.index(a) + len(a), s.index(b)
tex.write_text(s[:i] + body + "\n" + s[j:])
print(f"filled {name} ({body.count(chr(10)) + 1} lines)")
