"""Print the HTML table of README.md ('Published vs generated values') from compare.csv.
Generated values are shown rounded to the 5 significant digits the PDF prints."""
import csv
from pathlib import Path

rows = list(csv.DictReader(open(Path(__file__).resolve().parent / "compare.csv", newline="")))
show = [r for r in rows if int(r["point"]) % 100 in (1, 2, 3, 0)]
print("<table>")
print("<tr><th rowspan=\"2\">cluster</th><th rowspan=\"2\">point</th><th rowspan=\"2\">fill</th>"
      "<th colspan=\"2\">Feature1 (plot coordinate)</th><th colspan=\"2\">Feature2 (plot coordinate)</th></tr>")
print("<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>")
for r in show:
    cells = [r["cluster"], r["point"], r["fill"], r["Feature1_published"], "%.5g" % float(r["Feature1_generated"]),
             r["Feature2_published"], "%.5g" % float(r["Feature2_generated"])]
    print("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
print("</table>")
