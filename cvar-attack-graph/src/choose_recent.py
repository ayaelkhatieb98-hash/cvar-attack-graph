"""
choose_recent.py - shortlist ONE CVE per graph node from a candidates file, preferring recent ones.

  python choose_recent.py candidates_recent.csv          -> prints the top 3 per node and writes choice_recent.json

Rules (same as before, plus recency): component matches the node, remote (AV:N), integrity or availability impact HIGH,
published >= MIN_YEAR (falls back to the newest available if none), then highest EPSS, KEV breaks ties.
The description is printed so that a human can check it supports the effect on the node; edit choice_recent.json if not.
"""
import csv
import json
import sys

MIN_YEAR = 2025
NODES = {  # node -> (components allowed, short role)
    "A":  (["Database server"], "database server"),
    "B":  (["SCADA system"], "SCADA server"),
    "C":  (["Engineering station software"], "engineering station"),
    "D":  (["Industrial router"], "industrial router"),
    "T1": (["Allen-Bradley PLC", "Siemens PLC", "Rockwell Micro800"], "PLC"),
    "T2": (["Haas / Okuma CNC", "Fanuc CNC controller"], "CNC controller"),
    "T3": (["OSIsoft PI Historian", "Siemens MES", "PTC ThingWorx"], "historian / MES"),
}
src = sys.argv[1] if len(sys.argv) > 1 else "candidates_recent.csv"
rows = {}
for r in csv.DictReader(open(src, encoding="utf-8")):
    rows.setdefault((r["component"], r["cve"]), r)


def ok(r):
    v = r["vector"]
    return "AV:N" in v and ("/I:H" in v or "/A:H" in v)


out = {}
for node, (comps, role) in NODES.items():
    pool = [r for (c, _), r in rows.items() if c in comps and ok(r)]
    # recent = published >= MIN_YEAR AND the CVE id itself is >= 2024 (CISA bulk-published old ids such as CVE-2017-xxxx in 2026)
    new = [r for r in pool if int(r["published"][:4]) >= MIN_YEAR and int(r["cve"].split("-")[1]) >= 2024]
    use = new or sorted(pool, key=lambda r: r["published"], reverse=True)[:10]
    rank = sorted(use, key=lambda r: (-float(r["epss"] or 0), -int(r["kev"])))
    print(f"\nNode {node} ({role})  candidates {len(pool)}, from {MIN_YEAR}+: {len(new)}" + ("" if new else "   <-- NONE RECENT, using the newest"))
    for r in rank[:3]:
        print(f"   {r['cve']}  pub {r['published']}  EPSS {float(r['epss'] or 0):.3f}  KEV {r['kev']}  [{r['component']}]  {r['description'][:110]}")
    if rank:
        t = rank[0]
        out[node] = [t["component"], t["cve"], f"{t['published']}, EPSS {float(t['epss'] or 0):.3f}: {t['description'][:90]}"]
json.dump(out, open("choice_recent.json", "w"), indent=1)
print("\nwrote choice_recent.json (review it before use)")
