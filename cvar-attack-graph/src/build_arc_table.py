"""
build_arc_table.py (v2) - turn candidates.csv into cves.csv (one CVE per arc) and run calibration on it.

MODELLING RULE: the attacker STARTS at the entry nodes with probability 1 (constraint z_entry = 1),
so entry clients (Outlook / Zoom) need no CVE.  Arc (i -> j) uses a CVE of the DESTINATION
component j.  Arcs with the same destination share one CVE (limitation: the sampler draws arcs
independently, although in reality they would be perfectly correlated).

NODE -> COMPONENT:
  A = Database server (SQL Server)    B = SCADA server          C = Engineering station (Rockwell Studio 5000)
  D = Industrial router               T1 = Allen-Bradley PLC    T2 = CNC controller      T3 = PI Historian

SELECTION RULES (write these in your methodology):
  1 component type matches the node      2 AV:N preferred (remote)
  3 impact includes I:H or A:H           4 the full description supports the claimed effect
  5 highest EPSS among what is left      6 KEV breaks ties
"""
import csv, sys

CHOICE = {  # destination node -> (component label, chosen CVE, why)
    "A":  ("Database server", "CVE-2019-1068", "SQL Server database-engine RCE, KEV; CVE-2020-0618 has higher EPSS but is Reporting Services, and the Office/MOVEit entries are not database servers"),
    "B":  ("SCADA system", "CVE-2022-24313", "IGSS SCADA data-server stack overflow -> RCE, no auth; top EPSS among genuine industrial SCADA (CVE-2018-12634 excluded: EV-charging, info disclosure)"),
    "C":  ("Engineering station software", "CVE-2021-22681", "Studio 5000 Logix Designer key-extraction flaw, KEV; engineering-station software that talks to the controllers"),
    "D":  ("Industrial router", "CVE-2018-17532", "Teltonika RUT9XX unauthenticated root command injection; Moxa EDR entries have lower EPSS and need credentials"),
    "T1": ("Allen-Bradley PLC", "CVE-2017-14463", "MicroLogix 1400 unauthenticated read/write incl. ladder-logic modification; same Rockwell stack as C"),
    "T2": ("Haas / Okuma CNC", "CVE-2022-41648", "HEIDENHAIN TNC 640 DNC without authentication: deny service, alter products. Fanuc hits are robot controllers, not CNC; CVE-2017-2685 is a MITM bug"),
    "T3": ("OSIsoft PI Historian", "CVE-2017-9653", "AV:N, no auth, I:H, top EPSS among high-impact PI entries"),
}
ARCS = [("E1","A"),("E1","B"),("E2","B"),("E2","C"),("A","D"),("B","D"),("B","C"),("C","D"),
        ("A","T1"),("D","T1"),("D","T2"),("C","T3"),("D","T3")]

import json, os
if os.environ.get("CHOICE_JSON"):                      # e.g. choice_recent.json from choose_recent.py
    CHOICE = {k: tuple(v) for k, v in json.load(open(os.environ["CHOICE_JSON"])).items()}
src = sys.argv[1] if len(sys.argv) > 1 else "candidates.csv"
rows = {}
for r in csv.DictReader(open(src, encoding="utf-8")):
    rows.setdefault(r["cve"], r)
with open("cves.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["from","to","cve","vector","epss","kev","base","why"])
    for (i, j) in ARCS:
        comp, cve, why = CHOICE[j]
        if cve not in rows:
            sys.exit(f"{cve} is not in {src}: pick another CVE for node {j} in CHOICE")
        r = rows[cve]
        w.writerow([i, j, cve, r["vector"], r["epss"], r["kev"], r["base"], why])
print("wrote cves.csv")

# ---- run the calibration experiment on the REAL table
import phase2_extended as P
import calibration as C
tab = C.load_table("cves.csv")
base = {(r["from"], r["to"]): float(r["base"]) for r in csv.DictReader(open("cves.csv"))}
for a in P.arcs:
    s, e, k = tab[a]
    C.TABLE[a] = (s, e, k)
    C.CVSS[a] = base[a]
    P.arcs[a] = (base[a], e, k, P.arcs[a][3])      # phase2/phase3 samplers read P.arcs
print("\nArc table used (S = CVSS exploitability, normalised):")
for a in P.arcs:
    print(f"  {a[0]:>2}->{a[1]:<2} {CHOICE[a[1]][1]:<15} base={base[a]:<4} S={C.TABLE[a][0]:.2f} EPSS={C.TABLE[a][1]:.4f} KEV={int(C.TABLE[a][2])}")
print()
C.main()
