"""
clean_candidates.py - manual relevance screen of candidates_recent.csv.
Keyword searches ('machine tool', 'pi server', 'postgresql') also hit unrelated software (Splunk, WordPress plugins, Claude Code...).
Rows listed in DROP were read one by one and removed because the product is not the component.   Usage:
    python clean_candidates.py candidates_recent_raw.csv candidates_recent_clean.csv
"""
import csv, sys
DROP = {
 # Database server: web apps / tools that merely mention a database
 "CVE-2026-20253": "Splunk", "CVE-2026-9586": "Sangoma Switchvox", "CVE-2025-46337": "ADOdb PHP library", "CVE-2025-34227": "Nagios XI",
 "CVE-2024-39309": "Parse Server", "CVE-2025-50979": "NodeBB", "CVE-2024-55964": "Appsmith", "CVE-2026-12572": "ManageEngine DDI Central",
 # CNC: 'machine tool' matched software
 "CVE-2025-41239": "VMware", "CVE-2025-24786": "WhoDB", "CVE-2024-41799": "tgstation-server", "CVE-2024-40442": "Doccano", "CVE-2024-49361": "ACON",
 "CVE-2026-33414": "Podman", "CVE-2025-24787": "WhoDB", "CVE-2026-32311": "Flowsint", "CVE-2025-66562": "TUUI", "CVE-2025-67729": "LMDeploy",
 "CVE-2025-65099": "Claude Code", "CVE-2024-7558": "Juju", "CVE-2026-76395": "Splunk AI Toolkit", "CVE-2025-26386": "Johnson Controls iSTAR", "CVE-2026-80670": "Linux kernel",
 # Historian: 'pi server' matched software
 "CVE-2026-64849": "MLflow", "CVE-2024-2044": "pgAdmin", "CVE-2013-10050": "D-Link router", "CVE-2026-3891": "WooCommerce plugin", "CVE-2025-34077": "Pie Register plugin",
 "CVE-2026-25874": "LeRobot", "CVE-2025-48047": "NetFax", "CVE-2026-80325": "PingIDM", "CVE-2025-68706": "KuWFi router", "CVE-2026-110355": "imperia CMS",
 # ERP / MES
 "CVE-2026-91492": "Oracle connector, not SAP",
}
src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, encoding="utf-8")))
keep = [r for r in rows if r["cve"] not in DROP]
w = csv.DictWriter(open(dst, "w", newline="", encoding="utf-8"), fieldnames=list(rows[0].keys()))
w.writeheader(); w.writerows(keep)
print(f"{len(rows)} rows -> {len(keep)} kept, {len(rows) - len(keep)} dropped as not the component")
