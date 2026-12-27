"""
build_cve_table_recent.py (v4) - collect RECENT candidate CVEs (published since SINCE) for each component of your attack graph.

v4: (1) CVSS v4-only CVEs are no longer dropped: their v4 metrics are mapped to an equivalent v3.1 vector (column cvss_src says which),
    because most 2025-2026 ICS advisories (Siemens, Rockwell) carry v4 only.  (2) more keywords for the OT / database nodes.
    KEEP nvd_cache_recent.json: already-downloaded pages are re-read from it, only new keywords are fetched.
v3: same as v2 but ONLY CVEs published on/after SINCE (default 2024-01-01).  NVD limits a date range to
120 days, so each keyword is searched window by window.  Output: candidates_recent.csv, cache: nvd_cache_recent.json.
Why: the supervisor asked for newer vulnerabilities (2025/2026) instead of 2017-2022 ones.

What changed in v2 vs v1 (why 8 components came back empty):
  * v1 took only the first 100 NVD hits per keyword, mostly OLD CVEs with no CVSS v3 -> filtered out.
    v2 asks NVD ONLY for CVSS-v3 CRITICAL and HIGH entries (cvssV3Severity), up to 2000 per call.
  * v2 searches several keywords per component (vendor/product families).
  * v2 also finds CVEs through the CISA KEV catalog by vendor/product (good for Windows, Chrome, Rockwell...).
  * v2 retries on NVD rate-limit errors (403/429/503), caches every response in nvd_cache.json
    (re-running is fast and safe), and prints a coverage report instead of failing silently.

Output: candidates_recent.csv  (columns: component,cve,published,base,vector,epss,kev,via,description)

Run (Colab):   !python build_cve_table.py
Faster:        import os; os.environ["NVD_API_KEY"]="<free key from nvd.nist.gov>"   (before running)
Without a key NVD allows ~5 requests / 30 s, so the first run takes roughly 10-15 minutes.
Re-run it if it is interrupted: the cache makes it resume where it stopped.
"""
import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import http.client
import urllib.request
import datetime as dt

# component -> {"kw": NVD keyword searches, "kev": [(vendor substring, product substring or "")]}
COMPONENTS = {
    "Windows client (RCE)":         {"kw": ["windows remote desktop", "windows smb"], "kev": [("microsoft", "windows")]},
    "Chrome browser":               {"kw": ["google chrome"], "kev": [("google", "chromium"), ("google", "chrome")]},
    "Outlook client":               {"kw": ["microsoft outlook"], "kev": [("microsoft", "outlook")]},
    "Zoom client":                  {"kw": ["zoom client"], "kev": [("zoom", "")]},
    "Industrial router":            {"kw": ["moxa edr", "siemens scalance", "hirschmann", "teltonika router", "phoenix contact router"], "kev": []},
    "SCADA system":                 {"kw": ["scada"], "kev": []},
    "Engineering station software": {"kw": ["siemens tia portal", "siemens step 7", "studio 5000", "connected components workbench", "factorytalk", "codesys", "logix designer", "simatic wincc", "plcnext"], "kev": []},
    "Database server":              {"kw": ["microsoft sql server", "postgresql", "oracle database server", "mysql server", "mongodb"], "kev": []},
    "Allen-Bradley PLC":            {"kw": ["controllogix", "compactlogix", "micrologix"], "kev": [("rockwell", "")]},
    "Siemens PLC":                  {"kw": ["simatic s7-1200", "simatic s7-1500", "simatic s7-300"], "kev": []},
    "Rockwell Micro800":            {"kw": ["micro800", "micro850", "micro820"], "kev": []},
    "Fanuc CNC controller":         {"kw": ["fanuc", "mitsubishi electric cnc", "cnc controller"], "kev": []},
    "Haas / Okuma CNC":             {"kw": ["haas automation", "okuma", "siemens sinumerik", "heidenhain", "mazak", "cnc machine", "machine tool"], "kev": []},
    "Zebra scanner / RFID":         {"kw": ["zebra technologies", "zebra scanner", "zebra rfid"], "kev": [("zebra", "")]},
    "Siemens MES":                  {"kw": ["siemens opcenter", "simatic it production suite", "camstar", "manufacturing execution", "aveva mes"], "kev": []},
    "PTC ThingWorx":                {"kw": ["ptc thingworx", "thingworx", "kepware"], "kev": []},
    "SAP ERP":                      {"kw": ["sap erp"], "kev": []},
    "OSIsoft PI Historian":         {"kw": ["osisoft pi", "aveva pi", "pi server", "factorytalk historian", "wonderware", "ignition inductive"], "kev": []},
}
PER_COMPONENT = 15         # candidates kept per component
KEV_EXTRA = 10             # top-EPSS KEV CVEs per component to fetch from NVD by id
NVD = "https://services.nvd.nist.gov/rest/json/cves/2.0"
EPSS = "https://api.first.org/data/v1/epss"
KEV = "https://raw.githubusercontent.com/cisagov/kev-data/main/known_exploited_vulnerabilities.json"
CACHE_FILE = "nvd_cache_recent.json"
SINCE = os.environ.get("SINCE", "2024-01-01")      # change to 2025-01-01 for an even newer set
API_KEY = os.environ.get("NVD_API_KEY")
PAUSE = 0.8 if API_KEY else 6.5

def slim(data):
    """Keep only what parse_nvd needs from an NVD page (the full pages are MBs each; rewriting them was the slow part)."""
    if not isinstance(data, dict) or "vulnerabilities" not in data:
        return data
    out = []
    for v in data["vulnerabilities"]:
        c = v["cve"]
        m = {}
        for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40"):
            if c.get("metrics", {}).get(key):
                d = c["metrics"][key][0]["cvssData"]
                m[key] = [{"cvssData": {"vectorString": d["vectorString"], "baseScore": d["baseScore"]}}]
        out.append({"cve": {"id": c["id"], "published": c.get("published", ""), "metrics": m,
                            "descriptions": [d for d in c.get("descriptions", []) if d["lang"] == "en"][:1]}})
    return {"vulnerabilities": out}


try:
    CACHE = {k: slim(v) for k, v in json.load(open(CACHE_FILE)).items()}
    print(f"cache loaded: {len(CACHE)} saved responses")
except FileNotFoundError:
    CACHE = {}
except Exception as e:
    print(f"!! cache file unreadable ({type(e).__name__}) -> starting a fresh cache (about 10-15 min of downloads)")
    CACHE = {}
_unsaved = [0]


def save_cache(force=False):
    _unsaved[0] += 1
    if force or _unsaved[0] >= 25:
        tmp = CACHE_FILE + ".tmp"
        json.dump(CACHE, open(tmp, "w"))
        os.replace(tmp, CACHE_FILE)            # atomic: an interrupt can no longer leave a half-written cache
        _unsaved[0] = 0


def get_json(url, tries=6):
    """GET json with on-disk cache and retry on rate-limit / transient errors."""
    k = hashlib.md5(url.encode()).hexdigest()
    if k in CACHE:
        return CACHE[k]
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    if API_KEY and "nvd.nist.gov" in url:
        req.add_header("apiKey", API_KEY)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.load(r)
            CACHE[k] = slim(data)
            save_cache()
            if "nvd.nist.gov" in url:
                time.sleep(PAUSE)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 502, 503, 504) and attempt < tries - 1:
                wait = 35 * (attempt + 1)
                print(f"   HTTP {e.code} -> waiting {wait}s and retrying ({attempt + 1}/{tries - 1})")
                time.sleep(wait)
            else:
                raise
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, ConnectionError, OSError, ValueError) as e:
            if attempt < tries - 1:
                print(f"   network error {type(e).__name__}: {e} -> retrying")
                time.sleep(10)
            else:
                raise


def v4_to_v31(vec):
    """CVSS v4.0 vector -> an equivalent v3.1 vector (AV, AC(+AT), PR, UI, S from SC/SI/SA, C/I/A from VC/VI/VA).
    Approximation used only when NVD has no v3 score; it keeps the exploitability sub-score meaningful."""
    m = dict(p.split(":") for p in vec.split("/")[1:])
    ac = "H" if (m.get("AC") == "H" or m.get("AT") == "P") else "L"
    ui = "N" if m.get("UI") == "N" else "R"
    sc = "C" if any(m.get(k, "N") != "N" for k in ("SC", "SI", "SA")) else "U"
    return (f"CVSS:3.1/AV:{m['AV']}/AC:{ac}/PR:{m['PR']}/UI:{ui}/S:{sc}/"
            f"C:{m['VC']}/I:{m['VI']}/A:{m['VA']}")


def parse_nvd(item):
    """One NVD 2.0 'vulnerabilities' entry -> dict.  v3.1 first, then v3.0, then v4.0 (mapped to a v3.1 vector)."""
    cve = item["cve"]
    metrics = cve.get("metrics", {})
    desc = next((d["value"] for d in cve.get("descriptions", []) if d["lang"] == "en"), "")
    base = dict(cve=cve["id"], published=cve.get("published", "")[:10], description=desc.replace("\n", " ")[:160])
    for key, label in (("cvssMetricV31", "v3.1"), ("cvssMetricV30", "v3.0")):
        if metrics.get(key):
            d = metrics[key][0]["cvssData"]
            return dict(base, vector=d["vectorString"], base=d["baseScore"], cvss_src=label)
    if metrics.get("cvssMetricV40"):
        d = metrics["cvssMetricV40"][0]["cvssData"]
        try:
            return dict(base, vector=v4_to_v31(d["vectorString"]), base=d["baseScore"], cvss_src="v4 mapped")
        except (KeyError, ValueError):
            return None
    return None


def windows(since, step=119):
    d0 = dt.date.fromisoformat(since)
    end = dt.date.today()
    while d0 <= end:
        d1 = min(d0 + dt.timedelta(days=step), end)
        yield d0.isoformat() + "T00:00:00.000", d1.isoformat() + "T23:59:59.999"
        d0 = d1 + dt.timedelta(days=1)


def nvd_keyword(keyword):
    rows = {}
    for a, b in windows(SINCE):
        q = urllib.parse.urlencode({"keywordSearch": keyword, "pubStartDate": a, "pubEndDate": b, "resultsPerPage": 2000})
        data = get_json(f"{NVD}?{q}")
        for v in data.get("vulnerabilities", []):
            r = parse_nvd(v)
            if r and r["base"] >= 7.0:                 # HIGH or CRITICAL only, filtered locally
                rows[r["cve"]] = r
    return rows


def nvd_by_id(cve_id):
    data = get_json(f"{NVD}?{urllib.parse.urlencode({'cveId': cve_id})}")
    for v in data.get("vulnerabilities", []):
        r = parse_nvd(v)
        if r:
            return r
    return None


def epss_scores(cves):
    out = {}
    cves = sorted(set(cves))
    for i in range(0, len(cves), 50):
        data = get_json(f"{EPSS}?cve={','.join(cves[i:i + 50])}")
        out.update({d["cve"]: float(d["epss"]) for d in data.get("data", [])})
    return out


def main():
    kev_list = get_json(KEV)["vulnerabilities"]
    kev_ids = {v["cveID"] for v in kev_list}
    print(f"KEV catalog loaded: {len(kev_ids)} CVEs")

    per_comp = {}
    for comp, cfg in COMPONENTS.items():
        print("component:", comp)
        found = {}
        for kw in cfg["kw"]:
            for cid, r in nvd_keyword(kw).items():
                r["via"] = f"kw:{kw}"
                found.setdefault(cid, r)
        # KEV route: vendor/product match, take the highest-EPSS ones not already found
        kev_cves = {v["cveID"] for v in kev_list for (ven, prod) in cfg["kev"]
                    if ven in v["vendorProject"].lower() and prod in v["product"].lower()}
        if kev_cves:
            ep = epss_scores(kev_cves)
            for cid in sorted(kev_cves, key=lambda c: -ep.get(c, 0))[:KEV_EXTRA]:
                if cid not in found:
                    r = nvd_by_id(cid)
                    if r and r["published"] >= SINCE:
                        r["via"] = "kev"
                        found[cid] = r
        per_comp[comp] = found
        print(f"   -> {len(found)} candidates ({sum(1 for r in found.values() if r['cvss_src'] == 'v4 mapped')} with v4 only, mapped)")

    allc = {c for f in per_comp.values() for c in f}
    scores = epss_scores(allc)
    final = []
    for comp, found in per_comp.items():
        for r in found.values():
            r["component"] = comp
            r["epss"] = scores.get(r["cve"], "")
            r["kev"] = int(r["cve"] in kev_ids)
        sub = sorted(found.values(), key=lambda r: (-r["kev"], -(r["epss"] or 0), -r["base"]))
        final.extend(sub[:PER_COMPONENT])

    cols = ["component", "cve", "published", "base", "vector", "epss", "kev", "via", "cvss_src", "description"]
    with open("candidates_recent.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({c: r[c] for c in cols} for r in final)

    print("\n=== COVERAGE REPORT ===")
    for comp, found in per_comp.items():
        flag = "   <-- FEW/NONE: adjust keywords" if len(found) < 3 else ""
        n25 = sum(1 for r in found.values() if r["published"] >= "2025-01-01")
        print(f"{comp:<30}{len(found):>5} candidates ({n25} from 2025 or later){flag}")
    print(f"\nwrote candidates_recent.csv with {len(final)} rows")


if __name__ == "__main__":
    try:
        main()
    finally:
        save_cache(force=True)
