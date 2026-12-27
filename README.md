# Risk-aware IT/OT cyber defence on attack graphs (CVaR, threat-calibrated, with detection)

Code, data and results for the paper in `paper/`. It extends the two-stage stochastic attack-graph
model of Medina, Castillo-Villar and Bhuiyan (IEEE Access, 2025) with:

1. a **CVaR** objective (Rockafellar-Uryasev, alpha = 0.9),
2. **threat-calibrated arc probabilities** from CVSS v3.1, EPSS and CISA KEV,
3. a **first-stage detection portfolio**, and
4. explicit decision timing.

## Layout
| Folder | Content |
|---|---|
| `src/` | model, solvers (HiGHS, CBC, Benders), experiments, case study, figures |
| `data/` | screened real-CVE table (`candidates_recent_clean.csv`, 135 rows) and the 7 CVEs used (`choice_recent.json`) |
| `results/` | CSV results and logs of every experiment in the paper, case-study files |
| `paper/` | LaTeX source (IEEEtran journal), figures, `references.bib` |

## Run
```bash
pip install -r requirements.txt
cd src
./run_all.sh            # all experiments (several hours on 2 cores)
CAND_FILE=../data/candidates_recent_clean.csv python3 case_study.py   # case study only (minutes)
python3 make_figs.py    # figures
```
Experiments are seeded. The solver is HiGHS through `scipy.optimize.milp`.

## Rebuilding the CVE table (optional)
`src/build_cve_table_recent.py` queries NVD, FIRST EPSS and the CISA KEV list. A free NVD API key makes
it faster; **pass it through the environment, never in code or a notebook that you share**:
```bash
export NVD_API_KEY="..."
python3 src/build_cve_table_recent.py
```
The raw output was screened by hand (`src/clean_candidates.py` lists every dropped CVE and why).

## Notes and limitations
- The graphs are synthetic, and the case-study plant is stylised (topology, costs and losses are assumptions).
- Several results are mixed (see the paper); the CVSS-only full cut is a strong baseline.
- CNC node uses a 2024 CVE (the oldest of the seven).

## Citation
Add after publication.

## License
MIT (see `LICENSE`). Change the name below if you prefer another licence.
