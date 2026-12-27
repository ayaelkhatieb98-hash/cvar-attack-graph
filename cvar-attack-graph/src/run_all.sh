#!/bin/bash
# Run from the src/ folder.  Logs go to ../results/
set -e
export CAND_FILE=../data/candidates_recent_clean.csv
python3 experiments.py main    --sizes 50 100 200 --graphs 10 --tl 120 > ../results/log_main.txt
python3 experiments.py worlds  --n 100 --graphs 10 --tl 120            > ../results/log_worlds.txt
python3 experiments.py saa     --n 100 --graphs 3 --S 30 100 --N 5000 --M 8 --tl 120 > ../results/log_saa.txt
python3 experiments.py pareto  --n 100 --graphs 5 --tl 120             > ../results/log_pareto.txt
python3 experiments.py detcap  --sizes 100 200 --graphs 5 --tl 120     > ../results/log_detcap.txt
python3 experiments.py solvers --sizes 50 100 200 --graphs 3 --tl 120  > ../results/log_solvers.txt
python3 case_study.py                                                   > ../results/log_case.txt
