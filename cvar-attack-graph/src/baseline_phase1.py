"""
Phase 1 - Reproduce the baseline (Medina et al., IEEE Access 2025) on a SMALL toy attack graph.

What this script does
---------------------
1. Builds a small attack graph (entry nodes -> intermediate nodes -> target nodes).
2. Samples S scenarios of the arc attack-success probabilities p_ij  (this is the "SAA" part).
3. Solves the extensive form of the two-stage model with PuLP + CBC:
     first stage : x_ij  (interdict arc or not)   -> same in ALL scenarios
     second stage: D_k, z_i, zeta_t               -> one copy per scenario
4. Prints the chosen arcs, chosen detection strategy, and the cost breakdown.

IMPORTANT: this follows the paper's formulation AS PUBLISHED, so you can verify
the behaviour first. The things we will change later (Phase 2) are marked  # TODO-P2.

Run:  pip install "pulp==2.9.0" numpy ;  python baseline_phase1.py
(PuLP 4.x changed its API, so pin 2.9.0 for this script.)
"""
import numpy as np
import pulp

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------------
# 1) TOY ATTACK GRAPH
# ----------------------------------------------------------------------------
# nodes: E1,E2 = entry | A,B,C,D = intermediate | T1,T2,T3 = targets (losses)
entry = ["E1", "E2"]
targets = ["T1", "T2", "T3"]
nodes = ["E1", "E2", "A", "B", "C", "D", "T1", "T2", "T3"]

# arc: (i, j) -> (mean attack success prob, interdiction cost in "units")
arcs = {
    ("E1", "A"): (0.80, 1),
    ("E1", "B"): (0.50, 1),
    ("E2", "B"): (0.70, 1),
    ("E2", "C"): (0.60, 1),
    ("A", "D"): (0.70, 3),
    ("B", "D"): (0.60, 3),
    ("B", "C"): (0.50, 2),
    ("C", "D"): (0.40, 2),
    ("A", "T1"): (0.30, 4),
    ("D", "T1"): (0.60, 4),
    ("D", "T2"): (0.50, 4),
    ("C", "T3"): (0.70, 4),
    ("D", "T3"): (0.40, 4),
}

# loss if a target is breached with NO detection ($)
loss = {"T1": 2300.0, "T2": 1500.0, "T3": 950.0}

# detection strategies: cost delta_k ($), and effectiveness
# NOTE: the paper calls d_tk "percent reduction in loss" but uses it as d*z in
# constraint (6).  Here we keep a switch so you can test both readings.   # TODO-P2
detection = {
    "Vibration": {"cost": 400.0, "d": 0.50},
    "ReZeroing": {"cost": 900.0, "d": 0.65},
    "CIE":       {"cost": 1500.0, "d": 0.60},
}
D_IS_RESIDUAL = False
# False -> d = percent REDUCTION  => residual fraction = 1 - d   (what the text says)
# True  -> d used directly as residual fraction (literal reading of constraint 6)

COST_PER_UNIT = 60.0       # $ per interdiction "unit"  (paper's units are not in $)  # TODO-P2
BUDGET_UNITS = 12          # interdiction budget B_d in units
S = 20                     # number of SAA scenarios

# ----------------------------------------------------------------------------
# 2) SCENARIO SAMPLING (SAA)
# ----------------------------------------------------------------------------
def sample_scenarios(S, spread=0.15):
    """p_ij^s ~ clipped Normal(mean, spread). Replace with EPSS-based sampling in Phase 2."""  # TODO-P2
    scen = []
    for _ in range(S):
        scen.append({a: float(np.clip(rng.normal(m, spread), 0.01, 0.99))
                     for a, (m, _) in arcs.items()})
    return scen

scenarios = sample_scenarios(S)

# ----------------------------------------------------------------------------
# 3) EXTENSIVE-FORM MODEL
# ----------------------------------------------------------------------------
def solve(scenarios, budget_units=BUDGET_UNITS, verbose=True):
    S = len(scenarios)
    m = pulp.LpProblem("baseline_two_stage", pulp.LpMinimize)

    # first-stage: interdiction decisions
    x = {a: pulp.LpVariable(f"x_{a[0]}_{a[1]}", cat="Binary") for a in arcs}

    # second-stage (per scenario): detection choice, worst-case prob z, loss variable zeta
    D = {(k, s): pulp.LpVariable(f"D_{k}_{s}", cat="Binary") for k in detection for s in range(S)}
    z = {(i, s): pulp.LpVariable(f"z_{i}_{s}", 0, 1) for i in nodes for s in range(S)}
    zeta = {(t, s): pulp.LpVariable(f"zeta_{t}_{s}", 0, 1) for t in targets for s in range(S)}

    # objective: interdiction cost + average over scenarios of (detection cost + expected loss)
    interdiction_cost = pulp.lpSum(COST_PER_UNIT * arcs[a][1] * x[a] for a in arcs)
    second_stage = pulp.lpSum(
        (1.0 / S) * (
            pulp.lpSum(detection[k]["cost"] * D[k, s] for k in detection)
            + pulp.lpSum(loss[t] * zeta[t, s] for t in targets)
        )
        for s in range(S)
    )
    m += interdiction_cost + second_stage

    # first-stage budget (constraint 2)
    m += pulp.lpSum(arcs[a][1] * x[a] for a in arcs) <= budget_units

    for s, p in enumerate(scenarios):
        # constraint 7: attack starts at entry nodes with probability 1
        for e in entry:
            m += z[e, s] == 1
        # constraint 5: worst-case probability propagation, reduced if arc interdicted
        for (i, j) in arcs:
            m += z[j, s] >= p[(i, j)] * z[i, s] - x[(i, j)]
        # constraint 8: exactly one detection strategy   # TODO-P2: portfolio / first-stage
        m += pulp.lpSum(D[k, s] for k in detection) == 1
        # constraint 6: loss variable after detection
        for t in targets:
            for k, info in detection.items():
                resid = info["d"] if D_IS_RESIDUAL else (1 - info["d"])
                m += zeta[t, s] >= resid * z[t, s] - (1 - D[k, s])

    m.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[m.status]

    chosen_arcs = [a for a in arcs if x[a].value() > 0.5]
    det_votes = {k: sum(D[k, s].value() for s in range(S)) / S for k in detection}
    res = {
        "status": status,
        "objective": pulp.value(m.objective),
        "interdicted": chosen_arcs,
        "interdiction_cost": sum(COST_PER_UNIT * arcs[a][1] for a in chosen_arcs),
        "units_used": sum(arcs[a][1] for a in chosen_arcs),
        "detection_share": det_votes,
    }
    if verbose:
        print(f"Status            : {status}")
        print(f"Objective ($)     : {res['objective']:.2f}")
        print(f"Interdicted arcs  : {chosen_arcs}")
        print(f"Budget used       : {res['units_used']} / {budget_units} units "
              f"(${res['interdiction_cost']:.0f})")
        print(f"Detection chosen  : { {k: round(v, 2) for k, v in det_votes.items()} }")
    return res


if __name__ == "__main__":
    print(f"--- Base run: {len(scenarios)} scenarios, budget {BUDGET_UNITS} units ---")
    solve(scenarios)

    print("\n--- Budget sensitivity (like Table 12 in the paper) ---")
    for b in [0, 4, 8, 12, 20, 40]:
        r = solve(scenarios, budget_units=b, verbose=False)
        print(f"budget={b:>2} units -> objective ${r['objective']:>8.2f} | "
              f"arcs={len(r['interdicted']):>2} | used={r['units_used']:>2}")
