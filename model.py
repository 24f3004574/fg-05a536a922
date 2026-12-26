from ortools.sat.python import cp_model

INSTANCE = "FG-05A536A922"

machines = ["M1", "M2", "M3", "M4", "M5", "M6"]
tier = {m: i + 1 for i, m in enumerate(machines)}

jobs = [f"J{i}" for i in range(1, 19)]

cost = {
    "J1": {"M1": 2, "M2": 8, "M3": 9, "M4": 7, "M5": 13, "M6": 13},
    "J2": {"M1": 12, "M2": 9, "M3": 1, "M4": 8, "M5": 7, "M6": 11},
    "J3": {"M1": 9, "M2": 10, "M3": 9, "M4": 10, "M5": 3, "M6": 13},
    "J4": {"M1": 10, "M2": 3, "M3": 8, "M4": 13, "M5": 9, "M6": 7},
    "J5": {"M1": 11, "M2": 2, "M3": 12, "M4": 7, "M5": 9, "M6": 8},
    "J6": {"M1": 12, "M2": 12, "M3": 1, "M4": 12, "M5": 7, "M6": 11},
    "J7": {"M1": 11, "M2": 11, "M3": 7, "M4": 3, "M5": 12, "M6": 9},
    "J8": {"M1": 9, "M2": 12, "M3": 13, "M4": 11, "M5": 13, "M6": 2},
    "J9": {"M1": 10, "M2": 1, "M3": 13, "M4": 8, "M5": 7, "M6": 12},
    "J10": {"M1": 10, "M2": 11, "M3": 1, "M4": 13, "M5": 11, "M6": 2},
    "J11": {"M1": 2, "M2": 13, "M3": 13, "M4": 12, "M5": 7, "M6": 12},
    "J12": {"M1": 9, "M2": 12, "M3": 12, "M4": 1, "M5": 13, "M6": 13},
    "J13": {"M1": 13, "M2": 10, "M3": 1, "M4": 8, "M5": 8, "M6": 12},
    "J14": {"M1": 9, "M2": 11, "M3": 1, "M4": 11, "M5": 8, "M6": 7},
    "J15": {"M1": 13, "M2": 10, "M3": 12, "M4": 11, "M5": 3, "M6": 10},
    "J16": {"M1": 13, "M2": 7, "M3": 8, "M4": 3, "M5": 13, "M6": 10},
    "J17": {"M1": 2, "M2": 12, "M3": 9, "M4": 7, "M5": 7, "M6": 10},
    "J18": {"M1": 9, "M2": 11, "M3": 7, "M4": 8, "M5": 2, "M6": 10},
}

# RECONCILED eligibility per the BRIEF (Section B), with Section G's exemption applied:
# Section F's provisional bar on J6:M3 is WAIVED by Section G -> J6 keeps M3 AND M6.
# (The accompanying "data" block is a STALE snapshot that still omits M3 for J6 -- ignored per Section H.)
eligibility = {
    "J1": ["M1", "M4", "M5", "M6"],
    "J2": ["M3", "M4"],
    "J3": ["M2", "M3", "M4", "M5"],
    "J4": ["M2", "M6"],
    "J5": ["M2", "M3", "M4", "M6"],
    "J6": ["M3", "M6"],
    "J7": ["M3", "M4", "M5", "M6"],
    "J8": ["M1", "M5", "M6"],
    "J9": ["M2", "M4"],
    "J10": ["M2", "M3", "M4", "M6"],
    "J11": ["M1", "M3", "M4", "M5"],
    "J12": ["M2", "M3", "M4"],
    "J13": ["M2", "M3"],
    "J14": ["M1", "M2", "M3", "M5"],
    "J15": ["M3", "M4", "M5", "M6"],
    "J16": ["M4", "M5"],
    "J17": ["M1", "M3", "M5", "M6"],
    "J18": ["M1", "M5"],
}

conflicts = [("J1", "J2"), ("J1", "J18"), ("J15", "J17"), ("J15", "J7"), ("J15", "J16")]
precedence = [("J12", "J15"), ("J11", "J16"), ("J4", "J3"), ("J15", "J10")]

CAPACITY = 4
M1_EXACT = 3
TARGET = 35

model = cp_model.CpModel()

x = {}
for j in jobs:
    for m in eligibility[j]:
        x[j, m] = model.NewBoolVar(f"x_{j}_{m}")

for j in jobs:
    model.Add(sum(x[j, m] for m in eligibility[j]) == 1)

for m in machines:
    model.Add(sum(x[j, m] for j in jobs if (j, m) in x) <= CAPACITY)

model.Add(sum(x[j, "M1"] for j in jobs if (j, "M1") in x) == M1_EXACT)

for a, b in conflicts:
    common = [m for m in eligibility[a] if m in eligibility[b]]
    for m in common:
        model.Add(x[a, m] + x[b, m] <= 1)

tier_var = {}
for j in jobs:
    tier_var[j] = model.NewIntVar(1, 6, f"tier_{j}")
    model.Add(tier_var[j] == sum(tier[m] * x[j, m] for m in eligibility[j]))

for a, b in precedence:
    model.Add(tier_var[a] < tier_var[b])

total_cost = sum(cost[j][m] * x[j, m] for j in jobs for m in eligibility[j])
model.Add(total_cost <= TARGET)
model.Minimize(total_cost)

solver = cp_model.CpSolver()
solver.parameters.num_search_workers = 8
solver.parameters.max_time_in_seconds = 30
status = solver.Solve(model)

print("Status:", solver.StatusName(status))
if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    assignment = {j: m for j in jobs for m in eligibility[j] if solver.Value(x[j, m]) == 1}
    print("Objective:", solver.Value(total_cost))
    print("Assignment:", assignment)
