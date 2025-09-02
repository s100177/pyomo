# Genetic Algorithm (GA) for Stochastic Optimization

## Overview

This module provides a framework for using a Genetic Algorithm to solve two-stage stochastic optimization problems. It is designed for problems where the first-stage decisions are discrete (and potentially complex or non-convex), while the second-stage (scenario) subproblems are linear or otherwise easily solvable by traditional Pyomo solvers.

The core idea is to use the Genetic Algorithm as a high-level search strategy for the first-stage variables. For each candidate set of first-stage decisions, this framework evaluates the "fitness" by calculating the total cost, which includes the first-stage investment cost and the expected cost of the second-stage recourse decisions, averaged over all scenarios.

This approach is particularly useful for:
- Problems with binary or integer first-stage variables.
- When the first-stage problem structure is difficult to handle with traditional solvers.
- When the objective function is non-convex or has other complex characteristics.

## Included Solver

This module includes a pre-compiled binary of the **GLPK (GNU Linear Programming Kit)** solver, located in the `bin/` and `lib/` directories. The `GASolver` is configured to use this bundled solver by default, making the module self-contained and easy to use without requiring a separate solver installation.

## Example Usage

Below is a simple example demonstrating how to use the `GASolver` to solve a stochastic facility location problem.

```python
import pyomo.environ as pyo
from pyomo.contrib.ga.solver import GASolver

# 1. Define your problem data (condensed for brevity)
# (See pyomo/contrib/ga/tests/test_ga_solver.py for the full data)

facilities = ['loc_A', 'loc_B', 'loc_C']
fixed_costs = {'loc_A': 100, 'loc_B': 110, 'loc_C': 120}
capacity = {'loc_A': 200, 'loc_B': 220, 'loc_C': 250}
customers = ['cust_1', 'cust_2', 'cust_3', 'cust_4']
transport_costs = {
    ('loc_A', 'cust_1'): 10, ('loc_B', 'cust_1'): 11, ('loc_C', 'cust_1'): 14,
    ('loc_A', 'cust_2'): 12, ('loc_B', 'cust_2'): 13, ('loc_C', 'cust_2'): 11,
    # ... and so on for all facility-customer pairs
}
scenarios = {
    'high_demand': {
        'probability': 0.4,
        'demands': {'cust_1': 100, 'cust_2': 80, 'cust_3': 120, 'cust_4': 70}
    },
    'medium_demand': {
        'probability': 0.5,
        'demands': {'cust_1': 80, 'cust_2': 70, 'cust_3': 100, 'cust_4': 60}
    },
    # ... other scenarios
}

# 2. Create a function that builds the second-stage Pyomo model

def create_second_stage_model(open_facilities, scenario_demands):
    model = pyo.ConcreteModel()
    model.F = pyo.Set(initialize=open_facilities)
    model.C = pyo.Set(initialize=customers)
    model.x = pyo.Var(model.F, model.C, within=pyo.NonNegativeReals)
    model.obj = pyo.Objective(
        expr=sum(transport_costs[f,c] * model.x[f,c] for f in model.F for c in model.C),
        sense=pyo.minimize
    )
    def demand_rule(m, c):
        if not m.F:
            return pyo.Constraint.Infeasible
        return sum(m.x[f, c] for f in m.F) >= scenario_demands[c]
    model.demand_constraint = pyo.Constraint(model.C, rule=demand_rule)

    def capacity_rule(m, f):
        return sum(m.x[f, c] for c in m.C) <= capacity[f]
    model.capacity_constraint = pyo.Constraint(model.F, rule=capacity_rule)
    return model

# 3. Set up the problem_data dictionary and run the solver

if __name__ == '__main__':
    ga_solver = GASolver()

    problem_data = {
        'first_stage_vars': facilities,
        'fixed_costs': fixed_costs,
        'scenarios': scenarios,
        'create_second_stage_model': create_second_stage_model,
    }

    # The executable path is handled automatically if using the bundled solver
    res = ga_solver.solve(problem_data, pop_size=20, n_gen=25, verbose=True)

    print("\\n*** GA Solver Results ***")
    print(f"Best solution (facilities to open): {[f for f, selected in zip(facilities, res.X) if selected]}")
    print(f"Minimum total expected cost: {res.F.item():.2f}")

```
