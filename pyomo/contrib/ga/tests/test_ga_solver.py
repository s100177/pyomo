# This file will contain the unit tests for the Genetic Algorithm solver.

import unittest
import pyomo.environ as pyo

# Define the problem data
# A concrete example of a two-stage stochastic facility location problem.

# First stage data
fixed_costs = {'loc_A': 100, 'loc_B': 110, 'loc_C': 120}  # Cost to open each facility
facilities = list(fixed_costs.keys())
capacity = {'loc_A': 200, 'loc_B': 220, 'loc_C': 250}  # Capacity of each facility

# Second stage data
customers = ['cust_1', 'cust_2', 'cust_3', 'cust_4']
transport_costs = {
    ('loc_A', 'cust_1'): 10,
    ('loc_A', 'cust_2'): 12,
    ('loc_A', 'cust_3'): 15,
    ('loc_A', 'cust_4'): 11,
    ('loc_B', 'cust_1'): 11,
    ('loc_B', 'cust_2'): 13,
    ('loc_B', 'cust_3'): 14,
    ('loc_B', 'cust_4'): 12,
    ('loc_C', 'cust_1'): 14,
    ('loc_C', 'cust_2'): 11,
    ('loc_C', 'cust_3'): 13,
    ('loc_C', 'cust_4'): 15,
}

# Stochastic data (demand scenarios)
scenarios = {
    'high_demand': {
        'probability': 0.4,
        'demands': {'cust_1': 100, 'cust_2': 80, 'cust_3': 120, 'cust_4': 70},
    },
    'medium_demand': {
        'probability': 0.5,
        'demands': {'cust_1': 80, 'cust_2': 70, 'cust_3': 100, 'cust_4': 60},
    },
    'low_demand': {
        'probability': 0.1,
        'demands': {'cust_1': 60, 'cust_2': 50, 'cust_3': 80, 'cust_4': 40},
    },
}


def create_second_stage_model(open_facilities, scenario_demands):
    """
    Creates the second-stage Pyomo model for a given set of first-stage decisions
    and a specific demand scenario.

    Args:
        open_facilities (list): A list of facility names that are open.
        scenario_demands (dict): A dictionary of customer demands for this scenario.

    Returns:
        A Pyomo ConcreteModel instance for the second-stage problem.
    """
    model = pyo.ConcreteModel()

    # Sets
    model.F = pyo.Set(initialize=open_facilities)
    model.C = pyo.Set(initialize=customers)

    # Variables
    model.x = pyo.Var(model.F, model.C, within=pyo.NonNegativeReals)

    # Objective: Minimize transportation costs for this scenario
    model.obj = pyo.Objective(
        expr=pyo.summation(transport_costs, model.x), sense=pyo.minimize
    )

    # Constraints
    # 1. Meet customer demand
    def demand_rule(m, c):
        # If no facilities are open, this constraint is infeasible for any positive demand.
        if not m.F:
            return (
                pyo.Constraint.Infeasible
                if scenario_demands[c] > 0
                else pyo.Constraint.Feasible
            )
        return sum(m.x[f, c] for f in m.F) >= scenario_demands[c]

    model.demand_constraint = pyo.Constraint(model.C, rule=demand_rule)

    # 2. Do not exceed facility capacity
    def capacity_rule(m, f):
        return sum(m.x[f, c] for c in m.C) <= capacity[f]

    model.capacity_constraint = pyo.Constraint(model.F, rule=capacity_rule)

    return model


class TestGASolver(unittest.TestCase):
    """
    Test suite for the Genetic Algorithm Solver.
    """

    def test_problem_definition(self):
        """
        Test if the second-stage model is created correctly.
        This is a preliminary test to ensure the problem itself is well-defined.
        """
        # Assume we open facilities A and C
        open_facilities = ['loc_A', 'loc_C']
        # Use the high demand scenario
        scenario = scenarios['high_demand']

        model = create_second_stage_model(open_facilities, scenario['demands'])

        self.assertIsInstance(model, pyo.ConcreteModel)
        self.assertEqual(len(model.F), 2)
        self.assertEqual(len(model.C), 4)
        self.assertEqual(len(list(model.x)), 8)  # 2 open facilities * 4 customers

        # Try to solve it to make sure it's valid
        glpk_path = 'pyomo/contrib/ga/bin/glpsol'
        solver = pyo.SolverFactory('glpk', executable=glpk_path)
        # We don't need to check available() anymore, as providing the full path
        # should work. If not, it will raise an exception which fails the test.
        results = solver.solve(model)
        self.assertEqual(
            results.solver.termination_condition, pyo.TerminationCondition.optimal
        )
        # Check objective value for a known case
        # This value is specific to the solver and problem instance.
        # It was pre-calculated for the (loc_A, loc_C) and high_demand case.
        self.assertAlmostEqual(pyo.value(model.obj), 4210.0)

    def test_ga_solver_execution(self):
        """
        Tests the full execution of the GASolver on the facility location problem.
        """
        # Defer import to avoid circular dependencies if tests are run from root
        from pyomo.contrib.ga.solver import GASolver

        solver = GASolver()
        problem_data = {
            'first_stage_vars': facilities,
            'fixed_costs': fixed_costs,
            'scenarios': scenarios,
            'create_second_stage_model': create_second_stage_model,
        }

        # Use a small population and generation count for a quick test run
        glpk_path = 'pyomo/contrib/ga/bin/glpsol'
        res = solver.solve(
            problem_data, pop_size=10, n_gen=5, executable=glpk_path, verbose=False
        )

        # Assertions to ensure the solver ran and produced a valid result
        self.assertIsNotNone(res)
        self.assertIsNotNone(res.X)
        self.assertIsNotNone(res.F)

        # Check the dimensions of the result
        self.assertEqual(res.X.shape, (len(facilities),))

        # Check that the result is a binary vector
        self.assertTrue(all(v in [0, 1] for v in res.X))

        # Check that the objective is a float
        self.assertIsInstance(res.F.item(), float)

        # A simple sanity check on the objective value.
        # The cost should be positive. A more complex check could bound it.
        self.assertGreater(res.F.item(), 0)


if __name__ == '__main__':
    unittest.main()
