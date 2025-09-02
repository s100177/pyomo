"""
Pyomo.contrib.ga: A Genetic Algorithm solver for two-stage stochastic problems.

This module provides a framework to tackle stochastic optimization problems
where first-stage decisions are discrete and can be effectively searched by a
genetic algorithm, while second-stage decisions can be solved using traditional
Pyomo solvers.
"""

import numpy as np
import pyomo.environ as pyo
from pymoo.core.problem import Problem
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize
from pymoo.core.termination import Termination
from pymoo.termination.default import DefaultSingleObjectiveTermination


class PyomoProblem(Problem):
    """
    A pymoo Problem class that wraps a Pyomo-based fitness evaluation.

    This class is responsible for evaluating the fitness of a given set of
    first-stage decisions.
    """

    def __init__(
        self,
        first_stage_vars,
        fixed_costs,
        scenarios,
        create_second_stage_model,
        solver_name='glpk',
        executable=None,
    ):
        """
        Initializes the PyomoProblem.

        Args:
            first_stage_vars (list): A list of the names of the first-stage
                binary decision variables.
            fixed_costs (dict): A dictionary mapping first-stage variable
                names to their fixed costs.
            scenarios (dict): A dictionary defining the scenarios, including
                probabilities and scenario-specific data.
            create_second_stage_model (function): A function that takes a list
                of "on" first-stage variables and a scenario's data and returns
                a fully formed Pyomo model for the second-stage problem.
            solver_name (str): The name of the Pyomo solver to use for the
                second-stage subproblems (e.g., 'glpk').
            executable (str, optional): The full path to the solver
                executable. Defaults to None, which relies on the system PATH.
        """
        self.first_stage_vars = first_stage_vars
        self.fixed_costs = fixed_costs
        self.scenarios = scenarios
        self.create_second_stage_model = create_second_stage_model
        self.solver = pyo.SolverFactory(solver_name, executable=executable)

        if not self.solver.available():
            raise RuntimeError(
                f"Solver '{solver_name}' is not available. Please ensure it is "
                "installed and in your PATH."
            )

        super().__init__(
            n_var=len(first_stage_vars),
            n_obj=1,
            n_constr=0,
            xl=0,
            xu=1,
            vartype=bool,
            elementwise=True,  # Evaluate one solution at a time
        )

    def _evaluate(self, x, out, *args, **kwargs):
        """
        Evaluates a single candidate solution.

        Args:
            x (np.ndarray): A numpy array of binary values representing the
                first-stage decisions.
            out (dict): The output dictionary where results are stored.
        """
        # 1. Calculate first-stage cost
        first_stage_cost = sum(
            self.fixed_costs[var_name] * val
            for var_name, val in zip(self.first_stage_vars, x)
            if val > 0.5
        )

        # Get the list of "open" facilities for this candidate
        open_facilities = [
            var_name for var_name, val in zip(self.first_stage_vars, x) if val > 0.5
        ]

        # 2. Calculate expected second-stage cost
        expected_second_stage_cost = 0
        total_prob = 0

        for scenario_name, scenario_data in self.scenarios.items():
            prob = scenario_data['probability']
            total_prob += prob

            # Create and solve the second-stage model for this scenario
            model = self.create_second_stage_model(
                open_facilities, scenario_data['demands']
            )
            results = self.solver.solve(model, tee=False)

            # Handle infeasibility with a large penalty
            if results.solver.termination_condition != pyo.TerminationCondition.optimal:
                expected_second_stage_cost += prob * 1e12  # Large penalty
            else:
                expected_second_stage_cost += prob * pyo.value(model.obj)

        # It's good practice to ensure probabilities sum to 1
        if not np.isclose(total_prob, 1.0):
            raise ValueError("Scenario probabilities must sum to 1.")

        # 3. Total cost is the fitness value
        total_cost = first_stage_cost + expected_second_stage_cost
        out["F"] = total_cost


class GASolver:
    """
    A solver that uses a Genetic Algorithm to find solutions for two-stage
    stochastic Pyomo models.
    """

    def solve(
        self, problem_data, pop_size=50, n_gen=100, executable=None, verbose=False
    ):
        """
        Solves the stochastic problem using a Genetic Algorithm.

        Args:
            problem_data (dict): A dictionary containing all necessary data
                to define the problem. Must contain the keys:
                'first_stage_vars', 'fixed_costs', 'scenarios',
                'create_second_stage_model'.
            pop_size (int): The population size for the GA.
            n_gen (int): The number of generations for the GA to run.
            executable (str, optional): The full path to the solver
                executable. Defaults to None.
            verbose (bool): If True, prints the progress of the GA.

        Returns:
            A pymoo Result object containing the optimization results.
        """
        # Instantiate the pymoo Problem
        problem = PyomoProblem(
            first_stage_vars=problem_data['first_stage_vars'],
            fixed_costs=problem_data['fixed_costs'],
            scenarios=problem_data['scenarios'],
            create_second_stage_model=problem_data['create_second_stage_model'],
            solver_name=problem_data.get('solver_name', 'glpk'),
            executable=executable,
        )

        # Define the Genetic Algorithm
        algorithm = GA(
            pop_size=pop_size,
            sampling=BinaryRandomSampling(),
            crossover=TwoPointCrossover(),
            mutation=BitflipMutation(),
            eliminate_duplicates=True,
        )

        # Define the termination criterion
        termination = DefaultSingleObjectiveTermination(
            n_max_gen=n_gen, n_max_evals=10000  # A safeguard
        )

        # Run the optimization
        res = minimize(
            problem,
            algorithm,
            termination,
            seed=1,  # for reproducibility
            verbose=verbose,
            save_history=True,
        )

        return res
