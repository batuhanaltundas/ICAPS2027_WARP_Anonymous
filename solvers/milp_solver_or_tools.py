"""
author: Anonymous
"""
import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import numpy as np
import torch

import time
import math

from ortools.sat.python import cp_model

class MILP_Solver():
    def __init__(self):
        self.name = "ORTools_Solver"
        
    def set_environment(self, env, rerun=False):
        # read the environment location and get the schedule file
        self.env = env
        schedule = env._get_schedule_from_file()
        if schedule is None or rerun:
            feasible, status, reward, self.schedule, _ = solve_with_MILP(env, time_limit=60*60)
            if not feasible:
                raise ValueError("The problem is infeasible")
        else:
            self.schedule = schedule
            
    def get_action(self, observation, greedy=False):
        num_tasks = len(self.schedule)
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        num_tasks_assigned = num_tasks - len(unassigned_tasks)
        return self.schedule[num_tasks_assigned], None, None, None
    
    def get_agent_probs(self, observation, greedy=True, adaptive_temperature=False):
        """Get agent probabilities
        Args:
            x (dict): Input data Observation
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of agent ID, agent probabilities, agent log probabilities
        """
        num_tasks = len(self.schedule)
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        num_tasks_assigned = num_tasks - len(unassigned_tasks)
        _, agent = self.schedule[num_tasks_assigned]
        
        agent_probs = np.zeros(self.env.num_agents)
        agent_probs[agent] = 1.0
        agent_log_probs = np.log(agent_probs + 1e-8)
        return agent, torch.tensor(agent_probs, requires_grad=False), torch.tensor(agent_log_probs, requires_grad=False)
    
    def get_task_probs(self, observation, agent_id, greedy=True, adaptive_temperature=False):
        """Get task probabilities
        Args:
            x (dict): Input data Observation
            agent_id (int): Agent ID
        Returns:
            tuple: Tuple of task ID, task probabilities, task log probabilities
        """
        num_tasks = len(self.schedule)
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        num_tasks_assigned = num_tasks - len(unassigned_tasks)
        task, _ = self.schedule[num_tasks_assigned]
        
        task_probs = np.zeros(len(unassigned_tasks))
        task_probs[task] = 1.0
        task_log_probs = np.log(task_probs + 1e-8)
        return task, torch.tensor(task_probs, requires_grad=False), torch.tensor(task_log_probs, requires_grad=False)


class MILP_Partial_Solver():
    def __init__(self):
        """ MILP Solver with partial schedule """
        self.name = "MILP_Partial_Solver"
        self.schedule = []
        self.feasible = True
        self.buffer = None
    
    def set_environment(self, env, rerun=False):
        self.step = 0
        self.env = env
        self.feasible = True
        self.partial_schedule = []
        self.schedule = []
        schedule = env._get_schedule_from_file()
        if schedule is None:
            feasible, status, reward, self.schedule, _ = solve_with_MILP(env, time_limit=60*60)
            if not feasible:
                raise ValueError("The problem is infeasible")
        else:
            self.schedule = schedule
            
    def get_action(self, observation, greedy=False):
        """ Get action based on the partial schedule """
        step = self.schedule[self.step]
        self.step += 1
        return step, None, None, None

    def get_action_from_partial(self, observation, greedy=False):
        """ Get action based on the partial schedule """
        if self.buffer is None:
            feasible, _, _, schedule, _ = solve_with_MILP_given_partial_schedule(self.env, self.partial_schedule)
            self.buffer = schedule[self.step]
        step = self.buffer
        self.buffer = None # TODO: Speed this up a bit.
        return step, None, None, None
            
        # if not self.feasible:
        #     # MILP will fail
        #     pass
        # else:
        #     self.feasible, _, _, schedule, _ = solve_with_MILP_given_partial_schedule(self.env, self.partial_schedule)
        #     if not self.feasible:
        #         # random
        #         pass
        #     self.partial_schedule.append(schedule[self.step])
        #     self.step += 1
        #     return self.partial_schedule[-1], None, None, None
        
    def get_agent_probs(self, observation, greedy=True, adaptive_temperature=False):
        """ Get agent probabilities based on the partial schedule """
        step = len(self.partial_schedule)
        if self.buffer is None:
            self.feasible, _, _, schedule, _ = solve_with_MILP_given_partial_schedule(self.env, self.partial_schedule)
            self.buffer = schedule[step]
        _, agent = self.buffer
        agent_probs = np.zeros(self.env.num_agents)
        agent_probs[agent] = 1.0
        agent_log_probs = np.log(agent_probs + 1e-8)
        return agent, torch.tensor([agent_probs]), agent_log_probs
        
    def get_task_probs(self, observation, agent_id, greedy=True, adaptive_temperature=False):
        """ Get task probabilities based on the partial schedule """
        step = len(self.partial_schedule)
        if self.buffer is None:
            self.feasible, _, _, schedule, _ = solve_with_MILP_given_partial_schedule(self.env, self.partial_schedule)
            self.buffer = schedule[step]
        task, agent = self.buffer
        self.partial_schedule.append((task, agent))
        self.buffer = None # reset buffer
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        # get the index of the task in the unassigned tasks
        task_assignment_id = np.where(unassigned_tasks == task)[0][0]
        # task_id = unassigned_tasks[task_assignment_id]
        
        task_probs = np.zeros(len(unassigned_tasks))
        task_probs[task_assignment_id] = 1.0
        log_probs = np.log(task_probs + 1e-8)
        return task, torch.tensor([task_probs]), log_probs

def get_constraints(env, verbose=False):
    M = 5
    M = math.ceil(env.deadline * M)

    solver = cp_model.CpSolver()
    model = cp_model.CpModel()
    if not model:
        raise Exception("Solver not found.")

    num_units = env.num_agents
    num_tasks = env.num_tasks

    # Variables

    # Aaj = assignment variable (indicates if Task j is assigned to agent a)
    A = {}
    for a in range(1, num_units+1):
        for j in range(num_tasks + 1):
            A[a, j] = model.NewBoolVar(f'A{a:03d}{j:03d}')

    # Xjk = sequencing variable (indicates if task j is assigned to agent a before task k)
    X = {}
    for j in range(num_tasks + 1):
        for k in range(num_tasks + 1):
            X[j, k] = model.NewBoolVar(f'X{j:03d}{k:03d}')
            # X[j, k] = model.new_bool_var(f'X{j:03d}{k:03d}')

    # sk = start time of task k
    s = {k: model.NewIntVar(0, M, f's{k:03d}') for k in range(num_tasks + 1)}
    # fk = finish time of task k
    f = {k: model.NewIntVar(0, M, f'f{k:03d}') for k in range(num_tasks + 1)}
        
    # The makespan of the entire schedule
    mk = model.NewIntVar(0, M, 'mk')

    # Constraints
    
    # Each task is assigned to exactly 1 agent
    for j in range(1, num_tasks + 1):
        model.Add(sum(A[a, j] for a in range(1, num_units + 1)) == 1)
        model.Add(X[0, j] == 1)

    # Adding sequencing constraints -
    # OR-Tools does not support Constraint Multiplication
    B = {}
    for j in range(1, num_tasks + 1):
        for k in range(1, num_tasks + 1):
            if j == k:
                continue
            B[j, k] = model.NewBoolVar(f'B{j:03d}{k:03d}')
            model.AddMaxEquality(B[j, k], [A[a, j] + A[a, k] - 1 for a in range(1, num_units + 1)])
            model.Add(X[j, k] + X[k, j] <= 2 - B[j, k])
            # model.Add(X[j, k] + X[k, j] <= sum(A[a, j] * A[a, k] for a in range(1, num_units + 1)))


            # # model.Add(X[j, k] + X[k, j] <= 1).OnlyEnforceIf(A[j, k] + A[k, j] == 2)
            # for a in range(1, num_units + 1):
            #     # (2 - A[a, j] - A[a, k]) * M + 1 >= X[j, k] + X[k, j]
            #     model.Add(X[j, k] + X[k, j] <= (2 - A[a, j] - A[a, k]) * M + 1)
            #     # -(2 - A[a, j] - A[a, k]) * M + 1 <= X[j, k] + X[k, j]
            #     model.Add(X[j, k] + X[k, j] >= -(2 - A[a, j] - A[a, k]) * M + 1)

            # model.Add(X[j, k] + X[k, j] <= (A[a, j] + A[a, k]))
            # sum_j = sum(A[a, j] for a in range(1, num_units + 1))
            # sum_k = sum(A[a, k] for a in range(1, num_units + 1))
            # if j != k:
            #     model.Add((sum([A[a, j] for a in range(1, num_units + 1)]) * sum([A[a, k] for a in range(1, num_units + 1)])) == X[j, k] + X[k, j])
    # Start and finish time constraints
    for k in range(1, num_tasks + 1):
        task = env.tasks[k - 1]
        model.Add(s[k] >= task.start_time)
        model.Add(f[k] <= task.end_time)
        model.Add(f[k] <= math.ceil(env.deadline))
        model.Add(mk >= f[k])
    # Makespan constraint
    # model.add_max_equality(mk, [f[k] for k in range(1, num_tasks + 1)])
    model.Add(mk <= math.ceil(env.deadline))
    # Initial assignments and sequencing
    for a in range(1, num_units+1):
        model.Add(A[a, 0] == 1)
        for j in range(1, num_tasks + 1):
            model.Add(X[j, 0] == 0)
            if j != 0:
                model.Add(X[0, j] == 1)
            task_j = j - 1
            if task_j in env.wait_time_constraints:
                wait_times = {dependency['prerequisite']: dependency['wait_time'] for dependency in env.wait_time_constraints[task_j]}
            else:
                wait_times = None
            for k in range(1, num_tasks + 1):
                if j == k: # Skip the same task
                    continue
                unit_id = a - 1
                task_k = k - 1
                if j == 0:
                    tt = env._get_agent_task_travel_time(unit_id, task_k)
                else:
                    tt = env._get_task_task_travel_time(unit_id, task_j, task_k)
                # dur = env._get_duration(unit_id, task_k)
                # print(__file__, "Dur:", dur, distance,)
                if wait_times is not None and task_k in wait_times:
                    # There is a wait time constraint between the two tasks, as such the constraint we are adding is sk_ > fj_
                    wait_time = wait_times[task_k]
                    model.Add(s[k] - f[j] >= wait_time)
                # if the j and k are assigned to a, and j comes before k, then account for the travel time
                model.Add(s[k] >= f[j] - M * (3 - A[a, k] - A[a, j] - X[j, k]) + math.ceil(tt))
                # # model.Add(s[k] - f[j] >= math.ceil(tt)).only_enforce_if([A[a, j], A[a, k], X[j, k]])
                # # if the task k is assigned to a, the task k should take more than dur amount of time
            dur = env._get_duration(unit_id, task_j)
            model.Add(f[j] >= s[j] - M * (1 - A[a, j]) + dur)
    return solver, (model, mk, X, A, s)

def solve_with_MILP(env, verbose=False, time_limit=None, threads=None):
    solver, mk = get_constraints(env, verbose)
    model, mk, X, A, sk = mk
    if time_limit is not None:
        # time_limit in seconds
        model.parameters.max_time_in_seconds = time_limit # set time limit in seconds
    
    # pool solutions to allow partial solutions
    
    model.Minimize(mk)
    time_start = time.perf_counter()
    status = solver.Solve(model)
    time_end = time.perf_counter()
    duration = time_end - time_start
    
    if verbose:
        if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            print('The optimal objective is', solver.Objective().Value())
        elif status in [cp_model.INFEASIBLE]:
            print("No feasible solution found.")
        else:
            print('Solver ended with status:', status)

    # if status in [cp_model.INFEASIBLE]:
    #     # if infeasible, return None
    #     return False, None, None, None, duration
    
    schedule = extract_schedule_from_solution(solver, model, env.num_agents, env.num_tasks, X, A, sk)
    
    return True, status, solver.value(mk), schedule, duration

def warmstart_MILP(env, schedule, verbose=False, time_limit=None):
    
    num_units = env.num_agents
    num_tasks = env.num_tasks
    
    # variables, constraints, objective = get_constraints(env, solver, verbose)
    solver, mk = get_constraints(env, verbose)
    model, mk, X, A, sk = mk
    model.Minimize(mk)

    
    assignment_map = {}
    for i, (task, agent) in enumerate(schedule):
        if agent not in assignment_map:
            assignment_map[agent] = []
        assignment_map[agent].append(task)
    
    warmstart_data = ([], [])
    for agent, tasks in assignment_map.items():
        for i, task in enumerate(tasks):
            warmstart_data[0].append(A[agent + 1, task + 1])
            warmstart_data[1].append(1)
            
            warmstart_data[0].append(X[0, task + 1])
            warmstart_data[1].append(1)
            for j, task in enumerate(tasks[0:i]):
                warmstart_data[0].append(X[task + 1, task + 1])
                warmstart_data[1].append(1)
    model.SetHint(warmstart_data[0], warmstart_data[1]) # set the warmstart data
                    
    if time_limit is not None:
        model.parameters.max_time_in_seconds = time_limit # set time limit in seconds
        
    time_start = time.perf_counter()
    status = solver.Solve(model)
    time_end = time.perf_counter()
    duration = time_end - time_start


    if verbose:
        if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            print('The optimal objective is', mk.solution_value())
        elif status in [cp_model.INFEASIBLE]:
            print("No feasible solution found.")
        else:
            print('Solver ended with status:', status)

    if status in [cp_model.INFEASIBLE, cp_model.MODEL_INVALID]:
        # if infeasible, return None
        return False, None, None, None, duration
    # Extract the solution
    
    schedule = extract_schedule_from_solution(solver, model, env.num_agents, env.num_tasks, X, A, sk)
    
    return True, status, mk.solution_value(), schedule, duration
# Continue with missing functions using Google OR-Tools

def extract_task_assignment(matrix_A, matrix_X, task_start_times):
    """ Extract the task assignment from the MILP solution 
    Args:
        matrix_A (np.ndarray): Assignment matrix (set to 1 if task j is assigned to agent a)
        matrix_X (np.ndarray): Sequencing matrix (set to 1 if task j is assigned to agent a before task k)
        task_start_times (np.ndarray): Start times of tasks
    Returns:
        list: List of tuples of task and agent assignment
    """
    agents, tasks = matrix_A.shape
    assignment_list = {}

    for agent in range(agents):
        assigned_tasks = np.where(matrix_A[agent, :] == 1)[0]
        order = np.sum(np.array(matrix_X[assigned_tasks]), axis=1) 
        indices = [i[0] for i in sorted(enumerate(order), key=lambda k: k[1], reverse=True)]
        for index in indices:
            assignment_list[assigned_tasks[index]] = agent
    schedule_order = np.argsort(task_start_times)

    return [(task, assignment_list[task]) for task in schedule_order if task in assignment_list.keys()]


def extract_schedule_from_solution(solver, model, num_agents, num_tasks, X, A, sk):
    """ Extract schedule from OR-Tools solution """
    Xjk_mat = np.zeros((num_tasks + 1, num_tasks + 1))
    Aaj_mat = np.zeros((num_agents, num_tasks + 1))
    
    task_start_times = np.zeros((num_tasks))

    for a in range(1, num_agents+1):
        for j in range(0, num_tasks + 1):
            Aaj_mat[a-1][j] = solver.value(A[a, j])
            
    for j in range(0, num_tasks + 1):
        for k in range(1, num_tasks + 1):
            Xjk_mat[j][k] = solver.value(X[j, k]) # .solution_value() # Get the value of Xjk
        if j > 0:
            task_start_times[j-1] = solver.value(sk[j]) # .solution_value() # Get the value of sk

    print(task_start_times)
    return extract_task_assignment(Aaj_mat[:, 1:], Xjk_mat[1:, 1:], task_start_times)


def solve_with_MILP_given_partial_schedule(env, partial_schedule, verbose=False):
    return warmstart_MILP(env, partial_schedule, verbose=verbose)