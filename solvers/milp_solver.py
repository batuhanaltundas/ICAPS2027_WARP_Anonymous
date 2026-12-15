"""
author:  Anonymous
"""
import os
import sys
import inspect

import gurobipy

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import numpy as np

import time
from gurobipy import Model, Env, GRB, LinExpr

e = Env()



class MILP_Solver():
    def __init__(self):
        self.name = "MILP_Solver"
        
    def set_environment(self, env):
        # read the environment location and get the schedule file
        self.env = env
        # schedule = env._get_schedule_from_file()
        schedule = None
        if schedule is None:
            feasible, status, reward, self.schedule, duration, info = solve_with_MILP(env, time_limit=10)
            if not feasible:
                # raise ValueError("The problem is infeasible")
                print("The problem is infeasible")
                self.schedule = 'infeasible'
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
        return agent, agent_probs, agent_log_probs
    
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
        return task, task_probs, task_log_probs

class MILP_Partial_Solver():
    def __init__(self):
        """ MILP Solver with partial schedule """
        self.name = "MILP_Partial_Solver"
        self.schedule = []
        self.feasible = True
    
    def set_environment(self, env):
        self.step = 0
        self.env = env
        self.schedule = []
        self.feasible = True
        
    
    def get_action(self, observation, greedy=False):
        """ Get action based on the partial schedule """
        if not self.feasible:
            # MILP will fail
            pass
        else:
            self.feasible, _, _, schedule, _ = warmstart_MILP(self.env, self.schedule)
            if not self.feasible:
                # random
                pass
            return self.schedule[self.step], None, None, None
        
    def get_agent_probs(self, observation, greedy=True, adaptive_temperature=False):
        """ Get agent probabilities based on the partial schedule """
        
    def get_task_probs(self, observation, agent_id, greedy=True, adaptive_temperature=False):
        """ Get task probabilities based on the partial schedule """
                
        

def get_constraints(env, verbose=False, e1=None, penalty=False):
    M = 5
    M = env.deadline * M

    if e1 is None:
        e1 = e

    m = Model("Deterministic-Solver", env=e1)
    # m.setParam('Heuristics', 0)
    # m.setParam('RINS', 0)
    # m.params.Heuristics = 0

    num_units = env.num_agents
    num_tasks = env.num_tasks
    
    # Aaj = assignment variable (indicates if Task j is assigned to agent a)
    for a in range(1, num_units+1):
        for j in range(num_tasks + 1):
            Aaj = "A%03d%03d" % (a, j)
            m.addVar(vtype=GRB.BINARY, name=Aaj)

    # Xjk = sequencing variable (indicates if task j is assigned to agent a before task k)
    for j in range(0, num_tasks + 1):
        for k in range(num_tasks + 1):
            Xjk = "X%03d%03d" % (j, k)
            m.addVar(vtype=GRB.BINARY, name=Xjk)

    # Adding temporal variables -

    # sk = start time of task k
    for k in range(num_tasks+1):
        sk = "s%03d" % (k)
        m.addVar(vtype=GRB.INTEGER, name=sk)

    # fk = finish time of task k
    for k in range(num_tasks+1):
        fk = "f%03d" % (k)
        m.addVar(vtype=GRB.INTEGER, name=fk)

    # Add tardiness variables T_k
    for k in range(1, num_tasks + 1):
        T = "T%03d" % k
        m.addVar(vtype=GRB.CONTINUOUS, name=T)
        
    # Added capacity variables C_ai
    for a in range(1, num_units+1):
        # set initial capacity
        C_a0 = "C%03d000" % (a)
        m.addVar(vtype=GRB.INTEGER, name=C_a0)
        for i in range(1, num_tasks + 1):
            C_ai = "C%03d%03d" % (a, i)
            # set the lower bound of the capacity to be 0, upper bound to be max capacity of the agent
            m.addVar(vtype=GRB.INTEGER, name=C_ai)
            
            
    m.addVar(vtype=GRB.INTEGER, name="mk")
    m.update()

    # Adding Constraints

    ## Adding sequencing constraints -
    for j in range(1, num_tasks + 1):
        sum_j = LinExpr()
        for a in range(1, num_units+1):
            Aaj = "A%03d%03d" % (a, j)
            Aaj_ = m.getVarByName(Aaj)
            sum_j.add(Aaj_)
            for k in range(1, num_tasks + 1):
                if j == k:
                    continue
                Xjk = "X%03d%03d" % (j, k)
                Xjk_ = m.getVarByName(Xjk)
                Xkj = "X%03d%03d" % (k, j)
                Xkj_ = m.getVarByName(Xkj)

                Aak = "A%03d%03d" % (a, k)
                Aak_ = m.getVarByName(Aak)

                m.addConstr(Xjk_ + Xkj_ <= M * (2 - Aaj_ - Aak_) + 1, name=f"Seq_Logic_Inc_{j}_{k}")
                m.addConstr(Xjk_ + Xkj_ >= -M * (2 - Aaj_ - Aak_) + 1, name=f"Seq_Logic_Coh_{j}_{k}")
        # Can be assigned to only one agent
        m.addConstr(sum_j == 1, name=f"Assign_Unique_{j}")
                
    # Adding start and finish time constraints
    mk_ = m.getVarByName("mk")
    for k in range(1, num_tasks + 1):
        sk = "s%03d" % (k)
        sk_ = m.getVarByName(sk)
        fk = "f%03d" % (k)
        fk_ = m.getVarByName(fk)
        
        task = env.tasks[k-1]
        m.addConstr(sk_ >= task.start_time, name=f"Time_Window_Start_{k}")
        m.addConstr(fk_ <= task.end_time, name=f"Time_Window_End_{k}")
        m.addConstr(fk_ <= mk_, name=f"Makespan_Limit_{k}")

        
        # if 'soft_deadline' in task.__dict__():
        #     # weighted tardiness constraints
        #     T = "T%03d" % k
        #     T_ = m.getVarByName(T)
        #     soft_deadline = task.soft_deadline
        #     m.addConstr(T_ >= fk_ - soft_deadline)
        #     m.addConstr(T_ >= 0)

    
    for a in range(1, num_units+1):
        Aa0 = "A%03d000" % (a)
        Aa0_ = m.getVarByName(Aa0)
        m.addConstr(Aa0_ == 1, name=f"Agent_Start_{a}")

        m.addConstr(m.getVarByName("C%03d000" % (a)) == 0, name=f"Cap_Init_{a}") # env.agents[unit_id].max_capacity) # initial capacity is max capacity
        for j in range(0, num_tasks + 1):
            Xj0 = "X%03d000" % (j)
            Xj0_ = m.getVarByName(Xj0)
            m.addConstr(Xj0_ == 0, name=f"No_Return_Start_{j}")
            if j !=0:
                X0j = "X000%03d" % (j)
                X0j_ = m.getVarByName(X0j)
                m.addConstr(X0j_ == 1, name=f"Start_Node_Out_{j}")
            
            task_j = j - 1
            if task_j in env.wait_time_constraints:
                if len(env.wait_time_constraints[task_j]) == 0:
                    continue
                if isinstance(env.wait_time_constraints[task_j][0], tuple):
                    wait_times = {dependency[0]: dependency[1] for dependency in env.wait_time_constraints[task_j]}
                elif isinstance(env.wait_time_constraints[task_j][0], dict):
                    wait_times = {dependency['prerequisite']: dependency['wait_time'] for dependency in env.wait_time_constraints[task_j]}
                else:
                    raise ValueError(f"Wait time constraints should be either a set of tuples or a dictionary of prerequisite and wait time. {env.wait_time_constraints[task_j]}")
            else:
                wait_times = None
                
            ## Adding capacity constraints - C_ak = C_aj * X_ajk - cost_ak (capacity at jth task for agent a is capacity at ith task for agent a minus the cost of jth task for agent a)
            unit_id = a - 1
            max_capacity = env.agents[unit_id].max_capacity
            C_aj = "C%03d%03d" % (a, j) # Capacity of a when leaving task j
            cost_aj = env._get_cost(unit_id, task_j) if j !=0 else 0
            # print(f"Agent {a}, Task {j}, Cost: {cost_aj}, Capacity: {max_capacity}")
            C_aj_ = m.getVarByName(C_aj)
            m.addConstr(C_aj_ <= max_capacity, name=f"Cap_Max_{a}_{j}")
            m.addConstr(C_aj_ >= 0, name=f"Cap_Min_{a}_{j}")
            
            for k in range(1, num_tasks + 1):
                if j == k:
                    continue
                Xjk = "X%03d%03d" % (j, k)
                Xjk_ = m.getVarByName(Xjk)
                Aak = "A%03d%03d" % (a, k)
                Aak_ = m.getVarByName(Aak)
                Aaj = "A%03d%03d" % (a, j)
                Aaj_ = m.getVarByName(Aaj)
                sk = "s%03d" % (k)
                sk_ = m.getVarByName(sk)
                fk = "f%03d" % (k)
                fk_ = m.getVarByName(fk)
                sj = "s%03d" % (j)
                sj_ = m.getVarByName(sj)
                fj = "f%03d" % (j)
                fj_ = m.getVarByName(fj)
                
                # unit_id = a - 1
                task_k = k - 1
                if j == 0:
                    tt = env._get_agent_task_travel_time(unit_id, task_k)
                else:
                    tt = env._get_task_task_travel_time(unit_id, task_j, task_k)
                    
                dur = env._get_duration(unit_id, task_k)
                # print(__file__, "Dur:", dur, distance,)
                if wait_times is not None and task_k in wait_times:
                    # There is a wait time constraint between the two tasks, as such the constraint we are adding is sk_ > fj_
                    # m.addConstr(sj_ >= fk_) # j comes after k
                    # Replace with setting the booleans based on order
                    Xjk = "X%03d%03d" % (j, k)
                    Xjk_ = m.getVarByName(Xjk)
                    Xkj = "X%03d%03d" % (k, j)
                    Xkj_ = m.getVarByName(Xkj)
                    # Constraints to ensure j comes after k
                    # m.addConstr(Xjk_ == 0)
                    # m.addConstr(Xkj_ == 1)
                    # m.addConstr(sj_ >= fk_)
                    # # When we add the actual wait_time duration, we can add the following constraint
                    # wait_time = env.wait_targets[task_j][task_k]
                    wait_time = wait_times[task_k]
                    m.addConstr(sj_ - fk_ >= wait_time)
                # if the j and k are assigned to a, and j comes before k, then account for the travel time
                m.addConstr((sk_ - fj_) >= -M * (3 - Aak_ - Aaj_ - Xjk_) + tt, name=f"Time_Travel_{a}_{j}_{k}")
                # if the task k is assigned to a, the task k should take more than dur amount of time
                m.addConstr((fk_ - sk_) >= -M * (1 - Aak_) + dur, name=f"Duration_{k}")
                
        # Add capacity constraint such that sum of cost of tasks assigned to an agent is less than its capacity, using sum of A_ij * cost(i, j)
        m.addConstr(sum(m.getVarByName("A%03d%03d" % (a, j)) * env._get_cost(unit_id, j-1) for j in range(1, num_tasks + 1)) <= max_capacity, name=f"Cap_Assign_{a}")    
        # ## Adding capacity constraints - C_ak = C_aj * X_ajk - cost_ak (capacity at jth task for agent a is capacity at ith task for agent a minus the cost of jth task for agent a)
        # max_capacity = env.agents[unit_id].max_capacity
        # C_aj = "C%03d%03d" % (a, j) # Capacity of a when leaving task j

        # cost_aj = env._get_cost(unit_id, task_j) if j !=0 else 0


        # # Using Big-M method:
        # ## C_ak <= M ( 3 - A_ak - A_aj - X_jk_) + C_aj - cost_ak
        # C_ak = "C%03d%03d" % (a, k)
        # C_ak_ = m.getVarByName(C_ak)    
        # cost_ak = env._get_cost(unit_id, task_k) if k !=0 else 0
        # # m.addConstr(C_ak_ <= M * (3 - Aak_ - Aaj_ - Xjk_) + C_aj_ + cost_aj)
        # m.addConstr(C_ak_ <= max_capacity, name=f"Cap_Flow_Max_{a}_{k}")
        # m.addConstr(C_ak_ >= -M * (3 - Aak_ - Aaj_ - Xjk_) + C_aj_ + cost_ak, name=f"Cap_Flow_Link_{a}_{j}_{k}")
        
    ## Adding objective -
    # if obj == 1:
    # Reward = LinExpr()
    # for a in range(1, num_units+1):
    #     for j in range(1, num_tasks + 1):
    #         Aaj = "A%03d%03d" % (a, j)
    #         Aaj_ = m.getVarByName(Aaj)
    #         fj = "f%03d" % (j)
    #         fj_ = m.getVarByName(fj)
            
    #         end_time = (self.stn.edges[(S0, fj)]['weight'] - self.eps)
    #         r_val = 1*(1 - (fj_/end_time))
    #         Reward += r_val*Aaj_
    # m.setObjective(Reward, GRB.MAXIMIZE)
    return m, mk_

def record_opt_hit_callback(model, where):
    if where == GRB.Callback.MESSAGE:
        msg = model.cbGet(GRB.Callback.MSG_STRING)
        if msg:
            if "User MIP start did not produce a new incumbent solution" in msg:
                model._mipstart_rejected = True
            if "Time limit reached" in msg:
                model._timelimit_hit = True

    if where == GRB.Callback.MIPSOL:
        obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)  # new incumbent objective
        t = model.cbGet(GRB.Callback.RUNTIME)  # exact time now
        objbst = model.cbGet(GRB.Callback.MIPSOL_OBJBND) # current best bound (i.e. dual bound for minimization)
        # first time: initialize, later: update if strictly better (minimization)
        if not hasattr(model, "_last_incumbent") or obj < model._last_incumbent - 1e-9:
            model._last_incumbent = obj
            model._last_time = t
            model._last_dual_bound = objbst

        if not hasattr(model, "_primal_integral_data"):
            model._primal_integral_data = []
        if not hasattr(model, "_dual_bound_data"):
            model._dual_bound_data = []
        model._primal_integral_data.append((t, obj))
        model._dual_bound_data.append((t, objbst))
    if where == GRB.Callback.MIP:
        # Get current runtime
        runtime = model.cbGet(GRB.Callback.RUNTIME)
        # Get nodes explored so far
        nodes = model.cbGet(GRB.Callback.MIP_NODCNT)
        
        if nodes == 0:
            # Still in root phase (presolve, root relaxation, cuts)
            model._root_time = runtime
        else:
            # Now in Branch and Bound
            model._bb_time = runtime - model._root_time

def get_primal_integral_reward(model, upper_bound, time_limit, start_time):
    """ Get the primal integral reward based on the callback data """
    # While the Primal Integral requires optimal value, reward is the region outside the primal integral, so we use the upper bound, and time limit as the total time.

    # We essentially calculate the area above the primal integral curve up to the upper bound in y axis and to time limit in x axis, which is the reward we get based on the primal integral.
    if not hasattr(model, "_primal_integral_data"):
        model._primal_integral_data = [] # initialize if not present, this can happen if the callback was not called during optimization, for example if the optimization was very fast and no incumbent solution was found, or if the callback was not properly set.
    primal_integral_data = model._primal_integral_data
    if len(primal_integral_data) == 0:
        return 0.0, 0.0, upper_bound * time_limit # if no incumbent solution was found, the reward is 0, and the maximum area is upper_bound * time_limit
    
    maximum_area = upper_bound * time_limit # assume the optimal is 0, so the area is upper_bound * time_limit, used to normalize the reward between 0 and 1000.
    # add the last point at time limit with the last known objective value, if the last point is before time limit, to account for the area after the last incumbent solution found until the time limit.
    if primal_integral_data[-1][0] < time_limit:
        primal_integral_data.append((time_limit, primal_integral_data[-1][1]))
    
    primal_integral_reward = 0.0
    start_time = primal_integral_data[0][0]
    current_time = start_time
    for (t, obj) in primal_integral_data:
        if t - start_time > time_limit:
            break
        # area of the rectangle between current_time and t, with height upper_bound - obj
        primal_integral_reward += (t - current_time) * max(0.0, upper_bound - obj)
        current_time = t

    # normalize the reward between 0 and 1000
    primal_integral_reward_normalized = max(0.0, min(primal_integral_reward / maximum_area * 1000.0, 1000.0))
    return primal_integral_reward_normalized, primal_integral_reward, maximum_area # for logging purposes, we return the actual reward and maximum area as well.


def solve_with_MILP(env, verbose=False, time_limit=None, feasible_only=False, seed=10):
    """ Solve the MILP """
    num_units = env.num_agents
    num_tasks = env.num_tasks
    info = {}
    
    m, mk_ = get_constraints(env, verbose)
    
    # else: 
    if feasible_only: # relevant for generation of problems only
        m.setObjective(0, GRB.MINIMIZE)
    else:
        m.setObjective(mk_, GRB.MINIMIZE)

    if time_limit  and time_limit > 0:
        m.setParam(GRB.Param.TimeLimit, float(time_limit))

    # m.setParam('MIPGap', 0.075) # accept 7.5%

    # m.setParam('MIPGap', 0.1) # accept 10%

    # for problem generation, we could comment these out for faster generation.
    m.setParam("Threads", 1)
    m.setParam("Seed", seed)
    m.setParam("NodeFileStart", 0.5) # write node files to disk after 0.5 GB of memory is used
    m._last_incumbent = float("inf")
    m._last_time = None
    m._mipstart_rejected = False
    m._timelimit_hit = False

    # obj_expr = gurobipy.LinExpr()
    # for k in range(1, num_tasks + 1):
    #     T = "T%03d" % k
    #     T_ = m.getVarByName(T)
    #     weight = int(env.tasks[k - 1].importance * 1000)
    #     obj_expr.add(weight * T_)

    # m.setObjective(mk_, GRB.MINIMIZE)

    if time_limit and time_limit > 0:
        m.setParam(GRB.Param.TimeLimit, float(time_limit))
    time_start = time.perf_counter()
    m.optimize(record_opt_hit_callback)
    time_end = time.perf_counter()
    duration = time_end - time_start

    info["sol_time"] = duration
    info["optimal_found_t"] = m._last_time
    info["rejected_ws"] = m._mipstart_rejected
    info["timelimit_hit"] = m._timelimit_hit

    duration = time_end - time_start

    info["sol_time"] = duration
    info["optimal_found_t"] = m._last_time
    info["rejected_ws"] = m._mipstart_rejected
    info["timelimit_hit"] = m._timelimit_hit
    info["ObjVal"] = m.ObjVal if m.SolCount > 0 else None
    info["ObjBound"] = m.ObjBound if m.SolCount > 0 else None
    info["MIPGap"] = m.MIPGap if m.SolCount > 0 else None
    info["SolCount"] = m.SolCount
    info["NodesExplored"] = m.NodeCount
    info["RootTime"] = m._root_time if hasattr(m, "_root_time") else None
    info["BBTime"] = m._bb_time if hasattr(m, "_bb_time") else None

    # for k in range(1, num_tasks + 1):
    #     T = "T%03d" % k
    #     T_ = m.getVarByName(T)
    #     print(f"Tardiness T_{k}: {T_.X}")

    # if m.Status == GRB.OPTIMAL:
    #     print('The optimal objective is %g' % m.ObjVal)
    
    if verbose:
        # print("Status is ####", m.Status)
        status = m.Status
        if status == GRB.UNBOUNDED:
            print('The model cannot be solved because it is unbounded')
            # sys.exit(0)
        if status == GRB.OPTIMAL:
            print('The optimal objective is %g' % m.ObjVal)
            # sys.exit(0)
        if status != GRB.INF_OR_UNBD and status != GRB.INFEASIBLE:
            print('Optimization was stopped with status %d' % status)
            # sys.exit(0)
        if status == GRB.INFEASIBLE:
            # do IIS
            print('The model is infeasible; computing IIS')
            m.computeIIS()
            if m.IISMinimal:
                print('IIS is minimal\n')
            else:
                print('IIS is not minimal\n')
            print('\nThe following constraint(s) cannot be satisfied:')
            for c in m.getConstrs():
                if c.IISConstr:
                    print('%s' % c.ConstrName)
                    
    
    if m.Status == GRB.INFEASIBLE or m.SolCount == 0:
        print("The problem is infeasible returning None schedule")
        return False, m.Status, None, None, duration, info
    
    # build the schedule using assignment map
    obj = m.getObjective()
    Xjk_mat = np.zeros((num_tasks + 1, num_tasks + 1))
    Aaj_mat = np.zeros((num_units, num_tasks + 1))
    fk_mat = np.zeros(num_tasks)
    for a in range(1, num_units+1):
        for j in range(0, num_tasks + 1):
            Aaj = "A%03d%03d" % (a, j)
            Aaj_ = m.getVarByName(Aaj)
            # if j is assigned to a, set the value in the matrix
            if Aaj_.X == 1: Aaj_mat[a-1][j] = Aaj_.X
            for k in range(1, num_tasks + 1):
                Xjk = "X%03d%03d" % (j, k)
                Xjk_ = m.getVarByName(Xjk)
                fk = "f%03d" % (k)
                fk_ = m.getVarByName(fk)
                # print(fk_)
                fk_mat[k-1] = fk_.Xn
                # if j comes after k, set the value in the matrix
                if Xjk_.X == 1: Xjk_mat[j][k] = Xjk_.X
    
    # get start time for each task
    task_start_times = np.zeros((num_tasks))
    for k in range(1, num_tasks + 1):
        sk = "s%03d" % (k)
        sk_ = m.getVarByName(sk)
        task_start_times[k-1] = sk_.Xn
        
    # print('\n'.join([' '.join([str(int(Xjk_mat[i][j])) for j in range(num_tasks+1)]) for i in range(num_tasks+1)]))
    schedule = extract_task_assignment(Aaj_mat[0:, 1:], Xjk_mat[1:, 1:], task_start_times)

    if verbose:
        print("Schedule - ", schedule)
        print(obj.getValue())
        m.write("my_model.lp")
        print("\nXjk - \n", Xjk_mat)
        print("\n Aaj - \n", Aaj_mat)
        print("\n fk - \n", fk_mat)
        
    # print(obj.getValue())
    
    return True, m.Status, obj.getValue(), schedule, duration, info

def warmstart_MILP(env, schedule, verbose=False, time_limit=None, seed=10, use_heuristics=0, milp_seeds=[10]):
    """ Solve the MILP given a schedule to warmstart the optimizer
    Args:
        env (SchedulingEnvironment): Environment
        schedule (list): Schedule to warmstart the optimizer
    Returns:
        tuple: Tuple of feasible, status, reward, schedule, duration
    """
    preparation_start = time.perf_counter()
    num_units = env.num_agents
    num_tasks = env.num_tasks
    info = {}
    
    construction_start = time.perf_counter()
    m, mk_ = get_constraints(env, verbose)
    construction_time = time.perf_counter() - construction_start

    # m.setParam('OutputFlag', 1)
    # m.setParam(GRB.Param.StartNodeLimit, 100000.0)

    # if num_units * num_tasks <= 200:
    #     print("Keep StartNodeLimit Default.")
    # elif num_units * num_tasks <= 500:
    #     m.setParam(GRB.Param.StartNodeLimit, 1000)
    # else:
    #     m.setParam(GRB.Param.StartNodeLimit, 10000)

    # obj_expr = gurobipy.LinExpr()
    # for k in range(1, num_tasks + 1):
    #     T = "T%03d" % k
    #     T_ = m.getVarByName(T)
    #     weight = int(env.tasks[k - 1].importance * 1000)
    #     obj_expr.add(weight * T_)
    #
    # m.setObjective(obj_expr, GRB.MINIMIZE)
    m.setObjective(mk_, GRB.MINIMIZE)

    # In your objective function setup
    # penalty_for_unassigned = env.deadline * 0.5
    # obj_expr = gurobipy.LinExpr()
    # obj_expr.add(mk_)
    #
    # for j in range(1, num_tasks + 1):
    #     sum_assigned = gurobipy.LinExpr()
    #     for a in range(1, num_units + 1):
    #         sum_assigned.add(m.getVarByName(f"A{a:03d}{j:03d}"))
    #
    #     # Add penalty: Cost += Penalty * (1 - is_assigned)
    #     obj_expr.add(penalty_for_unassigned * (1 - sum_assigned))
    #
    # m.setObjective(obj_expr, GRB.MINIMIZE)
    
    # access the variables and add the warmstart constraints
    # get an assignment map
    assignment_map = {}
    for i, (task, agent) in enumerate(schedule):
        if agent not in assignment_map:
            assignment_map[agent] = []
        assignment_map[agent].append(task)

    # construct the task assignment
    for agent, tasks in assignment_map.items():
        for i, task in enumerate(tasks):
            # if i > 0:
            #     break
            Aaj = "A%03d%03d" % (agent+1, task+1)
            Aaj_ = m.getVarByName(Aaj)
            Aaj_.start = 1

            X0j_ = m.getVarByName("X000%03d" % (task+1))
            X0j_.start = 1

            for task_prev in tasks[:i]:
                Xjk = "X%03d%03d" % (task_prev+1, task+1)
                Xjk_ = m.getVarByName(Xjk)
                # j comes before k
                Xjk_.start = 1

    # apply_clean_binary_start(m, env, schedule)
    # apply_hint(m, env, schedule)

    if time_limit  and time_limit > 0:
        # print("Setting time limit to ", time_limit)
        m.setParam(GRB.Param.TimeLimit, float(time_limit))
        m.setParam('TimeLimit', float(time_limit))

    if use_heuristics != 0:
        m.params.Heuristics = 0 # Turn off heuristics
        m.params.RINS = 0 # Relaxation Induced Neighborhood Search (RINS) off
        m.params.PumpPasses = 0 # Feasibility pump off

    # m.setParam('MIPGap', 0.1) # accept 10%
    # for problem generation, we could comment these out for faster generation.
    m.setParam("Threads", 1)
    m.setParam("NodeFileStart", 0.5) # Start writing node files to disk after 0.5 GB of memory is used
    # if len(milp_seeds) > 1:
    #     models = []
    #     info["sol_time"] = []
    #     info["optimal_found_t"] = []
    #     info["rejected_ws"] = []
    #     info["timelimit_hit"] = []
    #     info["ObjVal"] = []
    #     info["ObjBound"] = []
    #     info["MIPGap"] = []
    #     info["SolCount"] = []
    #     info["NodesExplored"] = []
    #     info["RootTime"] = []
    #     info["BBTime"] = []
    #     info['PrimalData'] = []
    #     info['DualData'] = []
    #     info["PrimalIntegralReward"] = []
    #     info["PrimalIntegralReward_NonNormalized"] = []
    #     info["PrimalIntegralUpperBound"] = []
    #     info["Seeds"] = milp_seeds

    #     returns = ([], [] , [], [], [], [])
    #     for seed in milp_seeds:
    #         # set the seed for reproducibility
    #         # m.setParam("Seed", seed)
    #         model_at_seed = m.copy()
    #         model_at_seed.setParam("Seed", seed)
    #         models.append(model_at_seed)
    #         models[-1]._last_incumbent = float("inf")
    #         models[-1]._last_time = None
    #         models[-1]._mipstart_rejected = False
    #         models[-1]._timelimit_hit = False
    #         time_start = time.perf_counter()
    #         models[-1].optimize(record_opt_hit_callback)
    #         time_end = time.perf_counter()
    #         duration = time_end - time_start

    #         info["sol_time"].append(duration)
    #         info["optimal_found_t"].append(models[-1]._last_time)
    #         info["rejected_ws"].append(models[-1]._mipstart_rejected)
    #         info["timelimit_hit"].append(models[-1]._timelimit_hit)
    #         info["ObjVal"].append(models[-1].ObjVal if models[-1].SolCount > 0 else None)
    #         info["ObjBound"].append(models[-1].ObjBound if models[-1].SolCount > 0 else None)
    #         info["MIPGap"].append(models[-1].MIPGap if models[-1].SolCount > 0 else None)
    #         info["SolCount"].append(models[-1].SolCount)
    #         info["NodesExplored"].append(models[-1].NodeCount)
    #         info["RootTime"].append(models[-1]._root_time if hasattr(models[-1], "_root_time") else None)
    #         info["BBTime"].append(models[-1]._bb_time if hasattr(models[-1], "_bb_time") else None)
    #         info['PrimalData'].append(models[-1]._primal_integral_data if hasattr(models[-1], "_primal_integral_data") else [])
    #         info['DualData'].append(models[-1]._dual_bound_data if hasattr(models[-1], "_dual_bound_data") else [])

    #         primal_integral_reward, primal_integral_reward_non_normalized, primal_integral_upper_bound = get_primal_integral_reward(models[-1], upper_bound=env.deadline, time_limit=time_limit, start_time=time_start)
    #         info["PrimalIntegralReward"].append(primal_integral_reward)
    #         info["PrimalIntegralReward_NonNormalized"].append(primal_integral_reward_non_normalized)
    #         info["PrimalIntegralUpperBound"].append(primal_integral_upper_bound)

    #         if models[-1].Status == GRB.INFEASIBLE or models[-1].SolCount == 0:
    #             print(f"The problem is infeasible for seed {seed}, returning None schedule")
 



    # else:
    seed = milp_seeds[0]
    m.setParam("Seed", seed)

    m._last_incumbent = float("inf")
    m._last_time = None
    m._mipstart_rejected = False
    m._timelimit_hit = False

    setup_time = max(0.0, time.perf_counter() - preparation_start - construction_time)
    # time to solve the MILP
    time_start = time.perf_counter()
    # solve the MILP
    m.optimize(record_opt_hit_callback)
    time_end = time.perf_counter()
    
    duration = time_end - time_start

    info['ModelConstructionTime'] = construction_time
    info['WarmStartSetupTime'] = setup_time
    info["sol_time"] = duration
    info["optimal_found_t"] = m._last_time
    info["rejected_ws"] = m._mipstart_rejected
    info["timelimit_hit"] = m._timelimit_hit
    info["ObjVal"] = m.ObjVal if m.SolCount > 0 else None
    info["ObjBound"] = m.ObjBound if m.SolCount > 0 else None
    info["MIPGap"] = m.MIPGap if m.SolCount > 0 else None
    info["SolCount"] = m.SolCount
    info["NodesExplored"] = m.NodeCount
    info["RootTime"] = m._root_time if hasattr(m, "_root_time") else None
    info["BBTime"] = m._bb_time if hasattr(m, "_bb_time") else None
    
    # record primal and dual for later integral calculation, as primal-dual integral is a feasible metric to use.
    info['PrimalData'] = m._primal_integral_data if hasattr(m, "_primal_integral_data") else []
    info['DualData'] = m._dual_bound_data if hasattr(m, "_dual_bound_data") else []

    primal_integral_reward, primal_integral_reward_non_normalized, primal_integral_upper_bound = get_primal_integral_reward(m, upper_bound=env.deadline, time_limit=time_limit, start_time=time_start)
    info["PrimalIntegralReward"] = primal_integral_reward
    info["PrimalIntegralReward_NonNormalized"] = primal_integral_reward_non_normalized
    info["PrimalIntegralUpperBound"] = primal_integral_upper_bound

    # if m.Status == GRB.OPTIMAL:
    #     print('The optimal objective is %g' % m.ObjVal)
    
    if verbose:
        # print("Status is ####", m.Status)
        status = m.Status
        if status == GRB.UNBOUNDED:
            print('The model cannot be solved because it is unbounded')
            # sys.exit(0)
        if status == GRB.OPTIMAL:
            print('The optimal objective is %g' % m.ObjVal)
            # sys.exit(0)
        if status != GRB.INF_OR_UNBD and status != GRB.INFEASIBLE:
            print('Optimization was stopped with status %d' % status)
            # sys.exit(0)
        if status == GRB.INFEASIBLE:
            # do IIS
            print('The model is infeasible; computing IIS')
            m.computeIIS()
            if m.IISMinimal:
                print('IIS is minimal\n')
            else:
                print('IIS is not minimal\n')
            print('\nThe following constraint(s) cannot be satisfied:')
            for c in m.getConstrs():
                if c.IISConstr:
                    print('%s' % c.ConstrName)
    if m.Status == GRB.INFEASIBLE or m.SolCount == 0:
        return False, m.Status, None, None, duration, info
    
    # build the schedule using assignment map
    obj = m.getObjective()
    Xjk_mat = np.zeros((num_tasks + 1, num_tasks + 1))
    Aaj_mat = np.zeros((num_units, num_tasks + 1))
    fk_mat = np.zeros(num_tasks)
    for a in range(1, num_units+1):
        for j in range(0, num_tasks + 1):
            Aaj = "A%03d%03d" % (a, j)
            Aaj_ = m.getVarByName(Aaj)
            # if j is assigned to a, set the value in the matrix
            if Aaj_.X == 1: Aaj_mat[a-1][j] = Aaj_.X
            for k in range(1, num_tasks + 1):
                Xjk = "X%03d%03d" % (j, k)
                Xjk_ = m.getVarByName(Xjk)
                fk = "f%03d" % (k)
                fk_ = m.getVarByName(fk)
                # print(fk_)
                fk_mat[k-1] = fk_.Xn
                # if j comes after k, set the value in the matrix
                if Xjk_.X == 1: Xjk_mat[j][k] = Xjk_.X
    
    # get start time for each task
    task_start_times = np.zeros((num_tasks))
    for k in range(1, num_tasks + 1):
        sk = "s%03d" % (k)
        sk_ = m.getVarByName(sk)
        task_start_times[k-1] = sk_.Xn
        
    # print('\n'.join([' '.join([str(int(Xjk_mat[i][j])) for j in range(num_tasks+1)]) for i in range(num_tasks+1)]))
    schedule = extract_task_assignment(Aaj_mat[0:, 1:], Xjk_mat[1:, 1:], task_start_times)

    if verbose:
        print("Schedule - ", schedule)
        print(obj.getValue())
        m.write("my_model.lp")
        print("\nXjk - \n", Xjk_mat)
        print("\n Aaj - \n", Aaj_mat)
        print("\n fk - \n", fk_mat)
    
    return True, m.Status, obj.getValue(), schedule, duration, info


def diagnose_warmstart_infeasibility(env, schedule, verbose=True):

    print("\n--- Starting Warmstart Diagnosis ---")

    # 1. Generate the base model
    m, mk_ = get_constraints(env, verbose=False)

    m.setObjective(mk_, GRB.MINIMIZE)

    # 2. Parse the schedule to organize tasks by agent
    assignment_map = {}
    for i, (task, agent) in enumerate(schedule):
        if agent not in assignment_map:
            assignment_map[agent] = []
        assignment_map[agent].append(task)

    print(f"Fixing variables for {len(schedule)} assigned tasks...")

    # 3. Fix the variables in the model strictly to the schedule values
    try:
        for agent, tasks in assignment_map.items():
            # Agent IDs in model are 1-based, tasks are 0-based (converted to 1-based for vars)
            agent_idx = agent + 1

            for i, task in enumerate(tasks):
                task_idx = task + 1

                # --- Fix Assignment Variable (Aaj) ---
                # Force Agent 'a' to do Task 'j'
                Aaj_name = "A%03d%03d" % (agent_idx, task_idx)
                Aaj_var = m.getVarByName(Aaj_name)
                if Aaj_var:
                    Aaj_var.LB = 1.0
                    Aaj_var.UB = 1.0
                else:
                    print(f"Warning: Variable {Aaj_name} not found.")

                # --- Fix Start Node Sequence (X0j) ---
                # If this is the first task for the agent, link it to the dummy start node 0
                if i == 0:
                    X0j_name = "X000%03d" % (task_idx)
                    X0j_var = m.getVarByName(X0j_name)
                    if X0j_var:
                        X0j_var.LB = 1.0
                        X0j_var.UB = 1.0

                # --- Fix Task Sequencing (Xjk) ---
                # Ensure the order provided in the list is enforced
                # If tasks are [A, B, C], enforce A->B, A->C, B->C
                for next_task in tasks[i + 1:]:
                    next_task_idx = next_task + 1

                    # Variable indicating current task comes before next task
                    Xjk_name = "X%03d%03d" % (task_idx, next_task_idx)
                    Xjk_var = m.getVarByName(Xjk_name)

                    if Xjk_var:
                        Xjk_var.LB = 1.0
                        Xjk_var.UB = 1.0

    except Exception as e:
        print(f"Error setting variable bounds: {e}")
        return

    # 4. Optimize the model with fixed variables
    print("Solving model with fixed warmstart variables...")
    m.setParam('OutputFlag', 1 if verbose else 0)
    m.optimize()

    # 5. Handle Infeasibility
    if m.Status == GRB.INFEASIBLE:
        print("\n!!! Model is INFEASIBLE with this schedule !!!")
        print("Computing Irreducible Inconsistent Subsystem (IIS)...")

        m.computeIIS()

        print("\nThe following constraints are conflicting:")
        print("-" * 50)

        found_conflict = False
        for c in m.getConstrs():
            if c.IISConstr:
                found_conflict = True
                print(f"Conflict Constraint Name: {c.ConstrName}")
                # Optional: Print the actual linear expression of the constraint if helpful
                # print(f"  Equation: {m.getRow(c)} {c.Sense} {c.RHS}")

        if not found_conflict:
            # Sometimes bounds cause issues, check variables
            print("No explicit constraints found in IIS. Checking Variable Bounds...")
            for v in m.getVars():
                if v.IISLB > 0 or v.IISUB > 0:
                    print(f"Conflict Variable Bound: {v.VarName}")

        print("-" * 50)
        print("Tip: 'Capacity' constraints usually indicate the agent is full.")
        print("Tip: 's' or 'f' (time) constraints imply the schedule violates time windows or travel times.")

        # Write the IIS to a file for visual inspection in a text editor
        m.write("diagnosis_iis.ilp")
        print("IIS written to 'diagnosis_iis.ilp'")

    elif m.Status == GRB.OPTIMAL:
        print("The warmstart is actually FEASIBLE when variables are fixed.")
        print(f"Objective Value: {m.ObjVal}")
        print(
            "If the solver rejected it previously as a MIP Start, the previous objective might have been worse than the cutoff, or numerical issues occurred.")

    else:
        print(f"Optimization ended with status code: {m.Status}")



def extract_task_assignment(matrix_A, matrix_X, task_start_times):
    """ Extract the task assignment from the MILP solution 
    Args:
        matrix_A (np.ndarray): Assignment matrix (set to 1 if task j is assigned to agent a)
        matrix_X (np.ndarray): Sequencing matrix (set to 1 if task j is assigned to agent a before task k)
    Returns:
        list: List of tuples of task and agent assignment
    """
    #print(matrix_A,"\n",  matrix_X)
    agents, tasks = matrix_A.shape
    assignment_list = {}

    # print("sum of data", np.sum(np.array(matrix_X), axis=1))
    for agent in range(agents):
        assigned_tasks = np.where(matrix_A[agent, :] == 1)[0]
        #print(agent, assigned_tasks)
        order = np.sum(np.array(matrix_X[assigned_tasks]), axis=1) 
        # print("matrixX\n", matrix_X[assigned_tasks], order)
        indices = [i[0] for i in sorted(enumerate(order), key=lambda k: k[1], reverse=True)]
        #print(assigned_tasks[indices])
        for index in indices:
            assignment_list[assigned_tasks[index]] = agent
    schedule_order = np.argsort(task_start_times)

    return [(task, assignment_list[task]) for task in schedule_order if task in assignment_list.keys()]


def solve_with_MILP_given_partial_schedule(env, partial_schedule, verbose=False):
    """ Solve the MILP given a partial schedule """
    
    # deconstruct the partial schedule for each agent
    deconstructed_schedule = {}
    for task, agent in partial_schedule:
        if agent not in deconstructed_schedule:
            deconstructed_schedule[agent] = []
        deconstructed_schedule[agent].append(task)

    num_units = env.num_agents
    num_tasks = env.num_tasks
    
    m, mk_ = get_constraints(env, verbose)
    
    # add the partial schedule constraints
    for agent, tasks in deconstructed_schedule.items():
        for i, task in enumerate(tasks):
            # enforce that the task is assigned to the agent
            Aaj = "A%03d%03d" % (agent+1, task+1)
            Aaj_ = m.getVarByName(Aaj)
            m.addConstr(Aaj_ == 1)
            # enforce that the task comes after the 0th task
            X0j_ = m.getVarByName("X000%03d" % (task+1))
            m.addConstr(X0j_ == 1)
            # enforce that the task order for any previous task
            if i > 0:
                Xjk = "X%03d%03d" % (tasks[i-1]+1, task+1)
                Xjk_ = m.getVarByName(Xjk)
                m.addConstr(Xjk_ == 1)
    
    # solve the MILP
    
    # else: 
    # m.setObjective(mk_, GRB.MINIMIZE)
    obj_expr = gurobipy.LinExpr()
    for k in range(1, num_tasks + 1):
        T = "T%03d" % k
        T_ = m.getVarByName(T)
        weight = int(env.tasks[k - 1].importance * 1000)
        obj_expr.add(weight * T_)

    m.setObjective(obj_expr, GRB.MINIMIZE)


    time_start = time.perf_counter()
    m.optimize()
    time_end = time.perf_counter()
    duration = time_end - time_start
    if verbose:
        # print("Status is ####", m.Status)
        status = m.Status
        if status == GRB.UNBOUNDED:
            print('The model cannot be solved because it is unbounded')
            # sys.exit(0)
        if status == GRB.OPTIMAL:
            print('The optimal objective is %g' % m.ObjVal)
            # sys.exit(0)
        if status != GRB.INF_OR_UNBD and status != GRB.INFEASIBLE:
            print('Optimization was stopped with status %d' % status)
            # sys.exit(0)
        if status == GRB.INFEASIBLE:
            # do IIS
            print('The model is infeasible; computing IIS')
            m.computeIIS()
            if m.IISMinimal:
                print('IIS is minimal\n')
            else:
                print('IIS is not minimal\n')
            print('\nThe following constraint(s) cannot be satisfied:')
            for c in m.getConstrs():
                if c.IISConstr:
                    print('%s' % c.ConstrName)
    if m.Status == GRB.INFEASIBLE:
        return False, m.Status, None, None, duration
    
    # build the schedule using assignment map
    obj = m.getObjective()
    Xjk_mat = np.zeros((num_tasks + 1, num_tasks + 1))
    Aaj_mat = np.zeros((num_units, num_tasks + 1))
    fk_mat = np.zeros(num_tasks)
    for a in range(1, num_units+1):
        for j in range(0, num_tasks + 1):
            Aaj = "A%03d%03d" % (a, j)
            Aaj_ = m.getVarByName(Aaj)
            # if j is assigned to a, set the value in the matrix
            if Aaj_.X == 1: Aaj_mat[a-1][j] = Aaj_.X
            for k in range(1, num_tasks + 1):
                Xjk = "X%03d%03d" % (j, k)
                Xjk_ = m.getVarByName(Xjk)
                fk = "f%03d" % (k)
                fk_ = m.getVarByName(fk)
                # print(fk_)
                fk_mat[k-1] = fk_.Xn
                # if j comes after k, set the value in the matrix
                if Xjk_.X == 1: Xjk_mat[j][k] = Xjk_.X
    
    # get start time for each task
    task_start_times = np.zeros((num_tasks))
    for k in range(1, num_tasks + 1):
        sk = "s%03d" % (k)
        sk_ = m.getVarByName(sk)
        task_start_times[k-1] = sk_.Xn
        
    # print('\n'.join([' '.join([str(int(Xjk_mat[i][j])) for j in range(num_tasks+1)]) for i in range(num_tasks+1)]))
    schedule = extract_task_assignment(Aaj_mat[0:, 1:], Xjk_mat[1:, 1:], task_start_times)

    if verbose:
        print("Schedule - ", schedule)
        print(obj.getValue())
        m.write("my_model.lp")
        print("\nXjk - \n", Xjk_mat)
        print("\n Aaj - \n", Aaj_mat)
        print("\n fk - \n", fk_mat)
    
    return True, m.Status, obj.getValue(), schedule, duration


def test_schedule_duration_with_warmstart(env, schedule, tl=0, verbose=False):
    num_units = env.num_agents
    num_tasks = env.num_tasks

    e_warmstart = Env()

    m, mk_ = get_constraints(env, verbose, e_warmstart)

    # Disable heuristics to test the given schedule
    # m.setParam("Heuristics", 0.00)

    m.setObjective(mk_, GRB.MINIMIZE)

    assignment_map = {}
    for task, agent in schedule:
        if agent not in assignment_map:
            assignment_map[agent] = []
        assignment_map[agent].append(task)

    # construct the task assignment
    for agent, tasks in assignment_map.items():
        for i, task in enumerate(tasks):
            Aaj = "A%03d%03d" % (agent + 1, task + 1)
            Aaj_ = m.getVarByName(Aaj)
            Aaj_.start = 1  # set assignment warmstart for agent task pair

            X0j_ = m.getVarByName("X000%03d" % (task + 1))
            X0j_.start = 1  # set the 0th task warmstart

            for j, task in enumerate(tasks[0:i]):
                Xjk = "X%03d%03d" % (tasks[i - 1] + 1, task + 1)
                Xjk_ = m.getVarByName(Xjk)
                # j comes before k
                Xjk_.start = 1

    # set a time limit for optimization
    if tl != 0:
        m.setParam(GRB.Param.TimeLimit, tl)
    # m.setParam(GRB.Param.TimeLimit, 0.5)

    # time to solve the MILP
    time_start = time.perf_counter()
    # solve the MILP
    m.optimize()
    time_end = time.perf_counter()

    duration = time_end - time_start

    # if m.Status == GRB.OPTIMAL:
    #     print('The optimal objective is %g' % m.ObjVal)

    if verbose:
        # print("Status is ####", m.Status)
        status = m.Status
        if status == GRB.UNBOUNDED:
            print('The model cannot be solved because it is unbounded')
            # sys.exit(0)
        if status == GRB.OPTIMAL:
            print('The optimal objective is %g' % m.ObjVal)
            # sys.exit(0)
        if status != GRB.INF_OR_UNBD and status != GRB.INFEASIBLE:
            print('Optimization was stopped with status %d' % status)
            # sys.exit(0)
        if status == GRB.INFEASIBLE:
            # do IIS
            print('The model is infeasible; computing IIS')
            m.computeIIS()
            if m.IISMinimal:
                print('IIS is minimal\n')
            else:
                print('IIS is not minimal\n')
            print('\nThe following constraint(s) cannot be satisfied:')
            for c in m.getConstrs():
                if c.IISConstr:
                    print('%s' % c.ConstrName)
    if m.Status == GRB.INFEASIBLE:
        return False, m.Status, None, None, duration

    # Extract solution
    obj = m.getObjective()
    Xjk_mat = np.zeros((num_tasks + 1, num_tasks + 1))
    Aaj_mat = np.zeros((num_units, num_tasks + 1))
    fk_mat = np.zeros(num_tasks)

    for a in range(1, num_units + 1):
        for j in range(0, num_tasks + 1):
            Aaj = "A%03d%03d" % (a, j)
            Aaj_ = m.getVarByName(Aaj)
            # if j is assigned to a, set the value in the matrix
            if Aaj_.X == 1: Aaj_mat[a - 1][j] = Aaj_.X
            for k in range(1, num_tasks + 1):
                Xjk = "X%03d%03d" % (j, k)
                Xjk_ = m.getVarByName(Xjk)
                fk = "f%03d" % (k)
                fk_ = m.getVarByName(fk)
                # print(fk_)
                fk_mat[k - 1] = fk_.Xn
                # if j comes after k, set the value in the matrix
                if Xjk_.X == 1: Xjk_mat[j][k] = Xjk_.X

    # get start time for each task
    task_start_times = np.zeros((num_tasks))
    for k in range(1, num_tasks + 1):
        sk = "s%03d" % (k)
        sk_ = m.getVarByName(sk)
        task_start_times[k - 1] = sk_.Xn

    schedule = extract_task_assignment(Aaj_mat[0:, 1:], Xjk_mat[1:, 1:], task_start_times)

    if verbose:
        print("Schedule - ", schedule)
        print(obj.getValue())
        m.write("my_model.lp")
        print("\nXjk - \n", Xjk_mat)
        print("\n Aaj - \n", Aaj_mat)
        print("\n fk - \n", fk_mat)

    return True, m.Status, obj.getValue(), schedule, duration


def test_schedule_with_tl(env, schedule, tl=0, verbose=False):
    num_units = env.num_agents
    num_tasks = env.num_tasks

    # e_warmstart = Env()
    # e_warmstart.setParam("OutputFlag", 0)

    output_folder = os.path.join(os.path.dirname(os.getcwd()), 'solver_params')
    os.makedirs(output_folder, exist_ok=True)
    param_file = os.path.join(output_folder, f'{env.num_agents}r{env.num_tasks}t_params.prm')

    # if param file exists, read it.
    if os.path.isfile(param_file):
        e_warmstart = Env(empty=True)
        e_warmstart.readParams(param_file)
        e_warmstart.start()

    else:
        # otherwise, create new one and set desired params and write it.
        e_warmstart = Env()
        e_warmstart.setParam("OutputFlag", 0)
        e_warmstart.setParam('Threads', 1)
        e_warmstart.setParam('Seed', 42)
        e_warmstart.setParam('ConcurrentMIP', 1)

        # e_warmstart.start()

        e_warmstart.writeParams(param_file)
        print("Writing params into file. ")

    m, mk_ = get_constraints(env, verbose, e_warmstart)

    m.setObjective(mk_, GRB.MINIMIZE)

    assignment_map = {}
    for task, agent in schedule:
        if agent not in assignment_map:
            assignment_map[agent] = []
        assignment_map[agent].append(task)

    # construct the task assignment
    for agent, tasks in assignment_map.items():
        for i, task in enumerate(tasks):
            Aaj = "A%03d%03d" % (agent + 1, task + 1)
            Aaj_ = m.getVarByName(Aaj)
            Aaj_.start = 1  # set assignment warmstart for agent task pair

            X0j_ = m.getVarByName("X000%03d" % (task + 1))
            X0j_.start = 1  # set the 0th task warmstart

            for j, task in enumerate(tasks[0:i]):
                Xjk = "X%03d%03d" % (tasks[i - 1] + 1, task + 1)
                Xjk_ = m.getVarByName(Xjk)
                # j comes before k
                Xjk_.start = 1

    # set a time limit for optimization
    if tl != 0:
        m.setParam(GRB.Param.TimeLimit, tl)

    # time to solve the MILP
    time_start = time.perf_counter()
    # solve the MILP
    m.optimize()
    # m.Runtime
    time_end = time.perf_counter()

    duration = time_end - time_start
    #duration = m.Runtime

    # if m.Status == GRB.OPTIMAL:
    #     print('The optimal objective is %g' % m.ObjVal)

    if verbose:
        # print("Status is ####", m.Status)
        status = m.Status
        if status == GRB.UNBOUNDED:
            print('The model cannot be solved because it is unbounded')
            # sys.exit(0)
        if status == GRB.OPTIMAL:
            print('The optimal objective is %g' % m.ObjVal)
            # sys.exit(0)
        if status != GRB.INF_OR_UNBD and status != GRB.INFEASIBLE:
            print('Optimization was stopped with status %d' % status)
            # sys.exit(0)
        if status == GRB.INFEASIBLE:
            # do IIS
            print('The model is infeasible; computing IIS')
            m.computeIIS()
            if m.IISMinimal:
                print('IIS is minimal\n')
            else:
                print('IIS is not minimal\n')
            print('\nThe following constraint(s) cannot be satisfied:')
            for c in m.getConstrs():
                if c.IISConstr:
                    print('%s' % c.ConstrName)
    if m.Status == GRB.INFEASIBLE or m.SolCount == 0:
        return False, m.Status, None, None, duration

    # Extract solution
    obj = m.getObjective()
    Xjk_mat = np.zeros((num_tasks + 1, num_tasks + 1))
    Aaj_mat = np.zeros((num_units, num_tasks + 1))
    fk_mat = np.zeros(num_tasks)

    for a in range(1, num_units + 1):
        for j in range(0, num_tasks + 1):
            Aaj = "A%03d%03d" % (a, j)
            Aaj_ = m.getVarByName(Aaj)
            # if j is assigned to a, set the value in the matrix
            if Aaj_.X == 1: Aaj_mat[a - 1][j] = Aaj_.X
            for k in range(1, num_tasks + 1):
                Xjk = "X%03d%03d" % (j, k)
                Xjk_ = m.getVarByName(Xjk)
                fk = "f%03d" % (k)
                fk_ = m.getVarByName(fk)
                # print(fk_)
                fk_mat[k - 1] = fk_.Xn
                # if j comes after k, set the value in the matrix
                if Xjk_.X == 1: Xjk_mat[j][k] = Xjk_.X

    # get start time for each task
    task_start_times = np.zeros((num_tasks))
    for k in range(1, num_tasks + 1):
        sk = "s%03d" % (k)
        sk_ = m.getVarByName(sk)
        task_start_times[k - 1] = sk_.Xn

    schedule = extract_task_assignment(Aaj_mat[0:, 1:], Xjk_mat[1:, 1:], task_start_times)

    if verbose:
        print("Schedule - ", schedule)
        print(obj.getValue())
        m.write("my_model.lp")
        print("\nXjk - \n", Xjk_mat)
        print("\n Aaj - \n", Aaj_mat)
        print("\n fk - \n", fk_mat)

    status = m.Status

    m.dispose()
    e_warmstart.dispose()
    # gurobipy.disposeDefaultEnv()

    return True, status, None, schedule, duration
