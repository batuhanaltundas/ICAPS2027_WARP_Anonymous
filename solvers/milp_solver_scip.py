from pyscipopt import Model, quicksum
import numpy as np
import time
from collections import defaultdict
import copy as _pycopy

B_lookup = {}

def get_constraints_scip(env, verbose=False):
    model = Model()

    # Set the big-M here
    M = int(env.deadline * 5)

    # get number of agents and tasks.
    num_agents = env.num_agents
    num_tasks = env.num_tasks

    # var dicts
    A = {}  # assignment vars
    S = {}  # sequencing vars
    t_s = {}  # start time vars
    t_f = {}  # finish time vars
    C = {}

    # creating vars
    for i in range(num_agents):
        for j in range(num_tasks):
            A[i, j] = model.addVar(vtype="B", name=f"A_a{i}_t{j}")

    for i in range(num_agents):
        for j in range(num_tasks):
            for k in range(num_tasks):
                if j == k:
                    continue
                S[i, j, k] = model.addVar(name=f"S_a{i}_t{j}_t{k}", vtype="B")

    for k in range(num_tasks):
        t_s[k] = model.addVar(vtype="I", lb=0, ub=M, name=f"ts_{k}")
        t_f[k] = model.addVar(vtype="I", lb=0, ub=M, name=f"tf_{k}")


    for i in range(num_agents):
        for j in range(num_tasks):
            max_capacity = env.agents[i].max_capacity
            C[i, j] = model.addVar(vtype="C", lb=0, ub=max_capacity, name=f"C_a{i}_t{j}")

    mk = model.addVar(vtype="I", lb=0, ub=M, name="mk")


    ##### Constraints #####
    # C1: one task can only be assigned to one agent
    for j in range(num_tasks):
        model.addCons(quicksum(A[a, j] for a in range(num_agents)) == 1, name=f"c1_t{j}")

    for i in range(num_agents):
        for j in range(num_tasks):
            for k in range(num_tasks):
                # C2&C3: if j and k are not the same task, then they should be ordered if they are assigned to the same agent
                if j == k:
                    continue
                model.addCons(S[i, j, k] + S[i, k, j] <= A[i, j], name=f"c2_a{i}_t{j}_t{k}")
                model.addCons(S[i, j, k] + S[i, k, j] <= A[i, k], name=f"c3_a{i}_t{j}_t{k}")
                model.addCons(S[i, j, k] <= A[i, j], name=f"C23link1_a{i}_t{j}_t{k}")
                model.addCons(S[i, j, k] <= A[i, k], name=f"C23link2_a{i}_t{j}_t{k}")
                model.addCons(S[i, j, k] + S[i, k, j] <= 1)
                model.addCons(S[i, j, k] + S[i, k, j] >= A[i, j] + A[i, k] - 1)

                # C4:
                tt = int(np.ceil(env._get_task_task_travel_time(i, j, k)))
                model.addCons(t_s[k] - t_f[j] >= tt - M * (3 - A[i, j] - A[i, k] - S[i, j, k]), name=f"c4_a{i}_t{j}_t{k}")

    # C5:
    for i in range(num_agents):
        for k in range(num_tasks):
            tt = int(np.ceil(env._get_agent_task_travel_time(i, k)))
            model.addCons(t_s[k] >= tt - M * (1 - A[i, k]), name=f"c5_a{i}_t{k}")

    # C7: wait time constraints
    for j in range(num_tasks):
        if j in env.wait_time_constraints:
            wait_times = {d['prerequisite']: d['wait_time'] for d in env.wait_time_constraints[j]}
            for k in range(num_tasks):
                if j != k and k in wait_times:
                    wait_time = int(wait_times[k])
                    model.addCons(t_s[j] - t_f[k] >= wait_time, name=f"c7_t{j}_t{k}")


    # C8&C10: start and finish time constraints
    for k in range(num_tasks):
        task = env.tasks[k]
        model.addCons(t_s[k] >= int(round(task.start_time)), name=f"c8_t{k}")
        model.addCons(t_f[k] <= int(round(task.end_time)), name=f"c10_t{k}")
        model.addCons(t_f[k] <= mk, name="c_mk")

    # C9:
    for i in range(num_agents):
        for k in range(num_tasks):
            dur = int(np.ceil(env._get_duration(i, k)))
            model.addCons(t_f[k] - t_s[k] >= dur - M * (1 - A[i, k]), name=f"c9_a{i}_t{k}")


    # Capacity(Remaining capacity) part:
    # Precompute integer costs (aligning with integer vars)
    cost_ij = {(i, j): int(np.ceil(env._get_cost(i, j)))
               for i in range(num_agents) for j in range(num_tasks)}

    for i in range(num_agents):
        cap_i = env.agents[i].max_capacity
        for j in range(num_tasks):
            model.addCons(C[i, j] <= cap_i * A[i, j], name=f"cap_zero_if_unassigned_a{i}_t{j}")
            model.addCons(C[i, j] >= cost_ij[i, j] * A[i, j], name=f"cap_need_a{i}_t{j}")

    for i in range(num_agents):
        cap_i = env.agents[i].max_capacity
        for j in range(num_tasks):
            for k in range(num_tasks):
                if j == k:
                    continue

                # model.addCons(
                #     C[i, k] <= C[i, j] - cost_ij[i, j] + cap_i * (3 - A[i, j] - A[i, k] - S[i, j, k]),
                #     name=f"cap_rem_prog_ub_a{i}_t{j}_t{k}"
                # )
                model.addCons(
                    C[i, k] >= C[i, j] + cost_ij[i, j] - cap_i * (3 - A[i, j] - A[i, k] - S[i, j, k]),
                    name=f"cap_rem_prog_lb_a{i}_t{j}_t{k}"
                )

    return model, mk, A, S, t_s, t_f

def solve_with_MILP(env, verbose=False):
    info = {}
    num_agents = env.num_agents
    num_tasks = env.num_tasks

    model, mk, A, X, s, f = get_constraints_scip(env, verbose)
    model.setObjective(mk, sense="minimize")

    num_vars = model.getNVars()
    num_cons = model.getNConss()
    R = num_cons / num_vars
    print(f'Number of conss: {num_cons}. ')
    print(f'Number of vars: {num_vars}. ')
    print(f'Ratio of it: {R}. ')

    info['ratio'] = R
    info['num_vars'] = num_vars
    info['num_cons'] = num_cons

    model.optimize()

    duration = model.getSolvingTime() - model.getPresolvingTime()

    print(f"getSolvingTime(): {model.getSolvingTime()}")
    print(f"getPresolvingTime(): {model.getPresolvingTime()}")
    print(f"getTotalTime(): {model.getTotalTime()}")

    info['sol_time'] = model.getSolvingTime()
    info['presolve_time'] = model.getPresolvingTime()
    info['total_time'] = model.getTotalTime()
    info['nnodes'] = model.getNNodes()
    info['num_sol'] = model.getNSols()

    m_status = model.getStatus()


    if m_status != "optimal":
        print(f"================= Returned with status: {m_status}. =================")
        return False, model.getStatus(), None, None, duration, None

    m_obj = model.getObjVal()

    A_vals = {(a, j): model.getVal(A[a, j]) for a in range(num_agents) for j in range(num_tasks)}
    X_vals = {(i, j, k): model.getVal(X[i, j, k]) for i in range(num_agents) for j in range(num_tasks) for k in range(num_tasks) if j != k}
    s_vals = {j: model.getVal(s[j]) for j in range(num_tasks)}

    # print("All S variable values:")
    # for (i, j, k), val in X_vals.items():
    #     print(f"S[{i},{j},{k}] = {val}")

    schedule = extract_schedule_from_scip(A_vals, X_vals, s_vals, num_agents, num_tasks)

    # Free optimized model
    model.freeTransform()

    # clear memo
    model.freeProb()

    return True, m_status, m_obj, schedule, duration, info

def _simulate_prefix_and_get_times(env_sim, given_prefix):
    # env_sim = _pycopy.deepcopy(env)
    # env_sim.reset()
    per_agent_prefix = defaultdict(list)

    for (t, a) in given_prefix:
        # Ignore duplicates of the same task; keep first occurrence
        if env_sim.tasks[t].assigned_agent is not None:
            continue
        # step_eval updates assigned_agent + expected_completion_time internally
        env_sim.step_eval((t, a))
        per_agent_prefix[a].append(t)

    tf_fixed = {}
    ts_fixed = {}
    for (t, a) in given_prefix:
        if env_sim.tasks[t].expected_completion_time is None:
            # Should not happen if step_eval succeeded, but guard anyway
            continue
        tf = int(np.round(env_sim.tasks[t].expected_completion_time))
        dur = int(np.ceil(env_sim._get_duration(a, t)))
        ts = max(0, tf - dur)
        tf_fixed[t] = tf
        ts_fixed[t] = ts

    return env_sim, ts_fixed, tf_fixed, per_agent_prefix

def solve_subMILP_from_partial(env, given_schedule, fix_times="none", time_limit=None, verbose=False):
    model, mk, A, S, t_s, t_f = get_constraints_scip(env, verbose)

    model.setObjective(mk, sense="minimize")
    if time_limit:
        model.setParam('limits/time', time_limit)

    NA, NT = env.num_agents, env.num_tasks

    # De-duplicate prefix by first occurrence per task
    chosen = {}
    prefix = []
    for (t, a) in given_schedule:
        if t not in chosen:
            chosen[t] = a
            prefix.append((t, a))

    env_sim, ts_fixed, tf_fixed, per_agent_prefix = _simulate_prefix_and_get_times(env, prefix)

    for (t, a_star) in prefix:
        # A[a*, t] == 1
        model.addCons(A[a_star, t] == 1, name=f"fix_A_a{a_star}_t{t}")
        # Forbid other agents
        for i in range(NA):
            if i == a_star:
                continue
            model.addCons(A[i, t] == 0, name=f"fix_A_zero_a{i}_t{t}")

    # for a, seq in per_agent_prefix.items():
    #     L = len(seq)
    #     for u in range(L):
    #         for v in range(u + 1, L):
    #             j, k = seq[u], seq[v]
    #             if (a, j, k) in S:
    #                 model.addCons(S[a, j, k] == 1, name=f"fix_S_a{a}_{j}_before_{k}")

    if fix_times in ("hard", "lb"):
        for t, a in prefix:
            # These were computed in the simulated prefix
            if t not in ts_fixed or t not in tf_fixed:
                continue
            ts, tf = int(ts_fixed[t]), int(tf_fixed[t])
            if fix_times == "hard":
                model.addCons(t_s[t] == ts, name=f"fix_ts_t{t}")
                model.addCons(t_f[t] == tf, name=f"fix_tf_t{t}")
            elif fix_times == "lb":
                model.addCons(t_s[t] >= ts, name=f"lb_ts_t{t}")
                model.addCons(t_f[t] >= tf, name=f"lb_tf_t{t}")

    model.optimize()
    duration = model.getSolvingTime() - model.getPresolvingTime()

    info = {
        'sol_time': model.getSolvingTime(),
        'presolve_time': model.getPresolvingTime(),
        'total_time': model.getTotalTime(),
        'nnodes': model.getNNodes(),
        'num_sol': model.getNSols(),
        'num_vars': model.getNVars(),
        'num_cons': model.getNConss(),
        'ratio': model.getNConss() / max(1, model.getNVars()),
        'fix_times_mode': fix_times,
        'schedule_len': len(given_schedule)
    }

    status = model.getStatus()

    if status not in ["optimal", "timelimit", "feasible"]:
        # Free and return quickly
        model.freeTransform()
        model.freeProb()
        return False, status, None, None, duration, info

    m_obj = model.getObjVal()

    # Extract solution as usual
    A_vals = {(a, j): model.getVal(A[a, j]) for a in range(NA) for j in range(NT)}
    S_vals = {(i, j, k): model.getVal(S[i, j, k]) for i in range(NA) for j in range(NT) for k in range(NT) if j != k}
    s_vals = {j: model.getVal(t_s[j]) for j in range(NT)}
    schedule = extract_schedule_from_scip(A_vals, S_vals, s_vals, NA, NT)

    model.freeTransform()
    model.freeProb()

    # Feasible if SCIP produced any accepted solution
    feasible = (status in ["optimal", "timelimit", "feasible"]) and (len(schedule) > 0)

    return feasible, status, m_obj, schedule, duration, info


def warmstart_MILP(env, given_schedule, time_limit=None, verbose=False):
    model, mk, A, S, t_s, t_f = get_constraints_scip(env, verbose)
    model.setObjective(mk, sense="minimize")

    NA = env.num_agents
    NT = env.num_tasks

    model.setRealParam("heuristics/completesol/maxunknownrate", 1.0)

    # sol = model.createSol()
    # createPartialSol() may help!!!
    sol = model.createPartialSol()

    chosen = {}
    prefix = []
    per_agent_prefix = defaultdict(list)
    for (t, a) in given_schedule:
        if t not in chosen:
            chosen[t] = a
            prefix.append((t, a))
        per_agent_prefix[a].append(t)

    for (t, a_star) in prefix:
        # A[a*, t] == 1
        model.setSolVal(sol, A[a_star, t], 1)
        # Forbid other agents
        for i in range(NA):
            if i == a_star:
                continue
            model.setSolVal(sol, A[i, t], 0)

    for a, seq in per_agent_prefix.items():
        L = len(seq)
        for u in range(L):
            for v in range(u + 1, L):
                j, k = seq[u], seq[v]
                if (a, j, k) in S:
                    model.setSolVal(sol, S[a, j, k], 1.0)

    # model.addSol(sol)
    stored = model.addSol(sol, free=False)
    if not stored:
        return "Warmstart Sol not accepted."
    # if not accepted:
    #     return "Warmstart Sol not accepted."

    if time_limit:
        model.setParam('limits/time', time_limit)

    model.optimize()

    duration = model.getSolvingTime() - model.getPresolvingTime()

    print(f"getSolvingTime(): {model.getSolvingTime()}")
    print(f"getPresolvingTime(): {model.getPresolvingTime()}")
    print(f"getTotalTime(): {model.getTotalTime()}")

    info = {
        'sol_time': model.getSolvingTime(),
        'presolve_time': model.getPresolvingTime(),
        'total_time': model.getTotalTime(),
        'nnodes': model.getNNodes(),
        'num_sol': model.getNSols(),
        'num_vars': model.getNVars(),
        'num_cons': model.getNConss(),
        'ratio': model.getNConss() / max(1, model.getNVars()),
        'ws_acceptance': stored
    }

    m_status = model.getStatus()
    m_obj = model.getObjVal()

    if m_status not in ["optimal", "timelimit"]:
        return False, model.getStatus(), None, None, duration

    A_vals = {(a, j): model.getVal(A[a, j]) for a in range(NA) for j in range(NT)}
    S_vals = {(i, j, k): model.getVal(S[i, j, k]) for i in range(NA) for j in range(NT) for k in
              range(NT) if j != k}
    s_vals = {j: model.getVal(t_s[j]) for j in range(NT)}

    schedule = extract_schedule_from_scip(A_vals, S_vals, s_vals, NA, NT)

    # Free optimized model
    model.freeTransform()

    # clear memo
    model.freeProb()


    return True, m_status, m_obj, schedule, duration, info

def extract_task_assignment(matrix_A, matrix_X, task_start_times):
    agents, tasks = matrix_A.shape
    assignment_list = {}

    for agent in range(agents):
        assigned_tasks = np.where(matrix_A[agent, :] == 1)[0]
        order = np.sum(np.array(matrix_X[assigned_tasks]), axis=1)
        indices = [i[0] for i in sorted(enumerate(order), key=lambda k: k[1], reverse=True)]
        for index in indices:
            assignment_list[assigned_tasks[index]] = agent
    schedule_order = np.argsort(task_start_times)

    return [(task, assignment_list[task]) for task in schedule_order if task in assignment_list]

def extract_schedule_from_scip(A_vals, S_vals, t_s_vals, NA, NT):
    # Build per-agent assignment sets
    assigned = {i: [] for i in range(NA)}
    for (i,j), v in A_vals.items():
        if v > 0.5:
            assigned[i].append(j)

    # Order tasks within each agent using S
    chains = []
    for i in range(NA):
        tasks = assigned[i]
        if not tasks:
            continue
        # topological order by S[i,*,*]
        before = {j: set() for j in tasks}
        for j in tasks:
            for k in tasks:
                if j == k:
                    continue
                if S_vals.get((i,j,k), 0) > 0.5:
                    before[k].add(j)
        ordered = []
        remaining = set(tasks)
        while remaining:
            heads = [t for t in remaining if len(before[t]) == 0]
            # tie-break by start time if multiple heads
            heads.sort(key=lambda x: t_s_vals.get(x, 0))
            h = heads[0]
            ordered.append(h)
            remaining.remove(h)
            for t in remaining:
                before[t].discard(h)
        chains.extend((t, i) for t in ordered)

    # Finally, order all tasks globally by start time to return (task, agent)
    return sorted(chains, key=lambda x: t_s_vals.get(x[0], 0))
