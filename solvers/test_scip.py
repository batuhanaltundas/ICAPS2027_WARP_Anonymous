import os
import statistics
# import matplotlib.pyplot as plt
import torch as th
import time
import random
from datetime import datetime
import csv
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scipy.stats import ttest_ind
from scheduling.environment import make_env
# from solvers.milp_solver_scip import solve_with_MILP, warmstart_MILP, solve_subMILP_from_partial
from solvers.milp_solver import solve_with_MILP, warmstart_MILP, diagnose_warmstart_infeasibility
from solvers.rule_based import EarliestDeadlineFirstAgent

from solvers.hetgat_solver_simultaneous import HetGatSolverSimultaneous

# from solvers.milp_solver import solve_with_MILP, warmstart_MILP, solve_with_MILP_given_partial_schedule

def load_model(model_path, graph_mode, num_heads, num_layers, device='cpu'):
    """Loads a model from a given path."""
    layer_data = {"agent": num_layers, "task": num_layers}
    model = HetGatSolverSimultaneous(graph_mode, num_heads, num_layers, layer_data)
    checkpoint = th.load(model_path)
    model.load_state_dict(checkpoint)
    model.to(device)
    return model

if __name__ == "__main__":
    env_loc = os.path.join(os.path.dirname(os.getcwd()), 'data/problem_set_r20_t100_s15_f35_tw100_w25_capacity_loose_gurobi')
    print(os.path.dirname(os.getcwd()))

    num_agents = 10
    num_tasks = 50
    num_envs = 1
    repeat_times = 1
    start_env = 4
    # env = make_env(env_loc, env_id=2, min=1, max=2000, reward_mode='euclidean')
    envs = [make_env(env_loc, env_id=i, min=1, max=2000, reward_mode='euclidean') for i in range(start_env, num_envs + start_env)]
    device = 'cpu'

    graph_mode = 'hgt_edge_resnet'
    num_heads = 1
    num_layers = 4
    bc_checkpoint = 'res/bc/time_1107_mk/bc_r5t25_seed10.pth'
    time_limit = 0.0

    bc_model = load_model(os.path.join(os.path.dirname(os.getcwd()), bc_checkpoint), graph_mode, num_heads, num_layers, device=device)

    t_baseline = []
    t_opt = []
    t_bc = []
    s_baseline = []
    s_opt = []
    s_bc = []

    for i in range(repeat_times):
        for e in envs:
            e.reset()
            obj = 0.0
            opt_s = None
            feasible = False
            feasible, status, obj, opt_s, duration, info = solve_with_MILP(e)

            if feasible and obj > 0.0:
                t_baseline.append(info["optimal_found_t"])
                s_baseline.append(opt_s)
                print("saved. ")



            obs = e.reset()[0]
            # feasible, status, obj, schedule, duration0, info = warmstart_MILP(e, s)
            s, _, _, _ = bc_model.get_action_and_memory(obs)

            # s = []
            # edf = EarliestDeadlineFirstAgent()
            # while len(s) < 20:
            #     action, _, _, _ = edf.get_action(obs)
            #     s.append(action)

            kept = e.greedy_feasible_subsequence_from_schedule(s)
            # kept = e.feasible_prefix_from_schedule(s)

            print("kept = ", kept)
            print("s = ", s)

            feasible = False

            # feasible, status, obj, schedule, duration0, info = solve_subMILP_from_partial(e, kept)
            feasible, status, obj, schedule, duration0, info = warmstart_MILP(e, kept)
            if feasible:
            # if feasible and info['ws_acceptance']:
                # t_opt.append(duration0)
                if not info["rejected_ws"]:
                    t_bc.append(info.get('optimal_found_t', 0.0))
                else:
                    t_opt.append(0.0)
                    diagnose_warmstart_infeasibility(e, kept)
                # s_opt.append(schedule)
                print("saved. ")



    print(np.mean(t_baseline))
    print(len(t_baseline))
    print(np.mean(t_bc))
    print(len(t_bc))
    # print(np.mean(t_opt))
    # print(len(t_opt))

    # # Save data to .npz file
    # results_dir = os.path.join(os.path.dirname(os.getcwd()), 'milp/results/eval_tl/test_scip_mk')
    # os.makedirs(results_dir, exist_ok=True)
    # output_file = os.path.join(results_dir, '10r20t_repeat10for100.npz')
    # np.savez_compressed(
    #     output_file,
    #     t_baseline=np.array(t_baseline),
    #     t_opt=np.array(t_opt),
    #     s_baseline=np.array(s_baseline, dtype=object),
    #     s_opt=np.array(s_opt, dtype=object)
    # )
    # print(f"Saved results to {output_file}")

