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
from scheduling.environment_twt import make_env
from solvers.milp_solver_new_ortools_cp import solve_with_MILP, warmstart_MILP
# from solvers.milp_solver import solve_with_MILP, warmstart_MILP, solve_with_MILP_given_partial_schedule


if __name__ == "__main__":
    env_loc = os.path.join(os.path.dirname(os.getcwd()), 'milp/data/twt_problem_set_r10_t20_s0_f5_w25_euc_200')
    print(os.path.dirname(os.getcwd()))

    num_agents = 10
    num_tasks = 20
    num_envs = 200
    # env = make_env(env_loc, env_id=2, min=1, max=2000, reward_mode='euclidean')
    envs = [make_env(env_loc, env_id=i, min=1, max=2000, reward_mode='euclidean') for i in range(1, num_envs + 1)]
    device = 'cpu'

    t_baseline = []
    t_opt = []
    s_baseline = []
    s_opt = []

    for i in range(10):
        for e in envs:
            e.reset()
            _, status, obj, s, duration = solve_with_MILP(e)

            if obj > 0.0:
                t_baseline.append(duration)
                s_baseline.append(s)
                print("saved. ")

            e.reset()
            _, status, obj, schedule, duration0 = warmstart_MILP(e, s)

            if obj > 0.0:
                t_opt.append(duration0)
                s_opt.append(schedule)
                print("saved. ")


    print(np.mean(t_baseline))
    print(np.mean(t_opt))

    # Save data to .npz file
    results_dir = os.path.join(os.path.dirname(os.getcwd()), 'milp/results/eval_tl/test_twt')
    os.makedirs(results_dir, exist_ok=True)
    output_file = os.path.join(results_dir, '10r20t_repeat10for200.npz')
    np.savez_compressed(
        output_file,
        t_baseline=np.array(t_baseline),
        t_opt=np.array(t_opt),
        s_baseline=np.array(s_baseline, dtype=object),
        s_opt=np.array(s_opt, dtype=object)
    )
    print(f"Saved results to {output_file}")

