
import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import random
import copy
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from scheduling.environment import SchedulingEnvironment, generate_environment, make_env

from solvers.hetgat_solver_individual import HetGatSolverIndividual
from models.graph_scheduler import GraphSchedulerCritic

from solvers.rule_based import EarliestDeadlineFirstAgent
from solvers.rule_based import ImprovedEarliestDeadlineFirstAgent
from solvers.milp_solver import MILP_Solver, solve_with_MILP
from training.replay_buffer import ReplayBuffer

from utils.utils import set_seed
from get_checkpoints import get_checkpoints

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 10
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = False
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "Task Allocation and Scheduling with Path Planning using GNNs"
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    save_every: int = 10
    """save the model every `save_every` iterations"""
    
    # Algorithm specific arguments
    env_id: str = "evaluation"
    """the id of the environment"""
    env_location: str = "data/problem_set_r5_t20_s10_f30_w50_euc_2000"
    """the location of the environment"""
    num_problems: int = 20
    """the number of problems to evaluate"""
    
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    
    # Environment specific arguments
    start_problem: int = 1
    """the starting problem number"""
    end_problem: int = 20
    """the ending problem number"""
    
    # Training specific arguments
    num_iterations: int = 120000
    """the number of iterations"""
    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    
    num_heads: int = 8
    """the number of heads in the GAT layer"""
    num_layers: int = 3
    """the number of layers in the GAT layer"""
    
    # Graph specific arguments
    model: str = 'individual'
    """the model to use (individual, critic)"""
    graph_mode: str = 'hgt_edge_resnet'
    """the mode of the graph (no_edge, edge, attention, attention_simple)"""
    critic_mode: str = 'attention'
    """the mode of the critic (no_edge, edge, attention, attention_simple)"""
    # Save Checkpoints
    save_location: str = "checkpoints"
    """the location to save the checkpoints"""
    model_name: str = "sample_cp/cp"
    """"""
    start_checkpoint: int = 0
    """the starting checkpoint"""
    end_checkpoint: int = 120000
    """the ending checkpoint"""
    checkpoint_step: int = 500
    """the step size of the checkpoints"""
    
    seeds: tuple[int, ...] = (10, 11, 12)
    """the seeds to run the experiments"""
    
    
def load_model(model, path):
    if path[0] != '/': # if the path is not absolute
        path = os.path.join(parentdir, path)
    model.load_state_dict(torch.load(path))
    return model

def run_evaluation_time(agent, env):
    # agent.set_environment(env)
    state = env.reset()[0]
    done = False
    total_reward = 0
    while not done:
        action = agent.get_action(state, greedy=True)[0]
        state, reward, done, _ = env.step(action)
        # total_reward += reward
        
    makespan = env.get_raw_score()
    infeasible_count = env.num_infeasible
    return makespan, infeasible_count

if __name__ == "__main__":
    args = tyro.cli(Args)
    # args.batch_size = int(args.num_envs * args.num_steps)
    # args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    set_seed(args.seed)
    # random.seed(args.seed)
    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)
    # torch.backends.cudnn.deterministic = args.torch_deterministic
    models = {
        "edf": EarliestDeadlineFirstAgent(),
        "improved_edf": ImprovedEarliestDeadlineFirstAgent(),
        # "milp_solver": MILP_Solver()
    }


    env_prefix = "paper init"
    seeds = [10]
    model_name = ["hetgat", "hetgat_resnet", "hgt", "hgt_edge", "hgt_edge_resnet", "hgt-edge-resnet_wbb"]
    models = ["hetgat", "hetgat_resnet", "hgt", "hgt_edge", "hgt_edge_resnet", "hgt_edge_resnet_bb"]
    problem_sets = ["data/problem_set_r2_t5_s10_f30_w50_euc_2000"] # , "data/problem_set_r5_t20_s10_f30_w50_euc_2000"]
    problem_sets_prefixes = ["2r5t"] # , "5r20t"]
    baselines = ['milp_reward', 'improved_edf_reward', 'edf_reward'] # , 'max_sample_reward', 'mean_sample_reward', 'min_sample_reward']
    
    baseline_models = {
        "milp": None,
        "edf": EarliestDeadlineFirstAgent(),
        "improved_edf": ImprovedEarliestDeadlineFirstAgent(),
    }
    
    model_performance = {}
    
    for baseline, model in baseline_models.items():
        if baseline not in model_performance:
            model_performance[baseline] = []
        for i in range(args.num_problems):
            env = make_env(args.env_location, i, 1)
            if baseline in ['milp']:
                time_start = time.time()
                solve_with_MILP(env)
                time_end = time.time()
            else:
                time_start = time.time()
                run_evaluation_time(model, env)
                time_end = time.time()
            model_performance[baseline].append(time_end - time_start)
            env.reset()
            if i % args.save_every == 0:
                with open(f"results/evals/{args.exp_name}__{args.env_id}__{os.path.split(args.env_location)[-1]}__{baseline}__time.txt", 'a') as f:
                    f.write("\n".join([str(x) for x in model_performance[baseline]]))
                    f.write("\n")
                    model_performance[baseline] = []
        with open(f"results/evals/{args.exp_name}__{args.env_id}__{os.path.split(args.env_location)[-1]}__{baseline}__time.txt", 'a') as f:
            f.write("\n".join([str(x) for x in model_performance[baseline]]))
            f.write("\n")
            model_performance[baseline] = []
    
    checkpoints = get_checkpoints(env_prefix, seeds, model_name, models, problem_sets, problem_sets_prefixes, baselines, save=False)
    num_heads = 8
    num_layers = 4
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    for key, checkpoint in checkpoints.items():
        graph_mode, seed, problem_size = key.split(' ')
        # checkpoint ends with checkpoint id in the form of XXXXX.pt
        checkpoint_id = int(checkpoint.split('__')[-1][:-3])
        
        # Load the model
        actor = HetGatSolverIndividual(graph_mode, num_heads, num_layers).to(device)
        actor = load_model(actor, checkpoint)
        if graph_mode not in model_performance:
            model_performance[graph_mode] = []
        for i in range(args.num_problems):
            env = make_env(args.env_location, i, 1)
            time_start = time.time()
            run_evaluation_time(actor, env)
            time_end = time.time()
            model_performance[graph_mode].append(time_end - time_start)
            env.reset()
            if i % args.save_every == 0:
                with open(f"results/evals/{args.exp_name}__{args.env_id}__{os.path.split(args.env_location)[-1]}__{graph_mode}__time.txt", 'a') as f:
                    f.write("\n".join([str(x) for x in model_performance[graph_mode]]))
                    f.write("\n")
                    model_performance[graph_mode] = []
        with open(f"results/evals/{args.exp_name}__{args.env_id}__{os.path.split(args.env_location)[-1]}__{graph_mode}__time.txt", 'a') as f:
            f.write("\n".join([str(x) for x in model_performance[graph_mode]]))
            f.write("\n")
            model_performance[graph_mode] = []
            