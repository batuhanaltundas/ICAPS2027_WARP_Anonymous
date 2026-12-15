# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_ataripy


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

from utils.utils import set_seed
from scheduling.environment import SchedulingEnvironment, generate_environment, make_env

from solvers.hetgat_solver_simultaneous import HetGatSolverSimultaneous
from models.graph_scheduler import GraphSchedulerCritic

from solvers.rule_based import EarliestDeadlineFirstAgent
from solvers.rule_based import ImprovedEarliestDeadlineFirstAgent
from solvers.milp_solver import MILP_Solver
from training.replay_buffer import ReplayBuffer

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
    track: bool = False # True # TODO: Debugging purpose
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "Task Allocation and Scheduling with Path Planning using GNNs"
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "reward wrt same step greedy"
    """the id of the environment"""
    env_location: str = "data/problem_set_r10_t20_s0_f10_w25_euc_2000_uni"
    """the location of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    learning_rate: float = 1e-3
    """the learning rate of the optimizer"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = False
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.95
    """the discount factor gamma"""
    tau: float = 0.99
    """target smoothing coefficient (default: 1)"""
    batch_size: int = 8
    """the batch size of sample from the reply memory"""
    partition_learning: bool = True
    """if toggled, the partition learning will be enabled, the critic will learn up to learning_starts and the actor will learn after that"""
    learning_starts: int = 200
    """timestep to start learning"""
    policy_lr: float = 1e-3
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    update_frequency: int = 4
    """the frequency of training updates"""
    target_network_frequency: int = 8000
    """the frequency of updates for the target networks"""
    alpha: float = 1.0
    """Entropy regularization coefficient."""
    autotune: bool = False
    """automatic tuning of the entropy coefficient"""
    target_entropy_scale: float = 0.89
    """coefficient for scaling the autotune entropy target"""

    # Environment specific arguments
    start_problem: int = 1
    """the starting problem number"""
    end_problem: int = 200
    """the ending problem number"""
    
    # Training specific arguments
    num_iterations: int = 12000
    """the number of iterations"""
    # to be filled in runtime
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_baseline_update: int = 10
    """the number of baseline updates"""
    
    num_heads: int = 1
    """the number of heads in the GAT layer"""
    num_layers: int = 4
    """the number of layers in the GAT layer"""
    agent_layers: int = num_layers
    """the number of layers in the agent GAT layer"""
    task_layers: int = num_layers
    """the number of layers in the critic GAT layer"""
    
    # Graph specific arguments
    graph_mode: str = 'hgt_edge_resnet'
    """the mode of the graph (no_edge, edge, attention, attention_simple)"""
    critic_mode: str = 'hgt_edge_resnet'
    """the mode of the critic (no_edge, edge, attention, attention_simple)"""
    # Save Checkpoints
    save_location: str = "final_checkpoints"
    """the location to save the checkpoints"""
    checkpoint_step: int = 250
    """_summary_step to save the model"""
    continue_training: int = 1
    """the iteration to continue training from"""
    
    reward_mode: str = "base"
    """the reward mode for training [base/feasible]"""
    
    baseline_boosting: bool = False
    """if toggled, the baselines will be boosted"""
    
    num_qf: int = 2
    """the number of Q-functions"""
    temperature: float = 1.0
    """The Temperature Parameter for SoftMax for the sampler"""
    adaptive_temperature: bool = False
    """if toggled, the temperature will be adapted"""
    entropy_coeff: float = 0.01
    """the entropy coefficient"""
    
    timeit: str = None
    """if set to a location, the training time will be saved to that location"""

    # ablation study arguments for the reward calculation
    makespan_weight: float = 1.0
    """ the weight for the makespan component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 1.0, which means that the makespan component is fully included in the reward calculation. Setting this weight to 0.0 would exclude the makespan component from the reward calculation."""
    tardiness_weight: float = 0.0
    """ the weight for the tardiness component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 0.0, which means that the tardiness component is not included in the reward calculation. Setting this weight to a positive value would include the tardiness component in the reward calculation."""
    waiting_time_weight: float = 0.0
    """ the weight for the waiting time component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 0.0, which means that the waiting time component is not included in the reward calculation. Setting this weight to a positive value would include the waiting time component in the reward calculation."""
    capacity_violation_weight: float = 0.0
    """ the weight for the capacity violation component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 0.0, which means that the capacity violation component is not included in the reward calculation. Setting this weight to a positive value would include the capacity violation component in the reward calculation."""
    solver_time_weight: float = 0.0
    """ the weight for the solver time component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 0.0, which means that the solver time component is not included in the reward calculation. Setting this weight to a positive value would include the solver time component in the reward calculation."""
    warmstart_solution_weight: float = 0.0
    """ the weight for the warmstart solution component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 0.0, which means that the warmstart solution component is not included in the reward calculation. Setting this weight to a positive value would include the warmstart solution component in the reward calculation."""
    warmstart_alltimes_weight: float = 0.0
    """ the weight for the warmstart all times component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 0.0, which means that the warmstart all times component is not included in the reward calculation. Setting this weight to a positive value would include the warmstart all times component in the reward calculation."""
    primal_reward_weight: float = 0.0
    """ the weight for the primal reward component of the reward. The reward is calculated as a weighted sum of the components, and these weights can be adjusted to perform ablation studies on the importance of each component. The default value is 0.0, which means that the primal reward component is not included in the reward calculation. Setting this weight to a positive value would include the primal reward component in the reward calculation."""
    primal_feasible_reward_weight: float = 0.0
    """ the weight for the primal given the schedule is feasible"""
    primal_accept_reward_weight: float = 0.0
    """ the weight for the primal given the schedule is accepted by the solver (i.e., it is better than the current solution)"""

    time_limit: float = 10.0

def save_model(model, path):
    torch.save(model.state_dict(), path)
    
def load_model(model, path):
    model.load_state_dict(torch.load(path))
    return model

def get_discounted_reward(reward, num_tasks, gamma):
    # discounted_reward = np.ones(num_tasks) * reward
    # return discounted_reward
    # discounted_reward = np.zeros(num_tasks)
    # discounted_reward[-1] = reward
    discounted_reward = reward
    for i in range(num_tasks - 2, -1, -1):
        discounted_reward[i] = discounted_reward[i] + gamma * discounted_reward[i + 1]
        # discounted_reward[i] = gamma * discounted_reward[i + 1]
    return discounted_reward

CLIP_GRAD = 1.0

if __name__ == "__main__":
    args = tyro.cli(Args)
    print(args.env_id)

    # args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        if args.continue_training is not None and args.continue_training > 1:
            file_name = f"{args.save_location}/wandb_access_codes/{args.exp_name}__{'_'.join(args.env_id.split(' '))}__{args.num_heads}__{args.num_layers}__{args.graph_mode}_s{args.seed}_code.txt"
            if not os.path.exists(args.save_location):
                os.makedirs(args.save_location)
            if not os.path.exists(f'{args.save_location}/wandb_access_codes'):
                os.makedirs(f'{args.save_location}/wandb_access_codes')
            with open(file_name, "r") as f:
                # get the id from the file f
                wand_id = f.read().strip()
                print(run_name, wand_id)
                
        os.environ["WANDB_MODE"] = "offline" # store the wandb logs locally to avoid syncing issues, we can sync them later using the wandb cli
        # have the run location name be offline-run-YYYYMMDD-<hashid> so that we can easily identify the runs and sync them later
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            resume= "allow"
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TODO: write the Wandb access code into a single file for easy access
    if args.track:
        file_name = f"{args.save_location}/wandb_access_codes/{args.exp_name}__{'_'.join(args.env_id.split(' '))}__{args.num_heads}__{args.num_layers}__{args.graph_mode}_s{args.seed}_code.txt"
        if not os.path.exists(args.save_location):
            os.makedirs(args.save_location)
        if not os.path.exists(f'{args.save_location}/wandb_access_codes'):
            os.makedirs(f'{args.save_location}/wandb_access_codes')
        with open(file_name, "w") as f:
            print(f"{wandb.run.id}", file=f)
        print(f"Wandb ID is saved to {file_name}")
        # TRY NOT TO MODIFY: seeding
        # random.seed(args.seed)
        # np.random.seed(args.seed)
        # torch.manual_seed(args.seed)
        # torch.backends.cudnn.deterministic = args.torch_deterministic

    
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    set_seed(args.seed, device)

    layer_data = None
    # env setup (Batchs + Greedy + EDF)
    envs = [make_env(args.env_location, 1, 1, reward_mode=args.reward_mode) for _ in range(args.batch_size + 4)]
    # assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    actor = HetGatSolverSimultaneous(args.graph_mode, args.num_heads, args.num_layers, layer_data, args.temperature) # .to(device)
    actor_optimizer = optim.Adam(actor.parameters(), lr=args.policy_lr, eps=1e-8, weight_decay=1e-3)
        
    # if save_location does not exist, create it
    if not os.path.exists(args.save_location):
        os.makedirs(args.save_location)
    env_id = "_".join(args.env_id.split(" "))
    checkpoint_base = os.path.join(args.save_location, f"{args.exp_name}__{env_id}__{args.seed}__{args.graph_mode}__")
    
    if args.continue_training is None or args.continue_training <= 1:
        initial_checkpoint = checkpoint_base + f"{str(0).zfill(5)}.pt"
        save_model(actor, initial_checkpoint)
    else:
        checkpoint = checkpoint_base + f"{str(args.continue_training).zfill(5)}.pt"
        actor = load_model(actor, checkpoint)
        
    baselines = {
        "edf": EarliestDeadlineFirstAgent(),
        "improved_edf": ImprovedEarliestDeadlineFirstAgent(),
        # "milp_solver": MILPgit_Solver()
        
    }
    
    score_weights = {
        "makespan": args.makespan_weight,
        "tardiness": args.tardiness_weight,
        "waiting_time": args.waiting_time_weight,
        "capacity_violation": args.capacity_violation_weight,
        "solver_time": args.solver_time_weight,
        "warmstart_solution": args.warmstart_solution_weight,
        "warmstart_alltimes": args.warmstart_alltimes_weight,
        "primal_reward": args.primal_reward_weight,
        "primal_feasible_reward": args.primal_feasible_reward_weight,
        "primal_accept_reward": args.primal_accept_reward_weight
    }
    # Automatic entropy tuning
    if args.autotune:
        target_entropy = -args.target_entropy_scale * torch.log(1 / torch.tensor((envs[0].num_tasks)) + 1 / torch.tensor((envs[0].num_agents)))
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr, eps=1e-4)
    else:
        alpha = args.alpha

    start_time = time.time()
    if args.continue_training is not None or args.continue_training > 1:
        start = args.continue_training
    else:
        start = 1
        
    for global_step in range(start, args.num_iterations + 1):
        if args.timeit is not None:
            time_start = time.perf_counter()
        envs = [make_env(args.env_location, global_step, args.start_problem, args.end_problem, reward_mode=args.reward_mode) for _ in range(args.batch_size + len(baselines) + 1)]
        # Memory Buffers
        obs = [env.reset()[0] for env in envs]

        dones = torch.zeros(len(envs)).to(device)
        next_obs = [None for _ in range(len(envs))]
        
        if 'milp_solver' in baselines:
            baselines["milp_solver"].set_environment(envs[-1])
        max_steps = max([env.num_tasks for env in envs])
        print("MaxSteps", max_steps)
        print(f"Step {global_step}: Training - {'no_critic' not in args.reward_mode} - {args.partition_learning} - {global_step} - {args.learning_starts}")
        print("="*90)
        print(f"{global_step}:\tGreedy\t" + "\t".join([str(i) for i in range(args.batch_size)]) + "\tEDF\tImpEDF\tMILP")
        print("-"*90)
        scores = torch.zeros(len(envs)).to(device)
        final_rewards = torch.zeros(len(envs)).to(device)
            
        actions = [None for _ in range(len(envs))]
        raw_rewards = [None for _ in range(len(envs))]
        infeasible_counts = [None for _ in range(len(envs))]
        log_probs = [None for _ in range(args.batch_size + 1)]
        entropies = [None for _ in range(args.batch_size + 1)]
        advantages = [None for _ in range(args.batch_size + 1)]
        components = [None for _ in range(len(envs))]
        policy_time = [None for _ in range(len(envs))]
        for i, env in enumerate(envs):
            start_time = time.perf_counter()
            if i == 0:
                with torch.no_grad(): # Greedy Schedule for the first environment (0). Does not require gradient
                    schedule, log_prob, entropy, _ = actor.get_action_and_memory(obs[i], greedy=True)
            elif i <= args.batch_size:
                schedule, log_prob, entropy, _ = actor.get_action_and_memory(obs[i], adaptive_temperature=args.adaptive_temperature, greedy=False)
            else:
                schedule = []
                for step in range(0, max_steps):
                    if i == args.batch_size + 1:
                        schedule.append(baselines["edf"].get_action(obs[i])[0])
                        obs[i] = envs[i].step(schedule[-1])[0]
                    elif i == args.batch_size + 2:
                        schedule.append(baselines["improved_edf"].get_action(obs[i])[0])
                        obs[i] = envs[i].step(schedule[-1])[0]
                    elif i == args.batch_size + 3:
                        schedule.append(baselines["milp_solver"].get_action(obs[i])[0])
                        obs[i] = envs[i].step(schedule[-1])[0]
                    else:
                        raise ValueError(f"Invalid Environment ID: {i}")
            end_time = time.perf_counter()
            policy_time[i] = end_time - start_time
            print(f"{i}:\t{schedule}")
            actions[i] = schedule
            step_rewards = []
            if i <= args.batch_size:
                for action in schedule:
                    out = envs[i].step(action)
                    _, r, done, truncated, info = out
                    step_rewards.append(r)
                step_rewards = np.array(step_rewards)
                # reward = envs[i].get_raw_score()
                infeasible = envs[i].num_infeasible

                reward, step_penalties, comps = envs[i].get_continuous_score(schedule, score_weights=score_weights, time_limit=args.time_limit, use_heuristics=2, milp_seeds=[args.seed])
                step_rewards = np.zeros_like(step_rewards)
                # print(step_rewards.shape)
                step_rewards[-1] = reward
            else:
                infeasible = envs[i].num_infeasible
                reward, step_penalties, comps = envs[i].get_continuous_score(schedule, score_weights=score_weights, time_limit=args.time_limit, use_heuristics=2, milp_seeds=[args.seed])
            
            # reward = np.array(step_rewards)
            raw_rewards[i] = reward
            # infeasible_counts[i] = np.sum([1 if step_penalty[0] != 0.0 or step_penalty[1] != 0 else 0 for step_penalty in step_penalties])
            infeasible_counts[i] = np.sum(np.array(step_penalties) > 0.0)
            components[i] = comps
            if i <= args.batch_size:
                task_allocation_log_prob = log_prob[0]
                sequence_log_prob = log_prob[1]
                
                log_prob = task_allocation_log_prob + sequence_log_prob
                log_probs[i] = log_prob
                entropies[i] = entropy[0].mean() + entropy[1]
        
        for i, env in enumerate(envs):
            if i <= args.batch_size:
                
                # for i, env in enumerate(envs):
                #     if i <= args.batch_size:
                # print(raw_rewards)
                advantage = np.zeros(env.num_tasks)
                advantage[-1] = raw_rewards[i] - np.mean(raw_rewards[1:args.batch_size + 1])
                # advantage[-1] = raw_rewards[i] - raw_rewards[0] # baseline is the greedy reward
                # comps
                if score_weights["solver_time"] > 0.0:
                    # take the difference with the milp solver time to get how good the solution is.
                    # last comps is the deconstructed MILP reward
                    milp_time = comps["solver_time"] * envs[-1].deadline

                sequence_discounted_reward = get_discounted_reward(advantage, envs[i].num_tasks, args.gamma)
                advantages[i] = sequence_discounted_reward


        print("="*90)
        # print rewards 2 significant digits
        rewards_string = " ".join([f"{r:.2f}" for r in raw_rewards])
        print(f"Rewards:\t {rewards_string}")
        print(f"Infeasible:\t {' '.join([str(r) for r in infeasible_counts])}")
        print("="*90)
        # # Run Advantage Actor Critic since we have a single action
        # advantages = np.stack(advantages[1:])   
        # log_probs = torch.stack(log_probs[1:])
        # entropies = torch.stack(entropies[1:])
        
        advantages = np.stack(advantages)
        log_probs = torch.stack(log_probs)
        entropies = torch.stack(entropies)
        
        actor_loss = -1.0 * (log_probs * torch.tensor(advantages)).mean(1) - (args.entropy_coeff * entropies)
        # - 1.0 * (entropies - entropies.mean().detach()) / (entropies.max().detach() - entropies.min().detach() + 1e-9)
        
        # advantages = torch.tensor(np.array(raw_rewards[1:args.batch_size + 1]) - raw_rewards[0])
        # print(f"Advantages:\t\t {' '.join([str(r) for r in advantages.detach().cpu().numpy()])}")
        # # Calculate the loss
        # A_x_log_probs = [torch.stack(ta_A_x_log_probs[1:]), torch.stack(s_A_x_log_probs[1:])]
        # A_x_log_probs_stacked = torch.stack(A_x_log_probs)
        # entropies = [torch.stack(ta_entropies[1:]).mean(dim=1), torch.stack(s_log_probs[1:])]
        # entropies_stacked = torch.stack(entropies)
        # actor_loss = -1.0 * (A_x_log_probs_stacked.mean()) #  + args.entropy_coeff * entropies_stacked.mean())
        
        actor_optimizer.zero_grad()
        actor_loss.mean().backward()
        nn.utils.clip_grad_norm_(actor.parameters(), max_norm=CLIP_GRAD, norm_type=2)
        actor_optimizer.step()
        
        scores = np.array(raw_rewards)
        final_rewards = np.array(raw_rewards) 
        
        if args.timeit is not None:
            time_end = time.perf_counter()
            elapsed_time = time_end - time_start
            with open(args.timeit, "a") as f:
                f.write(f"Simultaneous_{args.graph_mode}, {global_step}, {elapsed_time}\n")
            print(f"Elapsed Time: {elapsed_time:.2f} seconds")
       
        if args.track:
            wandb.log(
                {
                    "steps": global_step,
                    "actor_loss": actor_loss.mean().item(),
                    "mean_sample_reward": scores[1:args.batch_size + 1].mean().item(),
                    "std_sample_reward": scores[1:args.batch_size + 1].std().item(),
                    "max_sample_reward": scores[1:args.batch_size + 1].max().item(),
                    "min_sample_reward": scores[1:args.batch_size + 1].min().item(),
                    "greedy_reward": scores[0].item(),
                    "edf_reward": scores[args.batch_size + 1].item(),
                    "improved_edf_reward": scores[args.batch_size + 2].item(),
                    "milp_reward": scores[args.batch_size + 3].item() if 'milp_solver' in baselines else 0.0,
                    # "edf": 
                    # "q_reward_1_mean": qf_values[0].mean().item(), # qf1_values.mean().item(),
                    # "q_reward_2_mean": qf_values[1].mean().item(), 
                    
                    "mean_sample_reward_last": final_rewards[1:args.batch_size + 1].mean().item(),
                    "std_sample_reward_last": final_rewards[1:args.batch_size + 1].std().item(),
                    "max_sample_reward_last": final_rewards[1:args.batch_size + 1].max().item(),
                    "min_sample_reward_last": final_rewards[1:args.batch_size + 1].min().item(),
                    "greedy_reward_last": final_rewards[0].item(),
                    "edf_reward_last": final_rewards[args.batch_size + 1].item(),
                    "improved_edf_reward_last": final_rewards[args.batch_size + 2].item(),
                    "milp_reward_last": final_rewards[args.batch_size + 3].item() if 'milp_solver' in baselines else 0.0,
                    
                    "greedy_infeasible": infeasible_counts[0],
                    "mean_infeasible": np.array(infeasible_counts[1:args.batch_size + 1]).mean().item(),
                    "max_infeasible": np.array(infeasible_counts[1:args.batch_size + 1]).max().item(),
                    "min_infeasible": np.array(infeasible_counts[1:args.batch_size + 1]).min().item(),
                    "edf_infeasible": infeasible_counts[args.batch_size + 1],
                    "improved_edf_infeasible": infeasible_counts[args.batch_size + 2],
                    "milp_infeasible": infeasible_counts[args.batch_size + 3] if 'milp_solver' in baselines else 0.0,

                    "comp_makespan_reward_greedy": components[0]["makespan"],
                    "comp_tardiness_greedy": components[0]["tardiness"],
                    "comp_waiting_time_greedy": components[0]["waiting_time"],
                    "comp_capacity_violation_greedy": components[0]["capacity_violation"],
                    "comp_solver_time_greedy": components[0]["solver_time"],
                    "comp_warmstart_time_greedy": components[0]["t_found"],
                    "comp_base_time_greedy":components[0]["base_t_found"],
                    "comp_ws_fail_greedy": components[0]["infeasible_time"],
                    "comp_warmstart_solution_greedy": components[0]["warmstart_solution"] if "warmstart_solution" in components[0] else 0.0,
                    "comp_policy_time_greedy": policy_time[0],

                    "comp_makespan_reward_edf": components[args.batch_size + 1]["makespan"],
                    "comp_tardiness_edf": components[args.batch_size + 1]["tardiness"],
                    "comp_waiting_time_edf": components[args.batch_size + 1]["waiting_time"],
                    "comp_capacity_violation_edf": components[args.batch_size + 1]["capacity_violation"],
                    "comp_solver_time_edf": components[args.batch_size + 1]["solver_time"],
                    "comp_warmstart_time_edf": components[args.batch_size + 1]["t_found"],
                    "comp_base_time_edf":components[args.batch_size + 1]["base_t_found"],
                    "comp_ws_fail_edf": components[args.batch_size + 1]["infeasible_time"],
                    "comp_warmstart_solution_edf": components[args.batch_size + 1]["warmstart_solution"] if "warmstart_solution" in components[args.batch_size + 1] else 0.0,
                    "comp_policy_time_edf": policy_time[args.batch_size + 1],

                    "comp_makespan_reward_improved_edf": components[args.batch_size + 2]["makespan"],
                    "comp_tardiness_improved_edf": components[args.batch_size + 2]["tardiness"],
                    "comp_waiting_time_improved_edf": components[args.batch_size + 2]["waiting_time"],
                    "comp_capacity_violation_improved_edf": components[args.batch_size + 2]["capacity_violation"],
                    "comp_solver_time_improved_edf": components[args.batch_size + 2]["solver_time"],
                    "comp_warmstart_time_improved_edf": components[args.batch_size + 2]["t_found"],
                    "comp_base_time_improved_edf":components[args.batch_size + 2]["base_t_found"],
                    "comp_ws_fail_improved_edf": components[args.batch_size + 2]["infeasible_time"],
                    "comp_warmstart_solution_improved_edf": components[args.batch_size + 2]["warmstart_solution"] if "warmstart_solution" in components[args.batch_size + 2] else 0.0,
                    "comp_policy_time_improved_edf": policy_time[args.batch_size + 2],

                    "comp_makespan_reward_milp": components[args.batch_size + 3]["makespan"] if 'milp_solver' in baselines else 0.0,
                    "comp_tardiness_milp": components[args.batch_size + 3]["tardiness"] if 'milp_solver' in baselines else 0.0,
                    "comp_waiting_time_milp": components[args.batch_size + 3]["waiting_time"] if 'milp_solver' in baselines else 0.0,
                    "comp_capacity_violation_milp": components[args.batch_size + 3]["capacity_violation"] if 'milp_solver' in baselines else 0.0,
                    "comp_solver_time_milp": components[args.batch_size + 3]["solver_time"] if 'milp_solver' in baselines else 0.0,
                    "comp_warmstart_time_milp": components[args.batch_size + 3]["t_found"] if 'milp_solver' in baselines else 0.0,
                    "comp_base_time_milp":components[args.batch_size + 3]["base_t_found"] if 'milp_solver' in baselines else 0.0,
                    "comp_ws_fail_milp": components[args.batch_size + 3]["infeasible_time"] if 'milp_solver' in baselines else 0.0,
                    "comp_warmstart_solution_milp": components[args.batch_size + 3]["warmstart_solution"] if 'milp_solver' in baselines and "warmstart_solution" in components[args.batch_size + 3] else 0.0,
                    "comp_policy_time_milp": policy_time[args.batch_size + 3] if 'milp_solver' in baselines else 0.0,

                    "comp_makespan_reward_mean": np.array([components[j]["makespan"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_tardiness_mean": np.array([components[j]["tardiness"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_waiting_time_mean": np.array([components[j]["waiting_time"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_capacity_violation_mean": np.array([components[j]["capacity_violation"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_solver_time_mean": np.array([components[j]["solver_time"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_warmstart_time_mean": np.array([components[j]["t_found"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_base_time_mean": np.array([components[j]["base_t_found"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_ws_fail_mean": np.array([components[j]["infeasible_time"] for j in range(1, args.batch_size + 1)]).mean().item(),
                    "comp_warmstart_solution_mean": np.array([components[j]["warmstart_solution"] if "warmstart_solution" in components[j] else 0.0 for j in range(1, args.batch_size + 1)]).mean().item(),

                    "comp_makespan_reward_max": np.array([components[j]["makespan"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_tardiness_max": np.array([components[j]["tardiness"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_waiting_time_max": np.array([components[j]["waiting_time"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_capacity_violation_max": np.array([components[j]["capacity_violation"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_solver_time_max": np.array([components[j]["solver_time"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_warmstart_time_max": np.array([components[j]["t_found"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_base_time_max": np.array([components[j]["base_t_found"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_ws_fail_max": np.array([components[j]["infeasible_time"] for j in range(1, args.batch_size + 1)]).max().item(),
                    "comp_warmstart_solution_max": np.array([components[j]["warmstart_solution"] if "warmstart_solution" in components[j] else 0.0 for j in range(1, args.batch_size + 1)]).max().item(),
                    
                    "comp_makespan_reward_min": np.array([components[j]["makespan"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_tardiness_min": np.array([components[j]["tardiness"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_waiting_time_min": np.array([components[j]["waiting_time"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_capacity_violation_min": np.array([components[j]["capacity_violation"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_solver_time_min": np.array([components[j]["solver_time"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_warmstart_time_min": np.array([components[j]["t_found"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_base_time_min": np.array([components[j]["base_t_found"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_ws_fail_min": np.array([components[j]["infeasible_time"] for j in range(1, args.batch_size + 1)]).min().item(),
                    "comp_warmstart_solution_min": np.array([components[j]["warmstart_solution"] if "warmstart_solution" in components[j] else 0.0 for j in range(1, args.batch_size + 1)]).min().item(),
            
            
                }
            )
        # update the target networks
        if global_step % 100 == 0:
            # writer.add_scalar("losses/qf1_values", qf_values[0].mean().item(), global_step)
            # writer.add_scalar("losses/qf2_values", qf_values[1].mean().item(), global_step)
            writer.add_scalar("losses/actor_loss", actor_loss.mean().item(), global_step)
            writer.add_scalar("losses/alpha", alpha, global_step)
            print("SPS:", int(global_step / (time.time() - start_time)))
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        if global_step % args.checkpoint_step == 0:
            save_model(actor, checkpoint_base + f"{str(global_step).zfill(5)}.pt")
                
    save_model(actor, checkpoint_base + f"{str(args.num_iterations).zfill(5)}.pt")
    # save_model(qf[0], checkpoint_base + f"qf1_{str(args.num_iterations).zfill(5)}.pt")
    # save_model(qf[1], checkpoint_base + f"qf2_{str(args.num_iterations).zfill(5)}.pt")
    # [env.close() for env in envs]
    writer.close()
    if args.track:
        wandb.finish()