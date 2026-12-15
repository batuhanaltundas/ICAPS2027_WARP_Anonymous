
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

import pandas as pd

import matplotlib
import matplotlib.pyplot as plt

def moving_average(x, w):
    return (np.convolve(x, np.ones(w)) / w)[w:-(w)]

    
def get_checkpoints(save_location, env_prefix, seeds, model_name, models, problem_sets, problem_sets_prefixes, reward_models, baselines, key_words=None, save=False, initial_performance=False, checkpoint_steps=500, wandb_entity=None):
    try:
        import wandb
    except ModuleNotFoundError as error:
        if error.name != "wandb":
            raise
        raise RuntimeError(
            "Selecting checkpoints from W&B history requires the optional "
            "dependency: pip install -r requirements_wandb.txt. "
            "Local checkpoint evaluation does not require W&B."
        ) from error
    
    # problem_sets_prefixes = ["r5t20f30"]
    problem_sizes = [200]
    num_heads = 8
    num_layers = 4
    model_checkpoints = {}
    
    for problem_set_prefix in problem_sets_prefixes:
        for problem_size in problem_sizes:

            baselines_run = False
            for i, model in enumerate(models):
                xaxis = None
                y_values = []
                for reward_model in reward_models:
                    for seed in seeds:
                        env_id = f"{env_prefix} {problem_set_prefix}{problem_size}p {model_name[i]}"
                        # env_id = f"train {problem_set_prefix} h8l3 p{problem_size} hgtedge makespan reward edgeattention1 resnet all wt nbb split q_opt" # s{seed}"
                        # print("ENVID:", env_id)
                        # TODO: write the Wandb access code into a single file for easy access
                        file_name = f"final_checkpoints/wandb_access_codes/sac_wip__{'_'.join(env_id.split(' '))}_{reward_model}"
                        if key_words is not None:
                            for key in key_words:
                                file_name += f"_{key}"
                        file_name += f"__{num_heads}__{num_layers}__{model}_s{seed}_code.txt"
                        if os.path.exists(file_name):
                            with open(file_name, "r") as f:
                                wandb_id = f.read().strip()
                                
                            # print(f"Wandb ID is loaded from {env_id} {model} {seed}: {wandb_id}")
                        else:
                            raise FileNotFoundError(f"{file_name} does not exist")
                        
                        # read the wandb file and find the highest scoring checkpoint
                        # save the checkpoint to the final_checkpoints folder for evaluation
                        entity = wandb_entity or os.environ.get("WANDB_ENTITY")
                        if not entity:
                            raise ValueError("Set WANDB_ENTITY or pass wandb_entity to select a W&B account.")
                        folder = f"{entity}/Task Allocation and Scheduling with Path Planning using GNNs"
                        api = wandb.Api(timeout=120)
                        wandb_file = os.path.join(folder, wandb_id)
                        run = api.run(wandb_file)
                        data = run.history()
                        df = pd.DataFrame(data)
                        y = df['greedy_reward'].dropna().to_numpy()
                        if initial_performance:
                            checkpoint_id = 0
                        else:
                            ma = np.convolve(y, np.ones(problem_size)/problem_size)[problem_size-1:-problem_size+1]
                            # find the highest scoring checkpoint stored every 500 steps (for the relevant checkpoint id)
                            max_score = ma[::checkpoint_steps]
                            # print(len(max_score))
                            if len(max_score) <= 1:
                                checkpoint_id = 0
                            else:
                                max_score_index = np.argmax(max_score[1:])
                                checkpoint_id = (max_score_index + 1) * checkpoint_steps # ignore zero index
                                # checkpoint_id = 0 # ignore the checkpoint id for initial performance extraction
                            print(f"{env_id} {model} {seed}: {wandb_id} : {len(ma)} {checkpoint_id}")
                        checkpoint_location = f"{save_location}/sac_wip__{'_'.join(env_id.split(' '))}_{reward_model}"
                        if key_words is not None:
                            for key in key_words:
                                checkpoint_location += f"_{key}"
                        checkpoint_location += f"__{seed}__{models[i]}__{str(checkpoint_id).zfill(5)}.pt"
                        
                        print(checkpoint_location)
                        if 'no_critic' in reward_model:
                            model_checkpoints[f"{model} {seed} {problem_set_prefix} nc"] = checkpoint_location
                        else:
                            model_checkpoints[f"{model} {seed} {problem_set_prefix}"] = checkpoint_location
                        
                        # check if the checkpoint exists
                        if not os.path.exists(checkpoint_location):
                            raise FileNotFoundError(f"{checkpoint_location} does not exist")
                        
                        wandb_file = os.path.join(folder, wandb_id)
                        run = api.run(wandb_file)
                        data = run.history()
                        df = pd.DataFrame(data)
                        if not baselines_run:
                            for baseline in baselines:
                                if baseline not in df.columns:
                                    continue
                                y = df[baseline].dropna().to_numpy()
                                y = moving_average(y, problem_size)
                                # if len(y) > length:
                                #     y = y[:length]
                                x = np.arange(len(y))
                                plt.plot(x, y, label = baseline)
                            length = len(y)
                            baselines_run = True

                        y = df['greedy_reward'].dropna().to_numpy()
                        # y = np.concatenate((y_old, y))
                        # moving average for y
                        y = moving_average(y, problem_size)
                        if len(y) > length:
                            y = y[:length]
                        x = np.arange(len(y))
                        y_values.append(y.tolist())
                        if xaxis is None or len(x) < len(xaxis):
                            xaxis = x
                        
                # multiple seeds for the same model, use fill_between to show the variance
                y_np = np.array([y[:len(xaxis)] for y in y_values])
                y_mean = np.mean(y_np, axis=0)
                y_min = np.min(y_np, axis=0)
                y_max = np.max(y_np, axis=0)
                p = plt.plot(xaxis, y_max, label=model)
                plt.fill_between(xaxis, y_min, y_max, alpha=0.2, color=p[0].get_color())
                for y in y_values:
                    plt.plot(xaxis, y[:len(xaxis)], alpha=0.5, color=p[0].get_color())
                
                    
                font = {# 'family' : 'normal',
                        # 'weight' : 'bold',
                        'size'   : 18}

            matplotlib.rc('font', **font)
            lgd = plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
            # # x = df['steps'].to_numpy()
            # y = df['greedy_reward'].dropna().to_numpy()
            # # moving average for y
            # print(y)
            # y = moving_average(y, 200)
            # print(y)
            # x = np.arange(len(y))
            # plt.plot(x, y)

            plt.xlabel('Steps', fontsize = font['size'])
            plt.xticks(fontsize=font['size'])
            plt.ylabel('Reward (Higher is better)', fontsize = font['size'])
            plt.yticks(fontsize=font['size'])
            plt.title(f'Training Curve for Soft Actor Critic for {len(seeds)} Seeds {problem_set_prefix}', fontsize = font['size'])
            
            if save:
                plt.savefig(f"figures/{problem_set_prefix}_training_curve.png", bbox_extra_artists=(lgd,), bbox_inches='tight')
            plt.cla()
    # print(model_checkpoints)
    return model_checkpoints

if __name__ == "__main__":
    env_prefix = "paper init"
    seeds = [10, 11, 12]
    model_name = ["hetgat", "hetgat_resnet", "hgt", "hgt_edge", "hgt_edge_resnet", "hgt-edge-resnet_wbb"]
    models = ["hetgat", "hetgat_resnet", "hgt", "hgt_edge", "hgt_edge_resnet", "hgt_edge_resnet_bb"]
    problem_sets = ["data/problem_set_r2_t5_s10_f30_w50_euc_2000", "data/problem_set_r5_t20_s10_f30_w50_euc_2000"]
    problem_sets_prefixes = ["2r5t", "5r20t"]
    baselines = ['milp_reward', 'improved_edf_reward', 'edf_reward'] # , 'max_sample_reward', 'mean_sample_reward', 'min_sample_reward']
    
    get_checkpoints(env_prefix, seeds, model_name, models, problem_sets, problem_sets_prefixes, baselines)
