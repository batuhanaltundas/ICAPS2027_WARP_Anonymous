import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union
import datetime
from torch.utils.tensorboard import SummaryWriter

import numpy as np
import torch as th
from gymnasium import spaces

from stable_baselines3.common.base_class import BaseAlgorithm
# from stable_baselines3.common.buffers import DictRolloutBuffer, RolloutBuffer
from models.rl_helpers.buffers import DictRolloutBuffer, RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
# from stable_baselines3.common.policies import ActorCriticPolicy
from models.rl_helpers.ppo_policies import ActorCriticPolicy, ActorCriticPolicyGNN

from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
from stable_baselines3.common.vec_env import VecEnv
from utils.edge_space import Edge, EdgeInstance

SelfOnPolicyAlgorithm = TypeVar("SelfOnPolicyAlgorithm", bound="OnPolicyAlgorithm")


def unwrap_observation(obs):
    """
    Unwraps the transformed observation back to the original observation structure.
    """
    original_obs = {}

    for key, value in obs.items():
        if key == 'agent_to_state_source_nodes':
            original_obs['agent_to_state'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['agent_to_state_target_nodes'],
                edge_features=None
            )
        elif key == 'agent_to_task_source_nodes':
            original_obs['agent_to_task'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['agent_to_task_target_nodes'],
                edge_features=obs['agent_to_task_edge_features']
            )
        elif key == 'travel_source_nodes':
            original_obs['travel'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['travel_target_nodes'],
                edge_features=obs['travel_edge_features']
            )
        elif key == 'wait_time_source_nodes':
            original_obs['wait_time'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['wait_time_target_nodes'],
                edge_features=obs['wait_time_edge_features']
            )
        elif key == 'assigned_source_nodes':
            # Reassemble the 'assigned' observation structure
            assigned_source_nodes = obs[key]
            assigned_target_nodes = obs["assigned_target_nodes"]
            assigned_edge_features = obs["assigned_edge_features"]

            valid_indices = assigned_source_nodes != -1

            # Extract only the valid entries
            unwrapped_source_nodes = [row[mask] for row, mask in zip(assigned_source_nodes, valid_indices)]
            unwrapped_target_nodes = [row[mask] for row, mask in zip(assigned_target_nodes, valid_indices)]
            unwrapped_edge_features = assigned_edge_features[valid_indices] if value.size > 0 else None

            original_obs['assigned'] = EdgeInstance(
                source_nodes=unwrapped_source_nodes,
                target_nodes=unwrapped_target_nodes,
                edge_features=None
            )
        elif key == 'task_to_state_source_nodes':
            original_obs['task_to_state'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['task_to_state_target_nodes'],
                edge_features=None
            )
        elif key == 'agent_to_task_assignment_source_nodes':
            original_obs['agent_to_task_assignment'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['agent_to_task_assignment_target_nodes'],
                edge_features=obs['agent_to_task_assignment_edge_features']
            )
        elif key == 'task_to_task_assignment_source_nodes':
            original_obs['task_to_task_assignment'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['task_to_task_assignment_target_nodes'],
                edge_features=None
            )
        elif key == 'task_assignment_to_task_assignment_source_nodes':
            original_obs['task_assignment_to_task_assignment'] = EdgeInstance(
                source_nodes=value,
                target_nodes=obs['task_assignment_to_task_assignment_target_nodes'],
                edge_features=obs['task_assignment_to_task_assignment_edge_features']
            )
        elif key == 'task_to_task_select_source_nodes':
            task_to_task_select_source_nodes = obs[key]
            task_to_task_select_target_nodes = obs["task_to_task_select_target_nodes"]

            valid_indices = task_to_task_select_source_nodes != -1

            # Extract only the valid entries
            unwrapped_source_nodes = np.array(
                [row[mask] for row, mask in zip(task_to_task_select_source_nodes, valid_indices)])
            unwrapped_target_nodes = np.array(
                [row[mask] for row, mask in zip(task_to_task_select_target_nodes, valid_indices)])

            original_obs['task_to_task_select'] = EdgeInstance(
                source_nodes=unwrapped_source_nodes,
                target_nodes=unwrapped_target_nodes,
                edge_features=None
            )
        elif key == 'task':
            # For non-edge-related observations, keep them as they are
            original_obs[key] = value
        elif key == 'agent' or key == 'state' or key == 'task_assignment':
            # Handle any additional non-transformed observation keys
            original_obs[key] = value
        else:
            pass

    return original_obs


class OnPolicyAlgorithm(BaseAlgorithm):
    """
    The base for On-Policy algorithms (ex: A2C/PPO).

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: The learning rate, it can be a function
        of the current progress remaining (from 1 to 0)
    :param n_steps: The number of steps to run for each environment per update
        (i.e. batch size is n_steps * n_env where n_env is number of environment copies running in parallel)
    :param gamma: Discount factor
    :param gae_lambda: Factor for trade-off of bias vs variance for Generalized Advantage Estimator.
        Equivalent to classic advantage when set to 1.
    :param ent_coef: Entropy coefficient for the loss calculation
    :param vf_coef: Value function coefficient for the loss calculation
    :param max_grad_norm: The maximum value for the gradient clipping
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param rollout_buffer_class: Rollout buffer class to use. If ``None``, it will be automatically selected.
    :param rollout_buffer_kwargs: Keyword arguments to pass to the rollout buffer on creation.
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param monitor_wrapper: When creating an environment, whether to wrap it
        or not in a Monitor wrapper.
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    :param supported_action_spaces: The action spaces supported by the algorithm.
    """

    rollout_buffer: RolloutBuffer
    policy: ActorCriticPolicyGNN

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicyGNN]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule],
        n_steps: int,
        gamma: float,
        gae_lambda: float,
        ent_coef: float,
        vf_coef: float,
        max_grad_norm: float,
        use_sde: bool,
        sde_sample_freq: int,
        rollout_buffer_class: Optional[Type[RolloutBuffer]] = None,
        rollout_buffer_kwargs: Optional[Dict[str, Any]] = None,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        monitor_wrapper: bool = True,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        supported_action_spaces: Optional[Tuple[Type[spaces.Space], ...]] = None,
    ):
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            support_multi_env=True,
            monitor_wrapper=monitor_wrapper,
            seed=seed,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            supported_action_spaces=supported_action_spaces,
        )

        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.rollout_buffer_class = rollout_buffer_class
        self.rollout_buffer_kwargs = rollout_buffer_kwargs or {}

        if _init_setup_model:
            self._setup_model()

        current_datetime = datetime.datetime.now()
        current_date = current_datetime.date()
        current_time = current_datetime.time()
        formatted_date = current_date.strftime("%Y-%m-%d")
        formatted_time = current_time.strftime("%H:%M")
        log_dir = 'log/rl/ppo/debug/'
        log_dir = log_dir + formatted_date + "_" + formatted_time + "_" + str(seed) + "/"
        # log_dir = 
        self.writer = SummaryWriter(log_dir)

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        self.set_random_seed(self.seed)

        if self.rollout_buffer_class is None:
            if isinstance(self.observation_space, spaces.Dict):
                self.rollout_buffer_class = DictRolloutBuffer
            else:
                self.rollout_buffer_class = RolloutBuffer

        self.policy = self.policy_class(  # type: ignore[assignment]
            self.observation_space, self.action_space, self.lr_schedule, use_sde=self.use_sde, **self.policy_kwargs
        )
        self.rollout_buffer = self.rollout_buffer_class(
            self.n_steps,
            self.observation_space,  # type: ignore[arg-type]
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            **self.rollout_buffer_kwargs,
            simultaneous=self.policy.simultaneous if hasattr(self.policy, 'simultaneous') else False,
            num_tasks=self.env.action_space[0].n if hasattr(self.env, 'action_space') and isinstance(self.env.action_space[0], spaces.Discrete) else 1,
        )
        self.policy = self.policy.to(self.device)
        # Warn when not using CPdU with MlpPolicy
        self._maybe_recommend_cpu()

    def _maybe_recommend_cpu(self, mlp_class_name: str = "ActorCriticPolicy") -> None:
        """
        Recommend to use CPU only when using A2C/PPO with MlpPolicy.

        :param: The name of the class for the default MlpPolicy.
        """
        policy_class_name = self.policy_class.__name__
        if self.device != th.device("cpu") and policy_class_name == mlp_class_name:
            warnings.warn(
                f"You are trying to run {self.__class__.__name__} on the GPU, "
                "but it is primarily intended to run on the CPU when not using a CNN policy "
                f"(you are using {policy_class_name} which should be a MlpPolicy). "
                "See https://github.com/DLR-RM/stable-baselines3/issues/1245 "
                "for more info. "
                "You can pass `device='cpu'` or `export CUDA_VISIBLE_DEVICES=` to force using the CPU."
                "Note: The model will train, but the GPU utilization will be poor and "
                "the training might take longer than on CPU.",
                UserWarning,
            )

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.
        The term rollout here refers to the model-free notion and should not
        be used with the concept of rollout used in model-based RL or planning.

        :param env: The training environment
        :param callback: Callback that will be called at each step
            (and at the beginning and end of the rollout)
        :param rollout_buffer: Buffer to fill with rollouts
        :param n_rollout_steps: Number of experiences to collect per environment
        :return: True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert self._last_obs is not None, "No previous observation was provided"
        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        episode_rewards = [[] for _ in range(env.num_envs)]
        l = []

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():
                # Convert to pytorch tensor or to TensorDict
                # obs_tensor = self.manual_obs_as_tensor(self.unwrap_observation(self._last_obs), self.device)
                # print(self._last_obs)
                obs_tensor = unwrap_observation(self._last_obs)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()

            # Rescale and perform action
            clipped_actions = actions

            if isinstance(self.action_space, spaces.Box):
                if self.policy.squash_output:
                    # Unscale the actions to match env bounds
                    # if they were previously squashed (scaled in [-1, 1])
                    clipped_actions = self.policy.unscale_action(clipped_actions)
                else:
                    # Otherwise, clip the actions to avoid out of bound error
                    # as we are sampling from an unbounded Gaussian distribution
                    clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)
            if self.policy.simultaneous:
                # the action is the entire schedule
                # run the entire schedule in the environment:
                num_tasks = self.env.action_space[0].n
                dones = np.array([False] * env.num_envs)  # Initialize dones to False
                rewards = np.zeros((num_tasks, env.num_envs))  # Initialize rewards to zero
                i = 0
                while not all(dones):
                    new_obs, reward, dones, infos = env.step(clipped_actions[:, i, :])
                    rewards[i] = reward
                    self.num_timesteps += env.num_envs
                    # Give access to local variables
                    callback.update_locals(locals())
                    if not callback.on_step():
                        return False

                    self._update_info_buffer(infos, dones)
                    n_steps += 1
                    i += 1
                # because the simultanous policy takes in s_0 as the only observation, the state action pair is batched across the schedule length
                           
            else:
                new_obs, rewards, dones, infos = env.step(clipped_actions)  # modified here.
                self.num_timesteps += env.num_envs

                # Give access to local variables
                callback.update_locals(locals())
                if not callback.on_step():
                    return False

                self._update_info_buffer(infos, dones)
                n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                # Reshape in case of discrete action
                actions = actions.reshape(-1, 1)

            # For sequential: this is a single observation, task-agent pair, relative reward, and log probability
            # For simultaneous: this is a full schedule, relative rewards for each task-agent pair, and log probabilities
            
            l.append({"obs": self._last_obs,
                      "action": actions,
                      "reward": rewards,
                      "episode_starts": self._last_episode_starts,
                      # "value": th.tensor(np.zeros(len(actions))),
                      "value": values,
                      "log_prob": log_probs,
                      "baseline": np.array([d["ground_truth"] for d in infos if "ground_truth" in d])})

            if all(dones):
                final_reward = l[len(l)-1]['reward']
                baseline_reward = l[len(l)-1]['baseline']
                num_tasks = self.env.action_space[0].n
                if self.policy.simultaneous:
                    # # compute final reward across the entire schedule
                    # discounted_final_reward = final_reward.copy()
                    # discounted_baseline_reward = np.zeros_like(final_reward)
                    # for i in range(num_tasks-2, -1, -1): # iterate backwards
                    #     discounted_final_reward[i] += self.gamma * discounted_final_reward[i+1]
                    #
                    # for i in range(num_tasks):
                    #     discounted_baseline_reward[i] += self.gamma ** (num_tasks - (i + 1)) * baseline_reward
                    # new_reward = discounted_final_reward - discounted_baseline_reward
                    # new_r = new_reward.T

                    new_r = l[len(l)-1]['reward'][num_tasks - 1]

                    rollout_buffer.add(
                        l[len(l)-1]['obs'],  # Use the first observation in the buffer
                        l[len(l)-1]['action'],  # Use the first action in the buffer
                        new_r,  # Use the computed discounted reward
                        # discounted_final_reward.sum(axis=0),
                        l[len(l)-1]['episode_starts'],  # Use the first value in the buffer
                        l[len(l)-1]['value'],  # Use the first episode start in the buffer
                        l[len(l)-1]['log_prob'],  # Use the first log probability in the buffer,
                        # l[0]['log_prob'].sum(axis=-1),
                        simultaneous=True  # Indicate that this is a simultaneous policy
                    )
                    # print(new_reward)
                else:
                    for i, d in zip(range(1, len(l)+1), l):
                        # Compute the discounted reward for each step in the episode
                        n = self.env.envs[0].num_tasks
                        new_reward = [final_reward[idx] * self.gamma ** (n - i) - baseline_reward[idx] * self.gamma ** (n - i) for idx in range(len(final_reward))]
                        # add state, action, discounted reward, episode start, value, and log probability to the buffer
                        rollout_buffer.add(d['obs'], d['action'], new_reward, d['episode_starts'], d['value'], d['log_prob'])
                    
                # i = 1
                # for d in l:
                #     new_reward = [final_reward[idx] * self.gamma ** (n - i) - baseline_reward[idx] * self.gamma ** (n - i) for idx in range(len(final_reward))]
                #     # add state, action, discounted reward, episode start, value, and log probability to the buffer
                #     rollout_buffer.add(d['obs'], d['action'], new_reward, d['episode_starts'], d['value'], d['log_prob'])
                #     i += 1
                l = []
            # else:
            #     l.append({"obs": self.unwrap_observation(self._last_obs),
            #             "action": actions,
            #             "reward": rewards,
            #             "episode_starts": self._last_episode_starts,
            #             "value": 0.0,
            #             "log_prob": log_probs})

            # if dones.all:
            #     final_rewards = [rewards[i] for i in range(n_steps-1, n_steps, len(rewards))]

            # for idx, done in enumerate(dones):
            #     if done:
            #         # Assign the final reward (makespan) to each step in this episode
            #         final_reward = rewards[idx]
            #         i = 1
            #         n = self.env.envs[0].num_tasks
            #         for step_data in episode_rewards[idx]:
            #             rollout_buffer.add(
            #                 step_data["obs"], step_data["action"], final_reward * self.gamma ^ (n - i),
            #                 step_data["episode_starts"], step_data["value"],
            #                 step_data["log_prob"]
            #             )
            #             i += 1
            #         episode_rewards[idx] = []  # Reset rewards for this environment
            #
            #     else:
            #         # Store intermediate steps with a placeholder reward (will assign final reward on completion)
            #         episode_rewards[idx].append({
            #             "obs": self.unwrap_observation(self._last_obs[idx]),
            #             "action": actions[idx],
            #             "reward": 0.0,  # Temporary reward; will assign final reward on completion
            #             "episode_starts": self._last_episode_starts[idx],
            #             "value": 0.0,
            #             "log_prob": log_probs[idx],
            #         })

            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            # Compute value for the last timestep
            # values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]
            # values = None
            values = self.policy.predict_values(new_obs)

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)  # do we need this?

        callback.update_locals(locals())

        callback.on_rollout_end()

        return True

    def train(self) -> None:
        """
        Consume current rollout data and update policy parameters.
        Implemented by individual algorithms.
        """
        raise NotImplementedError

    def _dump_logs(self, iteration: int) -> None:
        """
        Write log.

        :param iteration: Current logging iteration
        """
        assert self.ep_info_buffer is not None
        assert self.ep_success_buffer is not None

        time_elapsed = max((time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon)
        fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
        self.logger.record("time/iterations", iteration, exclude="tensorboard")
        if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
            self.logger.record("rollout/ep_rew_mean", safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]))
            self.logger.record("rollout/ep_len_mean", safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]))
        self.logger.record("time/fps", fps)
        self.logger.record("time/time_elapsed", int(time_elapsed), exclude="tensorboard")
        self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
        if len(self.ep_success_buffer) > 0:
            self.logger.record("rollout/success_rate", safe_mean(self.ep_success_buffer))
        self.logger.dump(step=self.num_timesteps)

    def learn(
        self: SelfOnPolicyAlgorithm,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "OnPolicyAlgorithm",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfOnPolicyAlgorithm:
        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name,
            progress_bar,
        )

        callback.on_training_start(locals(), globals())

        assert self.env is not None

        # total_timesteps is the total training steps.
        while self.num_timesteps < total_timesteps:
            continue_training = self.collect_rollouts(self.env, callback, self.rollout_buffer, n_rollout_steps=self.n_steps)

            if not continue_training:
                break

            iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

            # Display training infos
            # if log_interval is not None and iteration % log_interval == 0:
            #     assert self.ep_info_buffer is not None
            #     self._dump_logs(iteration)
            print("Finished collect buffer iteration: " + str(iteration))

            self.train()

        callback.on_training_end()

        self.writer.close()

        return self

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "policy.optimizer"]

        return state_dicts, []

    def manual_obs_as_tensor(self, observation, device):
        """
        Moves the observation to the given device.

        :param obs:
        :param device: PyTorch device
        :return: PyTorch tensor of the observation on a desired device.
        """
        if observation is None:
            return None
        elif isinstance(observation, dict):
            # Recursively process each item in the dictionary
            return {key: self.manual_obs_as_tensor(value, device) for key, value in observation.items()}
        elif isinstance(observation, list):
            # Convert lists of observations
            return [self.manual_obs_as_tensor(item, device) for item in observation]
        elif isinstance(observation, np.ndarray):
            # Convert numpy array to tensor
            return th.as_tensor(observation, device=device)
        elif isinstance(observation, th.Tensor):
            # Move tensor to the specified device
            return observation.to(device)
        else:
            # For other data types, just return them directly
            return observation


