import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import gym
import numpy as np

from stable_baselines3.common import base_class
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor, is_vecenv_wrapped


def evaluate_policy(
    model: "base_class.BaseAlgorithm",
    env: Union[gym.Env, VecEnv],
    n_eval_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    callback: Optional[Callable[[Dict[str, Any], Dict[str, Any]], None]] = None,
    reward_threshold: Optional[float] = None,
    return_episode_rewards: bool = False,
    warn: bool = True,
) -> Union[Tuple[float, float], Tuple[List[float], List[int]]]:
    """
    Runs policy for ``n_eval_episodes`` episodes and returns average reward.
    If a vector env is passed in, this divides the episodes to evaluate onto the
    different elements of the vector env. This static division of work is done to
    remove bias. See https://github.com/DLR-RM/stable-baselines3/issues/402 for more
    details and discussion.

    .. note::
        If environment has not been wrapped with ``Monitor`` wrapper, reward and
        episode lengths are counted as it appears with ``env.step`` calls. If
        the environment contains wrappers that modify rewards or episode lengths
        (e.g. reward scaling, early episode reset), these will affect the evaluation
        results as well. You can avoid this by wrapping environment with ``Monitor``
        wrapper before anything else.

    :param model: The RL agent you want to evaluate.
    :param env: The gym environment or ``VecEnv`` environment.
    :param n_eval_episodes: Number of episode to evaluate the agent
    :param deterministic: Whether to use deterministic or stochastic actions
    :param render: Whether to render the environment or not
    :param callback: callback function to do additional checks,
        called after each step. Gets locals() and globals() passed as parameters.
    :param reward_threshold: Minimum expected reward per episode,
        this will raise an error if the performance is not met
    :param return_episode_rewards: If True, a list of rewards and episode lengths
        per episode will be returned instead of the mean.
    :param warn: If True (default), warns user about lack of a Monitor wrapper in the
        evaluation environment.
    :return: Mean reward per episode, std of reward per episode.
        Returns ([float], [int]) when ``return_episode_rewards`` is True, first
        list containing per-episode rewards and second containing per-episode lengths
        (in number of steps).
    """
    is_monitor_wrapped = False
    from stable_baselines3.common.monitor import Monitor

    # Wrap env in DummyVecEnv if it is not a VecEnv
    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])

    # Check if env is wrapped with Monitor to record episode rewards and lengths
    is_monitor_wrapped = is_vecenv_wrapped(env, VecMonitor) or env.env_is_wrapped(Monitor)[0]

    if not is_monitor_wrapped and warn:
        warnings.warn(
            "Evaluation environment is not wrapped with a ``Monitor`` wrapper. "
            "This may result in modified episode lengths and rewards due to other wrappers. "
            "Consider wrapping environment first with ``Monitor`` wrapper.",
            UserWarning,
        )

    n_envs = env.num_envs
    episode_rewards = []
    episode_lengths = []
    task_completion_times = []  # Custom metric for task scheduling, if available

    # Tracking accumulators for each environment instance
    episode_counts = np.zeros(n_envs, dtype="int")
    episode_count_targets = np.array([(n_eval_episodes + i) // n_envs for i in range(n_envs)], dtype="int")

    current_rewards = np.zeros(n_envs)  # Accumulate rewards over each episode
    current_lengths = np.zeros(n_envs, dtype="int")
    observations = env.reset()
    states = None

    while (episode_counts < episode_count_targets).any():
        actions, _ = model.policy.predict(observations, deterministic=deterministic)
        
        if model.policy.simultaneous:
            for i in range(env.observation_space['task'].shape[0]):
                action = actions[:, i]
                _, rewards, dones, infos = env.step(action)
                current_lengths += 1
                current_rewards += rewards

        else:
            observations, rewards, dones, infos = env.step(actions)
            current_lengths += 1
            # Accumulate rewards and track lengths
            current_rewards += rewards

        for i in range(n_envs):
            if episode_counts[i] < episode_count_targets[i]:
                reward = rewards[i]
                done = dones[i]
                info = infos[i]

                if callback is not None:
                    callback(locals(), globals())

                if done:
                    # Only use accumulated reward at the end of each episode
                    if is_monitor_wrapped and "episode" in info:
                        # Use Monitor's episode reward if available
                        episode_rewards.append(info["episode"]["r"])
                        episode_lengths.append(info["episode"]["l"])
                        if "task_completion_time" in info:  # Custom metric tracking
                            task_completion_times.append(info["task_completion_time"])
                    else:
                        # Use accumulated rewards if no Monitor wrapper
                        episode_rewards.append(current_rewards[i])
                        episode_lengths.append(current_lengths[i])

                    # Reset accumulators for the next episode in this environment
                    episode_counts[i] += 1
                    current_rewards[i] = 0
                    current_lengths[i] = 0
                    if states is not None:
                        states[i] *= 0  # Reset state for LSTM/GRU policies if applicable

        if render:
            env.render()

    # Calculate mean and standard deviation for rewards and custom metrics
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)

    if reward_threshold is not None:
        assert mean_reward > reward_threshold, f"Mean reward below threshold: {mean_reward:.2f} < {reward_threshold:.2f}"

    if return_episode_rewards:
        return episode_rewards, episode_lengths

    # If custom metrics like task completion times were collected, log them
    if task_completion_times:
        mean_completion_time = np.mean(task_completion_times)
        std_completion_time = np.std(task_completion_times)
        print(f"Task Completion Time - Mean: {mean_completion_time:.2f}, Std: {std_completion_time:.2f}")

    return mean_reward, std_reward
