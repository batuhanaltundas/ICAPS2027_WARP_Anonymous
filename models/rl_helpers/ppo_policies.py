import collections
import copy
import warnings
from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces
from torch import nn
import os

from utils.edge_space import Edge, EdgeInstance
from stable_baselines3.common.distributions import (
    BernoulliDistribution,
    CategoricalDistribution,
    DiagGaussianDistribution,
    Distribution,
    MultiCategoricalDistribution,
    StateDependentNoiseDistribution,
    make_proba_distribution,
)
from stable_baselines3.common.preprocessing import get_action_dim, is_image_space, maybe_transpose, preprocess_obs
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    MlpExtractor,
    NatureCNN,
    create_mlp,
)
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule
from stable_baselines3.common.utils import get_device, is_vectorized_observation, obs_as_tensor

from solvers.hetgat_solver_individual import HetGatSolverIndividual, HetGatSolverIndividualTaskFirst
from solvers.hetgat_solver_simultaneous import HetGatSolverSimultaneous
from models.graph_scheduler import GraphSchedulerCritic
from solvers.graph_scheduler_critic import GraphStateValueCritic

from stable_baselines3.common.policies import BasePolicy

SelfBaseModel = TypeVar("SelfBaseModel", bound="BaseModel")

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
            assigned_source_nodes = obs[key].numpy()
            assigned_target_nodes = obs["assigned_target_nodes"].numpy()
            assigned_edge_features = obs["assigned_edge_features"]

            valid_indices = assigned_source_nodes != -1

            # Extract only the valid entries
            unwrapped_source_nodes = [row[mask] for row, mask in zip(assigned_source_nodes, valid_indices)]
            unwrapped_target_nodes = [row[mask] for row, mask in zip(assigned_target_nodes, valid_indices)]
            unwrapped_edge_features = None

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
            task_to_task_select_source_nodes = obs[key].numpy()
            task_to_task_select_target_nodes = obs["task_to_task_select_target_nodes"].numpy()

            valid_indices = task_to_task_select_source_nodes != -1

            # Extract only the valid entries
            unwrapped_source_nodes = [row[mask] for row, mask in zip(task_to_task_select_source_nodes, valid_indices)]
            unwrapped_target_nodes = [row[mask] for row, mask in zip(task_to_task_select_target_nodes, valid_indices)]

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

def unwrap_observation_predict(obs):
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

def separate_stacked_observation(obs_dict):
    """
    Separates a stacked observation dictionary into individual observations.

    Args:
        obs_dict (dict): A dictionary where each key contains a stacked tensor.

    Returns:
        list[dict]: A list of dictionaries, one for each individual observation.
    """
    batch_size = next(iter(obs_dict.values())).shape[0]  # Get the batch size from the first key
    separated_observations = []

    for i in range(batch_size):
        # Create a single observation dictionary for environment `i`
        single_obs = {key: value[i] for key, value in obs_dict.items()}
        separated_observations.append(unwrap_observation(single_obs))

    return separated_observations

class BaseModel(nn.Module):
    """
    The base model object: makes predictions in response to observations.

    In the case of policies, the prediction is an action. In the case of critics, it is the
    estimated value of the observation.

    :param observation_space: The observation space of the environment
    :param action_space: The action space of the environment
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param features_extractor: Network to extract features
        (a CNN when using images, a nn.Flatten() layer otherwise)
    :param normalize_images: Whether to normalize images or not,
         dividing by 255.0 (True by default)
    :param optimizer_class: The optimizer to use,
        ``th.optim.Adam`` by default
    :param optimizer_kwargs: Additional keyword arguments,
        excluding the learning rate, to pass to the optimizer
    """

    optimizer: th.optim.Optimizer

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        features_extractor: Optional[BaseFeaturesExtractor] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()

        if optimizer_kwargs is None:
            optimizer_kwargs = {}

        if features_extractor_kwargs is None:
            features_extractor_kwargs = {}

        self.observation_space = observation_space
        self.action_space = action_space
        self.features_extractor = features_extractor
        self.normalize_images = normalize_images

        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs

        self.features_extractor_class = features_extractor_class
        self.features_extractor_kwargs = features_extractor_kwargs
        # Automatically deactivate dtype and bounds checks
        if not normalize_images and issubclass(features_extractor_class, (NatureCNN, CombinedExtractor)):
            self.features_extractor_kwargs.update(dict(normalized_image=True))

    def _update_features_extractor(
        self,
        net_kwargs: Dict[str, Any],
        features_extractor: Optional[BaseFeaturesExtractor] = None,
    ) -> Dict[str, Any]:
        """
        Update the network keyword arguments and create a new features extractor object if needed.
        If a ``features_extractor`` object is passed, then it will be shared.

        :param net_kwargs: the base network keyword arguments, without the ones
            related to features extractor
        :param features_extractor: a features extractor object.
            If None, a new object will be created.
        :return: The updated keyword arguments
        """
        net_kwargs = net_kwargs.copy()
        if features_extractor is None:
            # The features extractor is not shared, create a new one
            features_extractor = self.make_features_extractor()
        net_kwargs.update(dict(features_extractor=features_extractor, features_dim=features_extractor.features_dim))
        return net_kwargs

    def make_features_extractor(self) -> BaseFeaturesExtractor:
        """Helper method to create a features extractor."""
        return self.features_extractor_class(self.observation_space, **self.features_extractor_kwargs)

    def extract_features(self, obs: PyTorchObs, features_extractor: BaseFeaturesExtractor) -> th.Tensor:
        """
        Preprocess the observation if needed and extract features.

        :param obs: Observation
        :param features_extractor: The features extractor to use.
        :return: The extracted features
        """
        preprocessed_obs = preprocess_obs(obs, self.observation_space, normalize_images=self.normalize_images)
        return features_extractor(preprocessed_obs)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        """
        Get data that need to be saved in order to re-create the model when loading it from disk.

        :return: The dictionary to pass to the as kwargs constructor when reconstruction this model.
        """
        return dict(
            observation_space=self.observation_space,
            action_space=self.action_space,
            # Passed to the constructor by child class
            # squash_output=self.squash_output,
            # features_extractor=self.features_extractor
            normalize_images=self.normalize_images,
        )

    @property
    def device(self) -> th.device:
        """Infer which device this policy lives on by inspecting its parameters.
        If it has no parameters, the 'cpu' device is used as a fallback.

        :return:"""
        for param in self.parameters():
            return param.device
        return get_device("cpu")

    def save(self, path: str) -> None:
        """
        Save model to a given location.

        :param path:
        """
        th.save({"state_dict": self.state_dict(), "data": self._get_constructor_parameters()}, path)

    @classmethod
    def load(cls: Type[SelfBaseModel], path: str, device: Union[th.device, str] = "auto") -> SelfBaseModel:
        """
        Load model from path.

        :param path:
        :param device: Device on which the policy should be loaded.
        :return:
        """
        device = get_device(device)
        # Note(antonin): we cannot use `weights_only=True` here because we need to allow
        # gymnasium imports for the policy to be loaded successfully
        saved_variables = th.load(path, map_location=device, weights_only=False)

        # Create policy object
        model = cls(**saved_variables["data"])
        # Load weights
        model.load_state_dict(saved_variables["state_dict"])
        model.to(device)
        return model

    def load_from_vector(self, vector: np.ndarray) -> None:
        """
        Load parameters from a 1D vector.

        :param vector:
        """
        th.nn.utils.vector_to_parameters(th.as_tensor(vector, dtype=th.float, device=self.device), self.parameters())

    def parameters_to_vector(self) -> np.ndarray:
        """
        Convert the parameters to a 1D vector.

        :return:
        """
        return th.nn.utils.parameters_to_vector(self.parameters()).detach().cpu().numpy()

    def set_training_mode(self, mode: bool) -> None:
        """
        Put the policy in either training or evaluation mode.

        This affects certain modules, such as batch normalisation and dropout.

        :param mode: if true, set to training mode, else set to evaluation mode
        """
        self.train(mode)

    def is_vectorized_observation(self, observation: Union[np.ndarray, Dict[str, np.ndarray]]) -> bool:
        """
        Check whether or not the observation is vectorized,
        apply transposition to image (so that they are channel-first) if needed.
        This is used in DQN when sampling random action (epsilon-greedy policy)

        :param observation: the input observation to check
        :return: whether the given observation is vectorized or not
        """
        vectorized_env = False
        if isinstance(observation, dict):
            assert isinstance(
                self.observation_space, spaces.Dict
            ), f"The observation provided is a dict but the obs space is {self.observation_space}"
            for key, obs in observation.items():
                obs_space = self.observation_space.spaces[key]
                vectorized_env = vectorized_env or is_vectorized_observation(maybe_transpose(obs, obs_space), obs_space)
        else:
            vectorized_env = is_vectorized_observation(
                maybe_transpose(observation, self.observation_space), self.observation_space
            )
        return vectorized_env

    def obs_to_tensor(self, observation: Union[np.ndarray, Dict[str, np.ndarray]]) -> Tuple[PyTorchObs, bool]:
        """
        Convert an input observation to a PyTorch tensor that can be fed to a model.
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :return: The observation as PyTorch tensor
            and whether the observation is vectorized or not
        """
        vectorized_env = False
        if isinstance(observation, dict):
            assert isinstance(
                self.observation_space, spaces.Dict
            ), f"The observation provided is a dict but the obs space is {self.observation_space}"
            # need to copy the dict as the dict in VecFrameStack will become a torch tensor
            observation = copy.deepcopy(observation)
            for key, obs in observation.items():
                obs_space = self.observation_space.spaces[key]
                if is_image_space(obs_space):
                    obs_ = maybe_transpose(obs, obs_space)
                else:
                    obs_ = np.array(obs)
                vectorized_env = vectorized_env or is_vectorized_observation(obs_, obs_space)
                # Add batch dimension if needed
                observation[key] = obs_.reshape((-1, *self.observation_space[key].shape))  # type: ignore[misc]

        elif is_image_space(self.observation_space):
            # Handle the different cases for images
            # as PyTorch use channel first format
            observation = maybe_transpose(observation, self.observation_space)

        else:
            observation = np.array(observation)

        if not isinstance(observation, dict):
            # Dict obs need to be handled separately
            vectorized_env = is_vectorized_observation(observation, self.observation_space)
            # Add batch dimension if needed
            observation = observation.reshape((-1, *self.observation_space.shape))  # type: ignore[misc]

        obs_tensor = obs_as_tensor(observation, self.device)
        return obs_tensor, vectorized_env


class BasePolicy(BaseModel, ABC):
    """The base policy object.

    Parameters are mostly the same as `BaseModel`; additions are documented below.

    :param args: positional arguments passed through to `BaseModel`.
    :param kwargs: keyword arguments passed through to `BaseModel`.
    :param squash_output: For continuous actions, whether the output is squashed
        or not using a ``tanh()`` function.
    """

    features_extractor: BaseFeaturesExtractor

    def __init__(self, *args, squash_output: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._squash_output = squash_output

    @staticmethod
    def _dummy_schedule(progress_remaining: float) -> float:
        """(float) Useful for pickling policy."""
        del progress_remaining
        return 0.0

    @property
    def squash_output(self) -> bool:
        """(bool) Getter for squash_output."""
        return self._squash_output

    @staticmethod
    def init_weights(module: nn.Module, gain: float = 1) -> None:
        """
        Orthogonal initialization (used in PPO and A2C)
        """
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.orthogonal_(module.weight, gain=gain)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    @abstractmethod
    def _predict(self, observation: PyTorchObs, deterministic: bool = False) -> th.Tensor:
        """
        Get the action according to the policy for a given observation.

        By default provides a dummy implementation -- not all BasePolicy classes
        implement this, e.g. if they are a Critic in an Actor-Critic method.

        :param observation:
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy
        """

    def predict(
        self,
        observation: Union[np.ndarray, Dict[str, np.ndarray]],
        state: Optional[Tuple[np.ndarray, ...]] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        """
        Get the policy action from an observation (and optional hidden state).
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :param state: The last hidden states (can be None, used in recurrent policies)
        :param episode_start: The last masks (can be None, used in recurrent policies)
            this correspond to beginning of episodes,
            where the hidden states of the RNN must be reset.
        :param deterministic: Whether or not to return deterministic actions.
        :return: the model's action and the next hidden state
            (used in recurrent policies)
        """
        # Switch to eval mode (this affects batch norm / dropout)
        self.set_training_mode(False)

        # Check for common mistake that the user does not mix Gym/VecEnv API
        # Tuple obs are not supported by SB3, so we can safely do that check
        if isinstance(observation, tuple) and len(observation) == 2 and isinstance(observation[1], dict):
            raise ValueError(
                "You have passed a tuple to the predict() function instead of a Numpy array or a Dict. "
                "You are probably mixing Gym API with SB3 VecEnv API: `obs, info = env.reset()` (Gym) "
                "vs `obs = vec_env.reset()` (SB3 VecEnv). "
                "See related issue https://github.com/DLR-RM/stable-baselines3/issues/1694 "
                "and documentation for more information: https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html#vecenv-api-vs-gym-api"
            )

        # obs_tensor, vectorized_env = self.obs_to_tensor(observation)
        vectorized_env = True

        with th.no_grad():
            actions = self._predict(observation, deterministic=deterministic)
        # Convert to numpy, and reshape to the original action shape
        if len(actions.shape) == 3: # Simultaneous
            actions = actions.cpu().numpy() # .reshape((-1, *self.action_space.shape))
        else:  # Individual
            actions = actions.cpu().numpy().reshape((-1, *self.action_space.shape))  # type: ignore[misc]

        if isinstance(self.action_space, spaces.Box):
            if self.squash_output:
                # Rescale to proper domain when using squashing
                actions = self.unscale_action(actions)  # type: ignore[assignment, arg-type]
            else:
                # Actions could be on arbitrary scale, so clip the actions to avoid
                # out of bound error (e.g. if sampling from a Gaussian distribution)
                actions = np.clip(actions, self.action_space.low, self.action_space.high)  # type: ignore[assignment, arg-type]

        # Remove batch dimension if needed
        if not vectorized_env:
            assert isinstance(actions, np.ndarray)
            actions = actions.squeeze(axis=0)

        return actions, state  # type: ignore[return-value]

    def scale_action(self, action: np.ndarray) -> np.ndarray:
        """
        Rescale the action from [low, high] to [-1, 1]
        (no need for symmetric action space)

        :param action: Action to scale
        :return: Scaled action
        """
        assert isinstance(
            self.action_space, spaces.Box
        ), f"Trying to scale an action using an action space that is not a Box(): {self.action_space}"
        low, high = self.action_space.low, self.action_space.high
        return 2.0 * ((action - low) / (high - low)) - 1.0

    def unscale_action(self, scaled_action: np.ndarray) -> np.ndarray:
        """
        Rescale the action from [-1, 1] to [low, high]
        (no need for symmetric action space)

        :param scaled_action: Action to un-scale
        """
        assert isinstance(
            self.action_space, spaces.Box
        ), f"Trying to unscale an action using an action space that is not a Box(): {self.action_space}"
        low, high = self.action_space.low, self.action_space.high
        return low + (0.5 * (scaled_action + 1.0) * (high - low))



class ActorCriticPolicy(BasePolicy):
    """
    Policy class for actor-critic algorithms (has both policy and value prediction).
    Used by A2C, PPO and the likes.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy and value networks.
    :param activation_fn: Activation function
    :param ortho_init: Whether to use or not orthogonal initialization
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,) when using gSDE
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this allows to ensure boundaries when using gSDE.
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param share_features_extractor: If True, the features extractor is shared between the policy and value networks.
    :param normalize_images: Whether to normalize images or not,
         dividing by 255.0 (True by default)
    :param optimizer_class: The optimizer to use,
        ``th.optim.Adam`` by default
    :param optimizer_kwargs: Additional keyword arguments,
        excluding the learning rate, to pass to the optimizer
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        share_features_extractor: bool = True,  # new param compared to 1.1.0
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            # Small values to avoid NaN in Adam optimizer
            if optimizer_class == th.optim.Adam:
                optimizer_kwargs["eps"] = 1e-5

        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=squash_output,
            normalize_images=normalize_images,
        )

        if isinstance(net_arch, list) and len(net_arch) > 0 and isinstance(net_arch[0], dict):
            warnings.warn(
                (
                    "As shared layers in the mlp_extractor are removed since SB3 v1.8.0, "
                    "you should now pass directly a dictionary and not a list "
                    "(net_arch=dict(pi=..., vf=...) instead of net_arch=[dict(pi=..., vf=...)])"
                ),
            )
            net_arch = net_arch[0]

        # Default network architecture, from stable-baselines
        if net_arch is None:
            if features_extractor_class == NatureCNN:
                net_arch = []
            else:
                net_arch = dict(pi=[64, 64], vf=[64, 64])

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.ortho_init = ortho_init

        self.share_features_extractor = share_features_extractor
        self.features_extractor = self.make_features_extractor()
        self.features_dim = self.features_extractor.features_dim
        if self.share_features_extractor:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.features_extractor
        else:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.make_features_extractor()

        self.log_std_init = log_std_init
        dist_kwargs = None

        assert not (squash_output and not use_sde), "squash_output=True is only available when using gSDE (use_sde=True)"
        # Keyword arguments for gSDE distribution
        if use_sde:
            dist_kwargs = {
                "full_std": full_std,
                "squash_output": squash_output,
                "use_expln": use_expln,
                "learn_features": False,
            }

        self.use_sde = use_sde
        self.dist_kwargs = dist_kwargs

        # Action distribution
        self.action_dist = make_proba_distribution(action_space, use_sde=use_sde, dist_kwargs=dist_kwargs)

        self._build(lr_schedule)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()

        default_none_kwargs = self.dist_kwargs or collections.defaultdict(lambda: None)  # type: ignore[arg-type, return-value]

        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                use_sde=self.use_sde,
                log_std_init=self.log_std_init,
                squash_output=default_none_kwargs["squash_output"],
                full_std=default_none_kwargs["full_std"],
                use_expln=default_none_kwargs["use_expln"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                ortho_init=self.ortho_init,
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
            )
        )
        return data

    def reset_noise(self, n_envs: int = 1) -> None:
        """
        Sample new weights for the exploration matrix.

        :param n_envs:
        """
        assert isinstance(self.action_dist, StateDependentNoiseDistribution), "reset_noise() is only available when using gSDE"
        self.action_dist.sample_weights(self.log_std, batch_size=n_envs)

    def _build_mlp_extractor(self) -> None:
        """
        Create the policy and value networks.
        Part of the layers can be shared.
        """
        # Note: If net_arch is None and some features extractor is used,
        #       net_arch here is an empty list and mlp_extractor does not
        #       really contain any layers (acts like an identity module).
        self.mlp_extractor = MlpExtractor(
            self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        """
        Create the networks and the optimizer.

        :param lr_schedule: Learning rate schedule
            lr_schedule(1) is the initial learning rate
        """
        self._build_mlp_extractor()

        latent_dim_pi = self.mlp_extractor.latent_dim_pi

        if isinstance(self.action_dist, DiagGaussianDistribution):
            self.action_net, self.log_std = self.action_dist.proba_distribution_net(
                latent_dim=latent_dim_pi, log_std_init=self.log_std_init
            )
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            self.action_net, self.log_std = self.action_dist.proba_distribution_net(
                latent_dim=latent_dim_pi, latent_sde_dim=latent_dim_pi, log_std_init=self.log_std_init
            )
        elif isinstance(self.action_dist, (CategoricalDistribution, MultiCategoricalDistribution, BernoulliDistribution)):
            self.action_net = self.action_dist.proba_distribution_net(latent_dim=latent_dim_pi)
        else:
            raise NotImplementedError(f"Unsupported distribution '{self.action_dist}'.")

        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        # Init weights: use orthogonal initialization
        # with small initial weight for the output
        if self.ortho_init:
            # TODO: check for features_extractor
            # Values from stable-baselines.
            # features_extractor/mlp values are
            # originally from openai/baselines (default gains/init_scales).
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,
                self.value_net: 1,
            }
            if not self.share_features_extractor:
                # Note(antonin): this is to keep SB3 results
                # consistent, see GH#1148
                del module_gains[self.features_extractor]
                module_gains[self.pi_features_extractor] = np.sqrt(2)
                module_gains[self.vf_features_extractor] = np.sqrt(2)

            for module, gain in module_gains.items():
                module.apply(partial(self.init_weights, gain=gain))

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)  # type: ignore[call-arg]

    def forward(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Forward pass in all the networks (actor and critic)

        :param obs: Observation
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, value and log probability of the action
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        # Evaluate the values for the given observations
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))  # type: ignore[misc]
        return actions, values, log_prob

    def extract_features(  # type: ignore[override]
        self, obs: PyTorchObs, features_extractor: Optional[BaseFeaturesExtractor] = None
    ) -> Union[th.Tensor, Tuple[th.Tensor, th.Tensor]]:
        """
        Preprocess the observation if needed and extract features.

        :param obs: Observation
        :param features_extractor: The features extractor to use. If None, then ``self.features_extractor`` is used.
        :return: The extracted features. If features extractor is not shared, returns a tuple with the
            features for the actor and the features for the critic.
        """
        if self.share_features_extractor:
            return super().extract_features(obs, self.features_extractor if features_extractor is None else features_extractor)
        else:
            if features_extractor is not None:
                warnings.warn(
                    "Provided features_extractor will be ignored because the features extractor is not shared.",
                    UserWarning,
                )

            pi_features = super().extract_features(obs, self.pi_features_extractor)
            vf_features = super().extract_features(obs, self.vf_features_extractor)
            return pi_features, vf_features

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> Distribution:
        """
        Retrieve action distribution given the latent codes.

        :param latent_pi: Latent code for the actor
        :return: Action distribution
        """
        mean_actions = self.action_net(latent_pi)

        if isinstance(self.action_dist, DiagGaussianDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std)
        elif isinstance(self.action_dist, CategoricalDistribution):
            # Here mean_actions are the logits before the softmax
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            # Here mean_actions are the flattened logits
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, BernoulliDistribution):
            # Here mean_actions are the logits (before rounding to get the binary actions)
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std, latent_pi)
        else:
            raise ValueError("Invalid action distribution")

    def _predict(self, observation: PyTorchObs, deterministic: bool = False) -> th.Tensor:
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy
        """
        return self.get_distribution(observation).get_actions(deterministic=deterministic)

    def evaluate_actions(self, obs: PyTorchObs, actions: th.Tensor) -> Tuple[th.Tensor, th.Tensor, Optional[th.Tensor]]:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation
        :param actions: Actions
        :return: estimated value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        entropy = distribution.entropy()
        return values, log_prob, entropy

    def get_distribution(self, obs: PyTorchObs) -> Distribution:
        """
        Get the current policy distribution given the observations.

        :param obs:
        :return: the action distribution.
        """
        features = super().extract_features(obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self._get_action_dist_from_latent(latent_pi)

    def predict_values(self, obs: PyTorchObs) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation
        :return: the estimated values.
        """
        features = super().extract_features(obs, self.vf_features_extractor)
        latent_vf = self.mlp_extractor.forward_critic(features)
        return self.value_net(latent_vf)


class ActorCriticPolicyGNN(BasePolicy):
    """
    Custom ActorCriticPolicy that uses user-defined GNN models for actor and critic.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        graph_mode: str,
        num_heads: int,
        num_layers: int,
        layer_data: Dict[str, int],
        temperature: float,
        critic_mode: str,
        model_path: str,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = None,  # Not needed
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,  # Not needed
        share_features_extractor: bool = True,  # Not needed
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        simultaneous: bool = False,  # Whether to use simultaneous or individual GNNs
    ):
        super().__init__(
            observation_space,
            action_space,
            None,  # No features extractor
            None,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=squash_output,
            normalize_images=normalize_images,
        )

        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            if optimizer_class == th.optim.Adam:
                optimizer_kwargs["eps"] = 1e-5

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.ortho_init = ortho_init

        self.log_std_init = log_std_init
        dist_kwargs = None

        assert not (
            squash_output and not use_sde
        ), "squash_output=True is only available when using gSDE (use_sde=True)"
        # Keyword arguments for gSDE distribution
        if use_sde:
            dist_kwargs = {
                "full_std": full_std,
                "squash_output": squash_output,
                "use_expln": use_expln,
                "learn_features": False,
            }

        self.use_sde = use_sde
        self.dist_kwargs = dist_kwargs

        # Action distribution
        self.action_dist = make_proba_distribution(
            action_space, use_sde=use_sde, dist_kwargs=dist_kwargs
        )

        self.graph_mode = graph_mode
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.layer_data = layer_data
        self.temperature = temperature
        self.critic_mode = critic_mode
        self.model_path = model_path
        self.simultaneous = simultaneous
        # Change the param here for model initialization
        if self.simultaneous:
            self.actor = HetGatSolverSimultaneous(self.graph_mode, self.num_heads, self.num_layers, layer_data)
        else:
            self.actor = HetGatSolverIndividual(self.graph_mode, self.num_heads, self.num_layers, layer_data)
        # self.critic = GraphSchedulerCritic(num_heads=self.num_heads, num_layers=self.num_layers, graph=self.critic_mode)
        self.critic = GraphStateValueCritic(num_heads=self.num_heads, num_layers=self.num_layers, task_assignment_node=True, model_type=self.graph_mode)
        # model_file_name = os.path.join(os.path.dirname(os.getcwd()), self.model_path)
        # print(os.path.exists(self.model_path))
        if os.path.exists(self.model_path):
            checkpoint = th.load(self.model_path)
            # print(checkpoint)
            self.actor.load_state_dict(checkpoint)
            print("Loaded BC checkpoint!")
        else:
            raise "Model Path non exist!"
        # Ensure models are on the correct device
        self.actor.to(self.device)
        self.critic.to(self.device)

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()

        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                use_sde=self.use_sde,
                log_std_init=self.log_std_init,
                lr_schedule=self._dummy_schedule,  # Dummy lr schedule for loading
                ortho_init=self.ortho_init,
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                # Add your custom models to constructor parameters if needed
            )
        )
        return data

    def split_batched_observation(self, obs, if_eval=False):
        """
        Splits a batched observation dictionary into a list of individual observation dictionaries.

        :param obs: Batched observation dictionary
        :return: List of individual observation dictionaries
        """
        # Number of environments in the batch
        batch_size = obs['agent'].shape[0]

        # Initialize a list to store individual observations
        individual_observations = []

        for i in range(batch_size):
            # Create a new observation dictionary for each environment
            single_obs = {}

            # Process tensor and array fields
            for key, value in obs.items():
                if isinstance(value, th.Tensor) or isinstance(value, np.ndarray):
                    single_obs[key] = value[i]  # Take the i-th entry along the batch dimension
                elif isinstance(value, EdgeInstance):
                    # Split EdgeInstance attributes as well
                    if key == 'assigned' or key == 'task_to_task_select':
                        single_obs[key] = EdgeInstance(
                            # source_nodes=value.source_nodes[i] if value.source_nodes.size != 0 else value.source_nodes,
                            # target_nodes=value.target_nodes[i] if value.target_nodes.size != 0 else value.target_nodes,
                            source_nodes=np.array(value.source_nodes[i]),
                            target_nodes=np.array(value.target_nodes[i]),
                            edge_features=value.edge_features[i] if value.edge_features is not None else None
                        )
                    else:
                        single_obs[key] = EdgeInstance(
                            # source_nodes=value.source_nodes[i] if value.source_nodes.size != 0 else value.source_nodes,
                            # target_nodes=value.target_nodes[i] if value.target_nodes.size != 0 else value.target_nodes,
                            source_nodes=value.source_nodes[i] ,
                            target_nodes=value.target_nodes[i] ,
                            edge_features=value.edge_features[i] if value.edge_features is not None else None
                        )
                else:
                    raise TypeError(f"Unsupported observation type for key '{key}': {type(value)}")

            individual_observations.append(single_obs)

        return individual_observations

    def forward(
        self, obs: th.Tensor, deterministic: bool = False
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Forward pass through the actor and critic models.

        :param obs: Observation tensor
        :param deterministic: Whether to use deterministic actions
        :return: action, value, log_prob
        """
        # Get action probabilities and actions from the actor
        # actions, log_prob, entropy, _ = self.actor.get_action_and_memory(obs)
        # values = self.critic(obs)
        individual_obs = self.split_batched_observation(obs)

        # Lists to store results for each environment
        actions_list = []
        values_list = []
        log_probs_list = []

        # Process each environment's observation individually
        for single_obs in individual_obs:
            # Pass each individual observation through the policy
            action, log_prob, _, _ = self.actor.get_action_and_memory(single_obs)
            value = self.critic(single_obs)
            if self.simultaneous:
                schedule = [th.tensor(a) for a in action]
                actions_list.append(th.stack(schedule))
                log_prob = log_prob[0] + log_prob[1]
                log_probs_list.append(log_prob.sum())
                # for lp in log_prob:
                #     log_probs_list.append(th.tensor(lp))
            else:
                # Store results
                actions_list.append(th.tensor(action))
                log_probs_list.append(log_prob)

            values_list.append(value)

        # Stack results to get a batch dimension again
        actions = th.stack(actions_list)
        log_probs = th.stack(log_probs_list)
        values = th.stack(values_list)

        return actions, values, log_probs

    def _get_action_dist_from_logits(self, logits: th.Tensor) -> Distribution:
        """
        Create the action distribution from logits.

        :param logits: Action logits from the actor
        :return: Action distribution
        """
        if isinstance(self.action_dist, Distribution):
            # For discrete actions, logits can be used directly
            return self.action_dist.proba_distribution(action_logits=logits)
        else:
            # For continuous actions, handle accordingly
            # Assuming logits are mean actions
            return self.action_dist.proba_distribution(mean_actions=logits)

    def evaluate_actions(
        self, obs: th.Tensor, actions: th.Tensor
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Evaluate actions for given observations.

        :param obs: Observation tensor
        :param actions: Actions to evaluate
        :return: values, log_prob, entropy
        """

        # Get action logits from the actor
        # sep_obs = separate_stacked_observation(obs)
        obs = unwrap_observation(obs)
        individual_obs = self.split_batched_observation(obs, if_eval=True)

        # Lists to store results for each environment
        actions_list = []
        values_list = []
        log_probs_list = []
        entropy_list = []

        # Process each environment's observation individually
        for i, single_obs in enumerate(individual_obs):
            # Pass each individual observation through the policy
            a, log_prob, entropy, _ = self.actor.replay_baseline(single_obs, actions[i].int().tolist())
            value = self.critic(single_obs)
            if self.simultaneous:
                log_prob = log_prob[0] + log_prob[1]
                entropy = entropy[0] + entropy[1]
            log_probs_list.append(log_prob.sum())
            entropy_list.append(entropy.sum())
            values_list.append(value)

        # Stack results to get a batch dimension again
        entropys = th.stack(entropy_list)
        log_probs = th.stack(log_probs_list)
        values = th.stack(values_list)

        # actions, log_prob, entropy, _ = self.actor.get_action_and_memory(obs)
        # distribution = self._get_action_dist_from_logits(action_logits)
        # log_prob = distribution.log_prob(actions)
        # entropy = distribution.entropy()

        # Get value estimates from the critic
        # values = self.critic(obs)

        return values, log_probs, entropys

    def _predict(self, obs: th.Tensor, deterministic: bool = False) -> th.Tensor:
        """
        Predict actions for given observations.

        :param obs: Observation tensor
        :param deterministic: Whether to use deterministic actions
        :return: Predicted actions
        """

        # Get action logits from the actor
        obs = unwrap_observation_predict(obs)

        individual_obs = self.split_batched_observation(obs)

        # Lists to store results for each environment
        actions_list = []

        # Process each environment's observation individually
        for single_obs in individual_obs:
            # Pass each individual observation through the policy
            action, _, _, _ = self.actor.get_action_and_memory(single_obs)
            # value = self.critic(single_obs, action)

            # Store results
            actions_list.append(th.tensor(action))

        # Stack results to get a batch dimension again
        actions = th.stack(actions_list)

        return actions

    def predict_values(self, obs: th.Tensor) -> th.Tensor:
        """
        Predict value estimates for given observations.

        :param obs: Observation tensor
        :return: Value estimates
        """
        # values = self.critic(obs)
        # return values
        obs = unwrap_observation_predict(obs)
        individual_obs = self.split_batched_observation(obs)

        values_list = []
        for single_obs in individual_obs:
            value = self.critic(single_obs)
            values_list.append(value)

        values = th.stack(values_list)

        return values

    def obs_to_tensor(self, obs: Union[np.ndarray, Dict[str, np.ndarray]]) -> th.Tensor:
        """
        Convert observations to torch tensors.

        :param obs: Observations
        :return: Torch tensor of observations
        """
        vectorized_env = is_vectorized_observation(
            obs, self.observation_space
        )
        obs = obs_as_tensor(obs, self.device)
        return obs

    def reset_noise(self, n_envs: int = 1) -> None:
        """
        Reset noise for exploration if using state-dependent exploration.

        :param n_envs: Number of environments
        """
        pass

    def get_distribution(self, obs: th.Tensor) -> Distribution:
        """
        Get the action distribution given observations.

        :param obs: Observation tensor
        :return: Action distribution
        """
        obs = self.obs_to_tensor(obs)
        action_logits = self.actor(obs)
        distribution = self._get_action_dist_from_logits(action_logits)
        return distribution