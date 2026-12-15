from typing import Any, Dict, List, Optional, Type, Union, Tuple

import gym
import torch as th
from torch import nn

from stable_baselines3.common.policies import BasePolicy, BaseModel
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    NatureCNN,
    create_mlp,
    get_actor_critic_arch,
)
from stable_baselines3.common.type_aliases import Schedule

from solvers.hetgat_solver_individual import HetGatSolverIndividual, HetGatSolverIndividualTaskFirst
from models.graph_scheduler import GraphSchedulerCritic

from solvers.rule_based import EarliestDeadlineFirstAgent
from solvers.rule_based import ImprovedEarliestDeadlineFirstAgent
from solvers.milp_solver import MILP_Solver




class TD3Policy(BasePolicy):
    """
    Policy class (with both actor and critic) for TD3.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy and value networks.
    :param activation_fn: Activation function
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param normalize_images: Whether to normalize images or not,
         dividing by 255.0 (True by default)
    :param optimizer_class: The optimizer to use,
        ``th.optim.Adam`` by default
    :param optimizer_kwargs: Additional keyword arguments,
        excluding the learning rate, to pass to the optimizer
    :param n_critics: Number of critic networks to create.
    :param share_features_extractor: Whether to share or not the features extractor
        between the actor and the critic (this saves computation time)
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Schedule,
        graph_mode: str,
        num_heads: int,
        num_layers: int,
        layer_data: Dict[str, int],
        temperature: float,
        critic_mode: str,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = True,
    ):
        super(TD3Policy, self).__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=True,
        )

        self.graph_mode = graph_mode
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.layer_data = layer_data
        self.temperature = temperature
        self.critic_mode = critic_mode

        # Default network architecture, from the original paper
        if net_arch is None:
            if features_extractor_class == NatureCNN:
                net_arch = []
            else:
                net_arch = [400, 300]

        actor_arch, critic_arch = get_actor_critic_arch(net_arch)

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.net_args = {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "net_arch": actor_arch,
            "activation_fn": self.activation_fn,
            "normalize_images": normalize_images,
        }
        # self.actor_kwargs = self.net_args.copy()
        self.actor_kwargs = {
            "graph_mode": self.graph_mode,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "layer_data": self.layer_data,
            "temperature": self.temperature,
        }
        # self.critic_kwargs = self.net_args.copy()
        # self.critic_kwargs.update(
        #     {
        #         "n_critics": n_critics,
        #         "net_arch": critic_arch,
        #         "share_features_extractor": share_features_extractor,
        #     }
        # )
        self.critic_kwargs = {
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "graph": self.critic_mode,
        }

        self.actor, self.actor_target = None, None
        self.critic, self.critic_target = None, None
        self.share_features_extractor = share_features_extractor

        self._build(lr_schedule)

    def _build(self, lr_schedule: Schedule) -> None:
        # Create actor and target
        # the features extractor should not be shared
        self.actor = self.make_actor(features_extractor=None)
        self.actor_target = self.make_actor(features_extractor=None)
        # Initialize the target to have the same weights as the actor
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.actor.optimizer = self.optimizer_class(self.actor.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

        if self.share_features_extractor:
            self.critic = self.make_critic(features_extractor=self.actor.features_extractor)
            # Critic target should not share the features extactor with critic
            # but it can share it with the actor target as actor and critic are sharing
            # the same features_extractor too
            # NOTE: as a result the effective poliak (soft-copy) coefficient for the features extractor
            # will be 2 * tau instead of tau (updated one time with the actor, a second time with the critic)
            self.critic_target = self.make_critic(features_extractor=self.actor_target.features_extractor)
        else:
            # Create new features extractor for each network
            self.critic = self.make_critic(features_extractor=None)
            self.critic_target = self.make_critic(features_extractor=None)

        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic.optimizer = self.optimizer_class(self.critic.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()

        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.net_args["activation_fn"],
                graph_mode=self.graph_mode,
                num_heads=self.num_heads,
                num_layers=self.num_layers,
                layer_data=self.layer_data,
                temperature=self.temperature,
                critic_mode=self.critic_mode,
                n_critics=self.critic_kwargs["n_critics"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
                share_features_extractor=self.share_features_extractor,
            )
        )
        return data

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> HetGatSolverIndividual:
        # actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        # return Actor(**actor_kwargs).to(self.device)
        return HetGatSolverIndividual(
            graph_mode=self.graph_mode,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            layer_data=self.layer_data,
            temperature=self.temperature
        ).to(self.device)

    def make_critic(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> GraphSchedulerCritic:
        # critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        # return ContinuousCritic(**critic_kwargs).to(self.device)
        return GraphSchedulerCritic(
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            graph=self.critic_mode,
        ).to(self.device)

    def forward(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        return self._predict(observation, deterministic=deterministic)

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        # Note: the deterministic deterministic parameter is ignored in the case of TD3.
        #   Predictions are always deterministic.
        # return self.actor(observation)
        action, _, _, _ = self.actor.get_action_and_memory(observation, greedy=deterministic)
        return action