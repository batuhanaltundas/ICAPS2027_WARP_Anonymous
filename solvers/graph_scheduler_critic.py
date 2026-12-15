import torch
import torch.nn as nn
from models.graph_scheduler import get_graph

class GraphStateValueCritic(nn.Module):
    def __init__(self, num_heads=1, num_layers=4, task_assignment_node=True, model_type='hetnet', device=None):
        super(GraphStateValueCritic, self).__init__()
        self.graph_model = get_graph(
            model_type,
            num_heads,
            num_layers,
            outputs=['value'],  # use value_select node
            task_assignment_node=task_assignment_node,
            device=device
        )
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Readout head: take the [1, d] embedding of value_select node and output scalar
        # self.readout = nn.Sequential(
        #     nn.Linear(self.graph_model.model.out_dim['value_select'], 64),
        #     nn.ReLU(),
        #     nn.Linear(64, 1)  # output V(s)
        # )

    def forward(self, observation):
        """
        Args:
            observation (dict): environment observation for current state
        Returns:
            torch.Tensor: scalar value estimate [1]
        """
        # get value_select node representation
        node_embedding = self.graph_model(observation, mode='value', node_name='value_select')  # [1, 1]
        # node_embedding = self.graph_model(observation, mode='q_value')  # [1, 1]
        # value = self.readout(node_embedding.squeeze(0))  # output scalar
        value = node_embedding.squeeze()
        return value
