"""
author: Anonymous
"""
import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import torch
import numpy as np

from scheduling.environment import SchedulingEnvironment
from models.differentiable_rule_list import DifferentiableRuleListNode
from utils.utils import set_seed

import unittest
class TestDDTScheduler(unittest.TestCase):
    def setUp(self):
        self.env = SchedulingEnvironment("test/sample_problem_5_10_example.json", mode='euclidean')
        
        pass
        
    def test_pairwise_agents(self):
        
        unit_selected = 4
        task_selected = 8
        dependent_action = {
            'agent': unit_selected,
            'task': task_selected
        }
        
        scheduler = DifferentiableRuleListNode(input_dim=4, mode='agent')
        observation = self.env.reset()[0]
        pairwise = scheduler._get_agent_pairwise_features(observation)
        self.assertEqual(pairwise.shape, torch.Size([1, 5, 4, 4]))
        
    def test_pairwise_tasks(self):
        
        unit_selected = 4
        task_selected = 8
        dependent_action = {
            'agent': unit_selected,
            'task': task_selected
        }
        
        scheduler = DifferentiableRuleListNode(input_dim=8, mode='task')
        observation = self.env.reset()[0]
        pairwise = scheduler._get_task_pairwise_features(observation, unit_selected)
        self.assertEqual(pairwise.shape, torch.Size([1, 10, 9, 8]))
    
    def test_forward_gnn(self):
        set_seed(10)
        unit_selected = 4
        task_selected = 8
        dependent_action = {
            'agent': unit_selected,
            'task': task_selected
        }
        
        scheduler = {
            'agent': DifferentiableRuleListNode(input_dim=4, mode='agent'),
            'task': DifferentiableRuleListNode(input_dim=8, mode='task')
        }
        
        
        observation = self.env.reset()[0]
        output = scheduler['agent'].forward(observation)
        self.assertEqual(output.shape, torch.Size([1, 5, 4, 1]))
        
        output = scheduler['task'].forward(observation, unit_selected)
        self.assertEqual(output.shape, torch.Size([1, 10, 9, 1]))
        # get actual
        # actual = torch.Tensor(np.expand_dims(np.array([[1, 0], [0, 1]]), axis=0).repeat(9, axis=0))
        
        # loss = torch.nn.functional.mse_loss(output, actual)
        # self.assertAlmostEqual(loss.item(), 0.40128496289253235)
    
    def test_forward_all(self):
        set_seed(10)
        scheduler = {
            'agent': DifferentiableRuleListNode(input_dim=4, mode='agent'),
            'task': DifferentiableRuleListNode(input_dim=8, mode='task')
        }
        
        observation = self.env.reset()[0]
        output = scheduler['agent'](observation)
        self.assertEqual(output.shape, torch.Size([1, 5, 4, 1]))
        num_agents = observation['agent'].shape[0]
        
        set_seed(10)
        unit_selected = 4
        adjacents = [num_agents * unit_selected + i for i in range(num_agents-1)]
        # task_selected = 8
        dependent_action = {
            'agent': unit_selected,
            # 'task': task_selected
        }
        output = scheduler['task'](observation, unit_selected)
        self.assertEqual(output.shape, torch.Size([1, 10, 9, 1]))
        # get actual
        actual = torch.zeros_like(output)
        actual[0, unit_selected, :, :] = 1
        
        loss = torch.nn.functional.mse_loss(output, actual)
        self.assertAlmostEqual(loss.item(), 0.2789754569530487)
        
    
if __name__ == '__main__':
    unittest.main(argv=[''], exit=False)
    
                    
        