"""
author: Anonymous
"""

import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

import numpy as np
import torch
import torch.nn as nn

from scheduling.environment import SchedulingEnvironment
from scheduling.agent import Agent
from scheduling.task import Task

class EarliestDeadlineFirstAgent():
    def __init__(self):
        self.name = "EDF"
        
    def set_environment(self, environment, rerun=False):
        pass
    
    def get_action(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Action
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        deadlines = observation['task'][:, 1]
        deadlines = deadlines[unassigned_tasks]
        task_assignment_id = np.argmin(deadlines)
        
        task_id = unassigned_tasks[task_assignment_id]
                
        return (task_id, agent_id), None, None, None
        
    def get_agent(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Agent
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        return agent_id, None, None, None
        
    def get_agent_probs(self, observation, greedy=False, adaptive_temperature=False):
        """Get agent probabilities
        Args:
            x (dict): Input data Observation
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of agent ID, agent probabilities, agent log probabilities
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        agent_probs = np.zeros(len(agent_times))
        agent_probs[agent_id] = 1.0
        log_probs = np.log(agent_probs + 1e-8)
        return agent_id, torch.tensor([agent_probs]), log_probs
        
    def get_task_probs(self, observation, agent_id, greedy=True):
        """Get task probabilities
        Args:
            x (dict): Input data Observation
            agent_id (int): Agent ID
            greedy (bool): Greedy action
        Returns:
            tuple: Tuple of task ID, task probabilities, task log probabilities
        """
        # EdgeInstance: agent_to_task_assignments with source_nodes, target_nodes, edge_features
        agent_to_task_assignments = observation['agent_to_task_assignment']
        # indices of the source nodes that are equal to agent id
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        # the target nodes of the tasks that are assigned to the agent
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        
        deadlines = observation['task'][:, 1]
        deadlines = deadlines[unassigned_tasks]
        task_assignment_id = np.argmin(deadlines)
                
        task_id = unassigned_tasks[task_assignment_id]
        task_probs = np.zeros(len(unassigned_tasks))
        task_probs[task_assignment_id] = 1.0
        log_probs = np.log(task_probs + 1e-8)
        return task_id, torch.tensor([task_probs]), log_probs
        
class EarliestStartTimeFirstAgent():
    def __init__(self):
        self.name = "EDF"
        
    def set_environment(self, environment, rerun=False):
        pass
    
    def get_action(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Action
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        start_times = observation['task'][:, 0]
        start_times = start_times[unassigned_tasks]
        task_assignment_id = np.argmin(start_times)
        
        task_id = unassigned_tasks[task_assignment_id]
        
        return (task_id, agent_id), None, None, None
        
    def get_agent(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Agent
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        return agent_id, None, None, None
        
    def get_agent_probs(self, observation, greedy=False, adaptive_temperature=False):
        """Get agent probabilities
        Args:
            x (dict): Input data Observation
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of agent ID, agent probabilities, agent log probabilities
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        agent_probs = np.zeros(len(agent_times))
        agent_probs[agent_id] = 1.0
        log_probs = np.log(agent_probs + 1e-8)
        return agent_id, torch.tensor([agent_probs]), log_probs
        
    def get_task_probs(self, observation, agent_id, greedy=True):
        """Get task probabilities
        Args:
            x (dict): Input data Observation
            agent_id (int): Agent ID
            greedy (bool): Greedy action
        Returns:
            tuple: Tuple of task ID, task probabilities, task log probabilities
        """
        # EdgeInstance: agent_to_task_assignments with source_nodes, target_nodes, edge_features
        agent_to_task_assignments = observation['agent_to_task_assignment']
        # indices of the source nodes that are equal to agent id
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        # the target nodes of the tasks that are assigned to the agent
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        deadlines = observation['task'][:, 1]
        deadlines = deadlines[unassigned_tasks]
        task_assignment_id = np.argmin(deadlines)
                
        task_id = unassigned_tasks[task_assignment_id]
        task_probs = np.zeros(len(unassigned_tasks))
        task_probs[task_assignment_id] = 1.0
        log_probs = np.log(task_probs + 1e-8)
        return task_id, torch.tensor([task_probs]), log_probs
        
class ShortestProcessingTimeAgent():
    def __init__(self):
        self.name = "SPT_Agent"

    def set_environment(self, environment, rerun=False):
        pass
    
    def get_action(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Action
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        agent_to_task_assignments = observation['agent_to_task_assignment']
        # indices of the source nodes that are equal to agent id
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        # the target nodes of the tasks that are assigned to the agent
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        task_assignment_indices = tasks[unassigned_tasks]
        completion_times = agent_to_task_assignments.edge_features[task_assignment_indices][:, 0] + observation['task_assignment'][task_assignment_indices][:, 0]
        task_assignment_id = np.argmin(completion_times)
        task_id = unassigned_tasks[task_assignment_id]
        
        return (task_id, agent_id), None, None, None
        
    def get_agent(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Agent
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        return agent_id, None, None, None
        
    def get_agent_probs(self, observation, greedy=False, adaptive_temperature=False):
        """Get agent probabilities
        Args:
            x (dict): Input data Observation
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of agent ID, agent probabilities, agent log probabilities
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        agent_probs = np.zeros(len(agent_times))
        agent_probs[agent_id] = 1.0
        log_probs = np.log(agent_probs + 1e-8)
        return agent_id, torch.tensor([agent_probs]), log_probs
        
    def get_task_probs(self, observation, agent_id, greedy=True):
        """Get task probabilities
        Args:
            x (dict): Input data Observation
            agent_id (int): Agent ID
            greedy (bool): Greedy action
        Returns:
            tuple: Tuple of task ID, task probabilities, task log probabilities
        """
        # EdgeInstance: agent_to_task_assignments with source_nodes, target_nodes, edge_features
        agent_to_task_assignments = observation['agent_to_task_assignment']
        # indices of the source nodes that are equal to agent id
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        # the target nodes of the tasks that are assigned to the agent
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        task_assignment_indices = tasks[unassigned_tasks]
        times = agent_to_task_assignments.edge_features[task_assignment_indices] + observation['task_assignment'][task_assignment_indices]
        task_assignment_id = np.argmin(times)        
        
        task_id = unassigned_tasks[task_assignment_id]
        task_probs = np.zeros(len(unassigned_tasks))
        task_probs[task_assignment_id] = 1.0
        log_probs = np.log(task_probs + 1e-8)
        return task_id, torch.tensor([task_probs]), log_probs

class ImprovedEarliestDeadlineFirstAgent():
    def __init__(self):
        self.name = "Improved EDF"
        
    def set_environment(self, environment, rerun=False):
        pass
        
    def get_action(self, observation, greedy = True):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Action
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        prerequisite_tasks = observation['wait_time'].source_nodes
        dependent_tasks = observation['wait_time'].target_nodes
        # remove the dependent tasks from the unassigned tasks if the prerequisite is in the unassigned tasks
        feasible_tasks = [task for task in unassigned_tasks if task not in dependent_tasks or prerequisite_tasks[np.where(dependent_tasks == task)[0][0]] not in unassigned_tasks]
        
        deadlines = observation['task'][:, 1]
        times = deadlines[feasible_tasks]
        if len(times) == 0:
            task_assignment_id = 0
            task_id = unassigned_tasks[0] # in case there are no feasible tasks, assign the first unassigned task since all will be infeasible
        else:
            task_assignment_id = np.argmin(times)
            task_id = feasible_tasks[task_assignment_id]
            
        return (task_id, agent_id), None, None, None
    
    def get_agent_probs(self, observation, greedy=True, adaptive_temperature=False):
        """Get agent probabilities
        Args:
            x (dict): Input data Observation
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of agent ID, agent probabilities, agent log probabilities
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        agent_probs = np.zeros(len(agent_times))
        agent_probs[agent_id] = 1.0
        log_probs = np.log(agent_probs + 1e-8)
        return agent_id, torch.tensor([agent_probs]), log_probs
    
    def get_task_probs(self, observation, agent_id, greedy=True, adaptive_temperature=False):
        """Get task probabilities
        Args:
            x (dict): Input data Observation
            agent_id (int): Agent ID
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of task ID, task probabilities, task log probabilities
        """
        agent_to_task_assignments = observation['agent_to_task_assignment']
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        prerequisite_tasks = observation['wait_time'].source_nodes
        dependent_tasks = observation['wait_time'].target_nodes
        # remove the dependent tasks from the unassigned tasks if the prerequisite is in the unassigned tasks
        feasible_tasks = [task for task in unassigned_tasks if task not in dependent_tasks or prerequisite_tasks[np.where(dependent_tasks == task)[0][0]] not in unassigned_tasks]
        
        deadlines = observation['task'][:, 1]
        times = deadlines[feasible_tasks]
        if len(times) == 0:
            task_assignment_id = 0
            task_id = unassigned_tasks[0] # in case there are no feasible tasks, assign the first unassigned task since all will be infeasible
        else:
            task_assignment_id = np.argmin(times)
            task_id = feasible_tasks[task_assignment_id]
                    
        task_probs = np.zeros(len(unassigned_tasks))
        t2ta_id = np.where(unassigned_tasks == task_id)[0][0]
        task_probs[t2ta_id] = 1.0
        log_probs = np.log(task_probs + 1e-8)
        return task_id, torch.tensor([task_probs]), log_probs

class ImprovedShortestProcessingTimeAgent():
    def __init__(self):
        self.name = "Improved SPT"
        
    def set_environment(self, environment, rerun=False):
        pass
        
    def get_action(self, observation, greedy = True):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Action
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        # EdgeInstance: agent_to_task_assignments with source_nodes, target_nodes, edge_features
        agent_to_task_assignments = observation['agent_to_task_assignment']
        # indices of the source nodes that are equal to agent id
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        # the target nodes of the tasks that are assigned to the agent
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        prerequisite_tasks = observation['wait_time'].source_nodes
        dependent_tasks = observation['wait_time'].target_nodes
        # remove the dependent tasks from the unassigned tasks if the prerequisite is in the unassigned tasks
        feasible_tasks = [task for task in unassigned_tasks if task not in dependent_tasks or prerequisite_tasks[np.where(dependent_tasks == task)[0][0]] not in unassigned_tasks]
        
        task_assignment_indices = tasks[feasible_tasks]
        times = agent_to_task_assignments.edge_features[task_assignment_indices] + observation['task_assignment'][task_assignment_indices]
        
        if len(times) == 0:
            task_assignment_id = 0
            task_id = unassigned_tasks[0] # in case there are no feasible tasks, assign the first unassigned task since all will be infeasible
        else:
            task_assignment_id = np.argmin(times)
            task_id = feasible_tasks[task_assignment_id]
        
        num_agents = len(observation['agent'])
        num_tasks = len(observation['task'])
        durations = observation['task_assignment'][[a_i * num_tasks + task_id for a_i in range(num_agents)], 0]
        agent_id = np.argmin(durations)
        return (task_id, agent_id), None, None, None
    
    def get_agent_probs(self, observation, greedy=True, adaptive_temperature=False):
        """Get agent probabilities
        Args:
            x (dict): Input data Observation
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of agent ID, agent probabilities, agent log probabilities
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        agent_probs = np.zeros(len(agent_times))
        agent_probs[agent_id] = 1.0
        log_probs = np.log(agent_probs + 1e-8)
        return agent_id, torch.tensor([agent_probs]), log_probs
    
    def get_task_probs(self, observation, agent_id, greedy=True, adaptive_temperature=False):
        """Get task probabilities
        Args:
            x (dict): Input data Observation
            agent_id (int): Agent ID
            greedy (bool): Greedy action
            adaptive_temperature (bool): Adaptive temperature
        Returns:
            tuple: Tuple of task ID, task probabilities, task log probabilities
        """
        agent_to_task_assignments = observation['agent_to_task_assignment']
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        prerequisite_tasks = observation['wait_time'].source_nodes
        dependent_tasks = observation['wait_time'].target_nodes
        # remove the dependent tasks from the unassigned tasks if the prerequisite is in the unassigned tasks
        feasible_tasks = [task for task in unassigned_tasks if task not in dependent_tasks or prerequisite_tasks[np.where(dependent_tasks == task)[0][0]] not in unassigned_tasks]
        
        task_assignment_indices = tasks[feasible_tasks]
        times = agent_to_task_assignments.edge_features[task_assignment_indices] + observation['task_assignment'][task_assignment_indices]
        task_assignment_id = np.argmin(times)
        
        task_id = feasible_tasks[task_assignment_id]
        
        task_probs = np.zeros(len(unassigned_tasks))
        t2ta_id = np.where(unassigned_tasks == task_id)[0][0]
        task_probs[t2ta_id] = 1.0
        log_probs = np.log(task_probs + 1e-8)
        return task_id, torch.tensor([task_probs]), log_probs


class EarliestDeadlineFirstAgentScheduler():
    def __init__(self):
        # super().init()
        self.name = "EDF_Agent"

    def forward(self, observation, memory=False):
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        probability = np.zeros(len(agent_times))
        probability[agent_id] = 1.0
        return torch.tensor(probability), None, None, None
        # return agent_id, None, None, None

    def replay(self, g, nf, ef, mode):
        return None