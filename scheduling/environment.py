"""
author: Anonymous
"""
from asyncio import tasks
import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import copy
import gymnasium as gym
import numpy as np
import math

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines

import json
from gym.spaces import Dict

from utils.utils import set_seed, list_of_tuples_to_string, string_to_list_of_tuples
from utils.edge_space import Edge, EdgeInstance

from scheduling.location import Location
from scheduling.agent import Agent
from scheduling.task import Task
from scheduling.obstacle import Obstacle

from path_planning.rrg import RRG

# from solvers.milp_solver import solve_with_MILP, test_schedule_with_tl
# from solvers.milp_solver import warmstart_MILP
from solvers.milp_solver import MILP_Solver
# from solvers.milp_solver_new_ortools_cp_mk import solve_with_MILP, warmstart_MILP, MILP_Solver
from solvers.milp_solver_scip import solve_subMILP_from_partial
from solvers.milp_solver import solve_with_MILP, warmstart_MILP

from solvers.neural_dive import select_schedule_prefix, make_neural_dive_solver

import networkx as nx


class SchedulingEnvironment(gym.Env):
    def __init__(self, config_file = 'test/sample_problem_5_10_example.json',
                 generator_config = 'config/config_5_10.json',
                 mode='dijkstra', verbose=False,
                 reward_mode="base", merged=False,
                 obstacles = None, time_limit=60):
        """Initialize the Scheduling Environment
        Args:
            config_file (str): The configuration file for the environment. If None, then the environment is generated randomly
            generator_config (str): The configuration file for the generator. Default is 'config/config_5_10.json'
            mode (str): The mode to calculate the travel distance. Default is 'euclidean' for the euclidean distance. Other options are 'manhattan' and 'dijkstra'
        """
        super().__init__()
        self.mode = mode
        self.reward_mode = reward_mode
        self.verbose = verbose
        self.save_location = config_file
        self.generator_config = generator_config
        if merged:
            return
        if config_file is None or not os.path.exists(config_file):
            with open(generator_config, 'r') as f:
                generator_config = json.load(f)
            self._generate_environment(generator_config, obstacles, time_limit=time_limit)
            if self.save_location is not None:
                self.save()
        else:
            with open(config_file, 'r') as f:
                config = json.load(f)
            self._setup_config(config)
        self._get_path_planning(config_file)
        self._generate_travel_times()
        self.wait_time_constraints = self.get_task_dependencies()

        if config_file is not None and not os.path.exists(config_file):
            self.save()
        # Observation Space
        self._setup_observation_space()
        # Action Space
        self._setup_action_space()
        self.time_step = 0
        self.num_infeasible = 0

    def get_schedule_location(self):
        return os.path.splitext(self.save_location)[0] + '_schedule.json'

    def get_schedule_info_location(self):
        return os.path.splitext(self.save_location)[0] + '_info.json'

    def _generate_environment(self, gen_config, obstacles = None, time_limit=60):
        """Generate the environment from the configuration
        Args:
            config (dict): The configuration of the environment
        """
        if self.verbose:
            print("Generating Environment...")
        feasible = False
        while not feasible:
            # print the name of the config file that gen_config is loaded from
            config = SchedulingEnvironment._generate_random_config(gen_config, obstacles)
            self._setup_config(config, obstacles)
            self._get_path_planning(self.save_location)
            self._generate_travel_times()
            feasible, schedule, info = self.solve(feasible_only=True, time_limit=time_limit) # only need it to be feasible, we can optimize it later with the reward function, and we want to avoid the time consuming MILP solving for optimization during environment generation.
        # save the schedule into a seperate file
        schedule_path = self.get_schedule_location()
        with open(schedule_path, 'w') as f:
            # write the schedule into the file
            f.write(", ".join([str(s) for s in schedule]))

        schedule_info_path = self.get_schedule_info_location()

        with open(schedule_info_path, 'w') as f:
            json.dump(info, f, indent=4)

        self.save()

    def _get_schedule_from_file(self):
        schedule_path = self.get_schedule_location()
        if not os.path.exists(schedule_path):
            return None
        with open(schedule_path, 'r') as f:
            schedule = f.read()
        # convert the schedule into a list of tuples
        steps = schedule[1:-1].split("), (")
        indexed_schedule = []
        for step in steps:
            task_id, agent_id = step.split(", ")
            indexed_schedule.append((int(task_id), int(agent_id)))
        return indexed_schedule

    def _setup_config(self, config, obstacles = None):
        """Setup the configuration of the environment
        Args:
            config (dict): The configuration of the environment
        """
        self.num_agents = config['num_agents']
        self.num_tasks = config['num_tasks']
        self.num_obstacles = config['num_obstacles']

        self.deadline = config['max_deadline']
        self.max_speed = config['max_speed']
        self.width = config['map']['width']
        self.height = config['map']['height']

        ## Durations
        self.duration = config['durations']
        self.wait_time_constraints = {
            int(task_id): wait_times for task_id, wait_times in config['wait_time'].items()
        }
        self._setup_environment_elements(config, obstacles)

    def _setup_environment_elements(self, config, obstacles=None):
        ## Tasks
        self.tasks = [
            Task(task['id'],
                 task['x'],
                 task['y'],
                 start_time = task['start_time'],
                 end_time = task['end_time'],
                 cost = task.get('cost', 1),
                 soft_deadline=task.get('soft_deadline', task['end_time']),
                 importance=task.get('importance', 1.0),
                 prereqs=len(self.wait_time_constraints[task['id']]) if task['id'] in self.wait_time_constraints else 0 
            ) for task in config['tasks']
        ]

        ## Agents
        self.agents = [
            Agent(
                agent['id'],
                agent['x'],
                agent['y'],
                speed = agent['speed'],
                map_size = (self.width, self.height),
                num_tasks = self.num_tasks,
                capacity = agent.get('capacity', 1)
            ) for agent in config['agents']
        ]

        ## Obstacles
        if obstacles is not None:
            self.obstacles = obstacles
        else:
            self.obstacles = [Obstacle(obstacle['x'], obstacle['y'], obstacle['radius']) for obstacle in config['obstacles']]

    def _setup_observation_space(self):
        # Observation Space
        self.observation_space = gym.spaces.Dict(
            {
                # Node Features
                ## Agent Node Features
                'agent': gym.spaces.Box(low = 0, high = 1,
                    shape = (self.num_agents, Agent.get_feature_size())),
                ## Task Node Features
                'task': gym.spaces.Box(low = 0, high = 1,
                    shape = (self.num_tasks, Task.get_feature_size())),
                'state': gym.spaces.Box(low = 0, high = 1, shape=(1, SchedulingEnvironment.get_state_feature_space())),
                # Edge Features
                ## Agent Task Edge Features
                'agent_to_task': Edge(
                    source_space=gym.spaces.Discrete(self.num_agents),
                    target_space=gym.spaces.Discrete(self.num_tasks),
                    edge_space=gym.spaces.Box(0, 1, shape=SchedulingEnvironment.get_agent_task_feature_space())
                ),
                # Travel from Task to Task
                'travel': Edge(
                    source_space=gym.spaces.Discrete(self.num_tasks),
                    target_space=gym.spaces.Discrete(self.num_tasks),
                    edge_space=gym.spaces.Box(0, 1, shape=SchedulingEnvironment.get_task_to_task_travel_feature_space())
                ),
                # Wait Time Edge Features (Prerequisite, Task, Wait Time Edge Features)
                'wait_time': Edge(
                    source_space=gym.spaces.Discrete(self.num_tasks),
                    target_space=gym.spaces.Discrete(self.num_tasks),
                    edge_space=gym.spaces.Box(0, 1, shape=SchedulingEnvironment.get_wait_time_feature_space())
                ),
                # Assigned
                'assigned': Edge(
                    source_space=gym.spaces.Discrete(self.num_agents),
                    target_space=gym.spaces.Discrete(self.num_tasks)
                ),
                # State
                'agent_to_state': Edge(
                    source_space=gym.spaces.Discrete(self.num_agents),
                    target_space=gym.spaces.Discrete(1)
                ),
                'task_to_state': Edge(
                    source_space=gym.spaces.Discrete(self.num_tasks),
                    target_space=gym.spaces.Discrete(1)
                ),
                # Agent Task Task Travel Time for Heterogenous Durations
                'task_assignment': gym.spaces.Box(low=0, high=1, shape=(
                    self.num_agents * self.num_tasks,
                    SchedulingEnvironment.get_task_assignment_feature_space())
                ),
                'agent_to_task_assignment': Edge(
                    source_space=gym.spaces.Discrete(self.num_agents),
                    target_space=gym.spaces.Discrete(self.num_agents * self.num_tasks),
                    edge_space=gym.spaces.Box(0, 1, shape=SchedulingEnvironment.get_agent_to_task_assignment_feature_space())
                ),
                'task_to_task_assignment': Edge(
                    source_space=gym.spaces.Discrete(self.num_tasks),
                    target_space=gym.spaces.Discrete(self.num_agents * self.num_tasks)
                ),
                'task_assignment_to_task_assignment': Edge(
                    source_space=gym.spaces.Discrete(self.num_agents * self.num_tasks),
                    target_space=gym.spaces.Discrete(self.num_agents * self.num_tasks),
                    edge_space=gym.spaces.Box(0, 1, shape=SchedulingEnvironment.get_agent_task_task_travel_time_feature_space())
                ),
                # 'shared_edge_features': Edge(
                #     source_space=gym.spaces.Discrete(self.num_agents),
                #     target_space=gym.spaces.Discrete(len(self.RRG.shared_edge_set)),
                #     edge_space=gym.spaces.Box(0, 1, shape=SchedulingEnvironment.get_shared_edge_features_space())
                #     # (start_time, duration, end_time)
                # )
                'task_to_task_select': Edge(
                    source_space=gym.spaces.Discrete(self.num_tasks),
                    target_space=gym.spaces.Discrete(self.num_tasks)
                )
            }
        )

    def _setup_action_space(self):
        self.action_space = gym.spaces.Tuple((
            gym.spaces.Discrete(self.num_tasks),
            gym.spaces.Discrete(self.num_agents)
        ))

    def _generate_travel_times(self):
        """Generate the initial travel distance for the agents and the tasks
        """
        if self.mode in ['euclidean', 'manhattan']:
            self.initial_travel_distance = {(i, j): self.agents[i].location.distance(self.tasks[j].location, mode=self.mode) for i in range(self.num_agents) for j in range(self.num_tasks)}

            self.task_travel_distance = {(i, j): self.tasks[i].location.distance(self.tasks[j].location, mode=self.mode) for i in range(self.num_tasks) for j in range(self.num_tasks)}
        elif self.mode in ['dijkstra']:
            self.initial_travel_distance = {(i, j): self.RRG.get_agent_to_task_distance(i, j) for i in range(self.num_agents) for j in range(self.num_tasks)}

            self.task_travel_distance = {(i, j): self.RRG.get_task_to_task_distance(i, j) for i in range(self.num_tasks) for j in range(i+1,self.num_tasks)}

    def load(self, filename):
        with open(filename, 'r') as f:
            config = json.load(f)
            self._setup_config(config)

    def save(self, filename = None):
        config = {
            'num_agents': self.num_agents,
            'num_tasks': self.num_tasks,
            'num_obstacles': self.num_obstacles,
            'max_speed': self.max_speed,
            'max_deadline': self.deadline,
            'map': {
                'width': self.width,
                'height': self.height
            },
            'tasks': [task.__dict__() for task in self.tasks],
            'agents': [agent.__dict__() for agent in self.agents],
            'durations': self.duration,
            'wait_time': self.wait_time_constraints,
            'obstacles': [obstacle.__dict__() for obstacle in self.obstacles]
        }
        if self.save_location is not None and filename is None:
            filename = self.save_location
        with open(filename, 'w') as f:
            json.dump(config, f, indent=4)

    def get_travel_time(self, agent_id, task_id, other_task_id = None):
        if other_task_id is None:
            if self.agents[agent_id].assigned_tasks:
                return self._get_task_task_travel_time(agent_id, self.agents[agent_id].assigned_tasks[-1].id, task_id)
            else:
                return self._get_agent_task_travel_time(agent_id, task_id)
        else:
            return self._get_task_task_travel_time(agent_id, task_id, other_task_id)

    def _get_agent_task_travel_time(self, agent_id, task_id):
        return self.initial_travel_distance[(agent_id, task_id)] / self.agents[agent_id].speed

    def _get_task_task_travel_time(self, agent_id, task_id, other_task_id):
        smaller_task_id = min(task_id, other_task_id)
        larger_task_id = max(task_id, other_task_id)
        return self.task_travel_distance[(smaller_task_id, larger_task_id)] / self.agents[agent_id].speed

    def step_eval(self, action):
        """Take a step in the environment
        Args:
            action (tuple): The action to take in the environment. The action is a tuple of (task_id, agent_id)
        Returns:
            tuple: The observation of the environment, the reward, the done flag, and the info dictionary"""
        info = {}
        previous_makespan = max([agent.current_makespan for agent in self.agents])
        task_id, agent_id = action
        current_makespan = self.agents[agent_id].current_makespan
        arrival_times = []
        if self.mode in ['dijkstra']:
            travel_time = 0
            # Get the path from the current location of the agent and the task
            if self.agents[agent_id].assigned_tasks:
                path = self.RRG.task_to_task_paths[(self.agents[agent_id].assigned_tasks[-1], task_id)]
            else:
                path = self.RRG.agent_to_task_paths[(agent_id, task_id)]
            travel_time = path.length / self.agents[agent_id].speed
            edges = [Edge(path[i], path[i+1]) for i in range(len(path) - 1)]
            for edge in edges:
                start_time = current_makespan + travel_time
                arrival_times.append(current_makespan + travel_time)
                travel_time += edge.distance / self.agents[agent_id].speed
                if edge not in self.RRG.shared_edge_set:
                    continue
                # reserve the edge
                edge.reserve(agent_id, start_time, start_time + travel_time)
                # edge.length / self.agents[agent_id].speed for edge in edges]
                shared_edges = [edge for edge in edges if edge in self.RRG.shared_edge_set]
        elif self.mode in ['euclidean', 'manhattan']:
            # travel_time = self.get_travel_time(agent_id, task_id)
            pass
        # arrival_times = []


        # Check if the task can be feasibly completed
        makespan, reach_time, feasible = self._update_makespan(task_id, agent_id)

        # feasible = makespan is not None
        if not feasible:
            # makespan = reach_time
            self.num_infeasible += 1
        # Update the agent
        cost = self._get_cost(agent_id, task_id)
        self.agents[agent_id].step(self.tasks[task_id], makespan, cost)
        # Update the task
        self.tasks[task_id].step(self.agents[agent_id], makespan, feasible)
        self.time_step += 1
        # Update the task
        # if not self.tasks[task_id].step(self.agents[agent_id]):
        #     # assigned to already assigned agent
        #     feasibility = False
        done = (self.time_step == self.num_tasks) # or feasible is False
        # done = done or feasible is False
        if done:
            # num_unassigned = len([task for task in self.tasks if not task.task_will_complete])
            # # num_unassigned = self.num_infeasible
            # if feasible:
            #     previous_makespan = max([agent.current_makespan for agent in self.agents])
            # reward = -1.0 * previous_makespan - num_unassigned * self.deadline  # Penalize for unassigned tasks
            # reward /= (self.deadline * self.num_tasks) # Normalize the reward
            # reward = -1.0 * self.num_infeasible / self.num_tasks
            # reward = 1.0 + reward
            observation = self.get_observation()
        else:
            observation = self.get_observation()

        # if 'makespan' in self.reward_mode:
        # current_makespan = max([agent.current_makespan for agent in self.agents])
        # reward = -1.0 * (current_makespan + self.deadline * self.num_infeasible / self.num_tasks)
        # reward /= (self.deadline)

        # reward = self.get_raw_score()
        # if feasible:
        #     if done:
        #         reward = -1.0 * max([agent.current_makespan for agent in self.agents])
        #     else:
        #         reward = -1.0 * self.agents[agent_id].current_makespan
        #     reward /= self.deadline
        # else:
        #     reward = -3.0

        if done:
            reward = self.get_raw_score()
        elif feasible:
            reward = 1.0
        else:
            reward = -1.0

        info['previous_makespan'] = previous_makespan
        info['current_makespan'] = current_makespan
        # info['travel_time'] = travel_time
        info['arrival_times'] = arrival_times
        # info['path_length'] = path.length
        info['num_infeasible'] = self.num_infeasible
        # info['shared_edges'] = shared_edges
        truncated = False
        info['feasible'] = feasible

        return observation, reward, done, truncated, info

    def step_warmstart(self, action):
        """ Solve the environment with the warmstart schedule provided
        Args:
            action (tuple): The action to take in the environment. The action is a tuple of (task_id, agent_id)
        Returns:
            tuple: The observation of the environment, the reward, the done flag, and the info dictionary
        """
        from solvers.milp_solver import warmstart_MILP
        self.schedule.append(action)
        obs, _, done, truncated, feasible = self.step_eval(action)
        if len(self.schedule) == len(self.tasks):
            warmstart_output = warmstart_MILP(self, self.schedule)
            feasible = warmstart_output[0]
            if feasible:
                reward = warmstart_output[-1] * -1.0
            else:
                reward = -100.0

        else:
            done = False
            reward = 0.0

        return obs, reward, done, feasible

    def get_feasibility_score(self):
        num_feasible = self.num_tasks - self.num_infeasible
        e = int(self.num_tasks * 0.2)
        if num_feasible > e:
            return float(num_feasible - e) / (self.num_tasks - e)
        else:
            return -1

    def get_mk_score(self):
        makespan = self._get_max_makespan()
        return 1.0 - makespan / self.deadline

    def step(self, action):
        """Take a step in the environment
        Args:
            action (tuple): The action to take in the environment. The action is a tuple of (task_id, agent_id)
        Returns:
            tuple: The observation of the environment, the reward, the done flag, and the info dictionary"""
        info = {}
        previous_makespan = max([agent.current_makespan for agent in self.agents])
        task_id, agent_id = action
        current_makespan = self.agents[agent_id].current_makespan
        arrival_times = []
        if self.mode in ['dijkstra']:
            travel_time = 0
            # Get the path from the current location of the agent and the task
            if self.agents[agent_id].assigned_tasks:
                path = self.RRG.task_to_task_paths[(self.agents[agent_id].assigned_tasks[-1], task_id)]
            else:
                path = self.RRG.agent_to_task_paths[(agent_id, task_id)]
            travel_time = path.length / self.agents[agent_id].speed
            edges = [Edge(path[i], path[i + 1]) for i in range(len(path) - 1)]
            for edge in edges:
                start_time = current_makespan + travel_time
                arrival_times.append(current_makespan + travel_time)
                travel_time += edge.distance / self.agents[agent_id].speed
                if edge not in self.RRG.shared_edge_set:
                    continue
                # reserve the edge
                edge.reserve(agent_id, start_time, start_time + travel_time)
                # edge.length / self.agents[agent_id].speed for edge in edges]
                shared_edges = [edge for edge in edges if edge in self.RRG.shared_edge_set]
        elif self.mode in ['euclidean', 'manhattan']:
            # travel_time = self.get_travel_time(agent_id, task_id)
            pass
        # arrival_times = []

        # Check if the task can be feasibly completed
        makespan, reach_time, feasible = self._update_makespan(task_id, agent_id)

        # feasible = makespan is not None
        if not feasible:
            # makespan = reach_time
            self.num_infeasible += 1
        # Update the agent
        # print(agent_id)
        # print(task_id)
        cost = self._get_cost(agent_id, task_id)
        self.agents[agent_id].step(self.tasks[task_id], makespan, cost)
        # Update the task
        self.tasks[task_id].step(self.agents[agent_id], makespan, feasible)
        self.time_step += 1
        # Update the task
        # if not self.tasks[task_id].step(self.agents[agent_id]):
        #     # assigned to already assigned agent
        #     feasibility = False
        done = (self.time_step == self.num_tasks)  # or feasible is False
        # done = done or feasible is False
        observation = self.get_observation()

        # if done:
        #     reward = self.get_raw_score()
        # elif feasible:
        #     reward = 1.0
        # else:
        #     reward = -1.0

        W_mk = 1.0
        W_t = 0.3
        W_feasibility = 0.5

        info['previous_makespan'] = previous_makespan
        info['current_makespan'] = current_makespan
        # info['travel_time'] = travel_time
        info['arrival_times'] = arrival_times
        # info['path_length'] = path.length
        info['num_infeasible'] = self.num_infeasible
        # info['shared_edges'] = shared_edges
        info['feasible'] = feasible
        truncated = False

        self.schedule.append(action)
        if len(self.schedule) == len(self.tasks):
            # mk_score = self.get_mk_score()
            #
            # ws_feasible, _, _, schedule_opt, duration = warmstart_MILP(self, self.schedule)
            #
            # t_score = -1.0 * duration
            #
            # f_score = self.get_feasibility_score()


            # Using continuous rewards:
            reward, step_penalties, comps = self.get_continuous_score(self.schedule, skip_warmstart=True)

            # if ws_feasible:
            #     reward = W_mk * mk_score + W_t * t_score + W_feasibility * f_score
            # else:
            #     reward = -1.0 + W_feasibility * f_score

            # info['ground_truth'] = W_mk * 1.0 + W_t * 0.0 + W_feasibility * 1.0  # if modify rewards, this should also be modified.
            info['total_reward'] = reward
            info['step_penalties'] = step_penalties
            # only the five parts:
            info['reward_terms'] = {
                'R_mk': comps['R_mk'],
                'tard_norm': comps['tard_norm'],
                'wait_norm': comps['wait_norm'],
                'cap_comp': comps['cap_comp'],
                'R_solver': comps['R_solver'],
                't_found': comps['t_found'],
                'base_t_found': comps['base_t_found'],
            }
            done = True

        else:
            done = False
            reward = 0.0
            info['ground_truth'] = 0.0

        return observation, reward, done, truncated, info

    def get_task_dependencies(self):
        # Build a dictionary mapping from each task to its prerequisite tasks, unrolling all prior tasks that need to be completed before it can start.
        # eg. task1 -> task2 and task2 -> task3 means task3 has dependencies [task1, task2] and task2 has dependencies [task1]
        # step 1, build a graph using networkx
        G = nx.DiGraph()
        for task_id, wait_times in self.wait_time_constraints.items():
            for constraint in wait_times:
                prereq_id = constraint['prerequisite']
                G.add_edge(f"f{prereq_id}", f"s{task_id}", time=constraint['wait_time']) # from finish of prereq to start of task
                # there is also the time it takes to compete the task, we are using the lower bound of the duration for this task as an estimate.
                G.add_edge(f"s{task_id}", f"f{task_id}", time=min([self._get_duration(agent.id, task_id) for agent in self.agents]))
        # calculate the shortest path from all nodes to all nodes
        shortest = nx.floyd_warshall(G, weight='time')
        # check if the shortest path map is consistent, ie. if there is a negative cycle, then there is an inconsistency in the wait time constraints, and the environment is not feasible.
        consistent = not np.any([shortest[node][node] < 0 for node in G.nodes])
        if not consistent:
            raise ValueError("Inconsistent wait time constraints detected in the environment configuration.")
        
        dependencies = {}
        for node in G.nodes:
            if node.startswith('s'):
                task_id = int(node[1:])
                dependencies[task_id] = []
                for other_node in G.nodes:
                    if other_node.startswith('f'):
                        prereq_id = int(other_node[1:])
                        if shortest[other_node][node] < float('inf'):
                            dependencies[task_id].append((prereq_id, shortest[other_node][node]))
        return dependencies # returns a dictionary mapping from task_id to a list of tuples of (prerequisite_task_id, total_wait_time)
    
    def feasible_prefix_from_schedule(self, schedule):
        # Build a fresh environment from the same saved config so RRG/travel times are consistent
        tmp = SchedulingEnvironment(
            config_file=self.save_location,
            mode=self.mode,
            reward_mode=self.reward_mode,
            merged=False,
            obstacles=None
        )
        tmp.reset()

        prefix = []
        for (task_id, agent_id) in schedule:
            # Simulate one step without side effects on the real env
            _, _, _, _, info = tmp.step_eval((task_id, agent_id))
            if not info.get('feasible', False):
                break
            prefix.append((task_id, agent_id))

        return prefix

    def greedy_feasible_subsequence_from_schedule(self, schedule, step_penalties=None):
        tmp = SchedulingEnvironment(
            config_file=self.save_location,
            mode=self.mode,
            reward_mode=self.reward_mode,
            merged=False,
            obstacles=None
        )
        if step_penalties is not None:
            # only keep the actions that have 0 penalty, ie. feasible actions
            schedule = [action for action, penalty in zip(schedule, step_penalties) if np.isclose(penalty, 0.0)]
            return schedule
        tmp.reset()

        kept = []
        for (task_id, agent_id) in schedule:
            # Try the action
            _, _, _, _, info = tmp.step_eval((task_id, agent_id))
            if info.get('feasible', False):
                kept.append((task_id, agent_id))
            else:
                # Revert the effect of this trial step by rebuilding `tmp`
                # (because step_eval updates agent/task states even if infeasible).
                # Cheaper than hand-rolling a rollback.
                tmp = SchedulingEnvironment(
                    config_file=self.save_location,
                    mode=self.mode,
                    reward_mode=self.reward_mode,
                    merged=False,
                    obstacles=None
                )
                tmp.reset()
                # Re-apply all kept actions to restore state
                for (t_ok, a_ok) in kept:
                    tmp.step_eval((t_ok, a_ok))

        return kept

    def sanitize_schedule(self, schedule):
        valid_schedule = []

        agent_states = {}
        for agent in self.agents:
            # Calculate used capacity if environment is already partially stepped
            current_load = sum(self._get_cost(agent.id, t.id) for t in agent.assigned_tasks)

            agent_states[agent.id] = {
                'time': agent.current_makespan,
                'last_task': agent.assigned_tasks[-1].id if agent.assigned_tasks else None,
                'capacity': getattr(agent, 'capacity', 999999) - current_load
            }

        # 2. Track Task Completion Times (for Wait Time / Precedence constraints)
        # Initialize with tasks already completed in the actual env
        task_completion_times = {}
        for task in self.tasks:
            if task.task_will_complete:
                task_completion_times[task.id] = task.expected_completion_time

        # 3. Iterate through the proposed schedule
        for task_id, agent_id in schedule:
            task_obj = self.tasks[task_id]

            # --- A. Prerequisite Check ---
            prereqs_met = True
            min_start_due_to_prereqs = 0.0

            if task_id in self.wait_time_constraints:
                for constraint in self.wait_time_constraints[task_id]:
                    prereq_id = constraint['prerequisite']
                    wait_dur = constraint['wait_time']

                    # If prereq is not in our completed list (either from env or this loop)
                    if prereq_id not in task_completion_times:
                        prereqs_met = False
                        break

                    ready_time = task_completion_times[prereq_id] + wait_dur
                    if ready_time > min_start_due_to_prereqs:
                        min_start_due_to_prereqs = ready_time

            if not prereqs_met:
                # Skip this task, it violates precedence
                continue

                # --- B. Capacity Check ---
            cost = self._get_cost(agent_id, task_id)
            if agent_states[agent_id]['capacity'] - cost < -1e-5:
                # Skip this task, agent is full
                continue

            # --- C. Travel & Time Window Check ---
            curr_agent_time = agent_states[agent_id]['time']
            last_task = agent_states[agent_id]['last_task']

            # Calculate Travel Time using existing env methods
            if last_task is None:
                travel_time = self._get_agent_task_travel_time(agent_id, task_id)
            else:
                travel_time = self._get_task_task_travel_time(agent_id, last_task, task_id)

            arrival_time = curr_agent_time + travel_time

            # The earliest the task can physically start
            # max of: 1. Arrival time, 2. Task Window Start, 3. Prerequisite Ready Time
            start_time = max(arrival_time, task_obj.start_time, min_start_due_to_prereqs)

            duration = self._get_duration(agent_id, task_id)
            finish_time = start_time + duration

            # Check Deadlines
            if finish_time > task_obj.end_time or finish_time > self.deadline:
                # Skip this task, violates deadline
                continue

            # --- D. Commit Valid Task ---
            # Update local agent state
            agent_states[agent_id]['time'] = finish_time
            agent_states[agent_id]['last_task'] = task_id
            agent_states[agent_id]['capacity'] -= cost

            # Update local task completion tracker
            task_completion_times[task_id] = finish_time

            # Add to results
            valid_schedule.append((task_id, agent_id))

        return valid_schedule

    def reset(self, seed=None, options=None):
        """Reset the environment to the initial state"""
        [task.reset() for task in self.tasks]
        [agent.reset() for agent in self.agents]
        if self.mode in ['dijkstra']:
            [edge.reset() for edge in self.RRG.shared_edge_set]

        self.time_step = 0
        self.num_infeasible = 0
        self.schedule = []
        info = {}
        return self.get_observation(), info

    def copy(self, source):
        """Copy the environment from the source environment"""
        self.num_agents = source.num_agents
        self.num_tasks = source.num_tasks
        self.num_obstacles = source.num_obstacles
        self.deadline = source.deadline
        self.max_speed = source.max_speed
        self.width = source.width
        self.height = source.height
        self.duration = source.duration
        self.wait_time_constraints = source.wait_time_constraints

        self.tasks = [task.copy() for task in source.tasks]
        self.agents = [agent.copy() for agent in source.agents]
        self.obstacles = [obstacle.copy() for obstacle in source.obstacles]

        self.initial_travel_distance = source.initial_travel_distance
        self.task_travel_distance = source.task_travel_distance
        self.RRG = source.RRG
        self.shared_paths = source.shared_paths

        self._setup_observation_space()
        self._setup_action_space()
        self.time_step = 0
        self.num_infeasible = 0

    def deep_copy(self, source):
        """Deep Copy the environment from the source environment"""
        self.num_agents = source.num_agents
        self.num_tasks = source.num_tasks
        self.num_obstacles = source.num_obstacles
        self.deadline = source.deadline
        self.max_speed = source.max_speed
        self.width = source.width
        self.height = source.height
        self.duration = source.duration
        self.wait_time_constraints = source.wait_time_constraints

        [task.deep_copy(source.tasks[i]) for i, task in enumerate(self.tasks)]
        [agent.deep_copy(source.agents[i]) for i, agent in enumerate(self.agents)]
        [obstacle.deep_copy(source.obstacles[i]) for i, obstacle in enumerate(self.obstacles)]

        self.initial_travel_distance = copy.deepcopy(source.initial_travel_distance)
        self.task_travel_distance = copy.deepcopy(source.task_travel_distance)
        self.RRG = copy.deepcopy(source.RRG)
        self.shared_paths = copy.deepcopy(source.shared_paths)

        self._setup_observation_space()
        self._setup_action_space()
        self.time_step = source.time_step
        self.num_infeasible = source.num_infeasible

    def render(self, mode='array'):
        """Render the environment to the screen.
        Use matplotlib to render the environment and save to default location
        Args:
            mode (str): The mode to render the environment. Default is 'array' to return a numpy array. Set 'human' for rendering to the screen """
        if mode in ['human', 'file']:
            plt, _ = self._render_to_human()
            if mode == 'human':
                plt.show()
            elif mode == 'file':
                # TODO: Replace this with a better file saving mechanism in the future
                plt.savefig('figures/scheduling_environment.png')

        else:
            return self._render_to_array()

    def get_observation(self):
        """Return the observation of the environment"""

        observation = {
            'agent': np.array([agent.get_observation(self.deadline) for agent in self.agents], dtype=np.float32),
            'task': np.array([task.get_observation(self.deadline) for task in self.tasks]),
            'state': np.array([self.get_state()]),
            'agent_to_task': self._get_agent_task_edge_features(),
            'travel': self._get_task_to_task_travel_distance_edge_features(),
            'wait_time': self._get_wait_time_edge_features(),
            'assigned': self._get_assigned_edge_features(),
            # State edges:
            'agent_to_state': EdgeInstance(np.array([agent.id for agent in self.agents]), np.zeros(self.num_agents), None),
            'task_to_state': EdgeInstance(np.array([task.id for task in self.tasks]), np.zeros(self.num_tasks), None),
            # Agent Task Task Travel Time for Heterogenous Durations
            'task_assignment': self._get_task_assignment(),
            'agent_to_task_assignment': self._get_agent_to_task_assignment(),
            'task_to_task_assignment': self._get_task_to_task_assignment(),
            'task_assignment_to_task_assignment': self._get_task_assignment_to_task_assignment(),
            # 'shared_edge_features': self._get_shared_edge_features()
            'task_to_task_select': self._get_task_to_task_select(),
        }
        # print(observation)
        return observation

    def _get_duration(self, agent_id, task_id):
        """Return the duration of the task for the agent"""
        return self.duration[agent_id * self.num_tasks + task_id]['duration']

    def _get_cost(self, agent_id, task_id):
        """Return the cost of the task for the agent"""
        return self.duration[agent_id * self.num_tasks + task_id]['cost'] if 'cost' in self.duration[agent_id * self.num_tasks + task_id] else 1.0
    
    def _update_makespan(self, task_id, agent_id):
        """Calculate and Update the current makespan of the agent
        Args:
            task_id (int): The task id
            agent_id (int): The agent id
        Returns:
            bool: True if the task assignment is Feasible, False otherwise
        """
        # makespan = max(reach_time, min_task_start_time) + duration
        current_makespan = self.agents[agent_id].current_makespan
        duration = self._get_duration(agent_id, task_id)
        travel_time = self.get_travel_time(agent_id, task_id)

        min_task_start_time = self.tasks[task_id].start_time
        max_task_end_time = self.tasks[task_id].end_time

        reach_time = current_makespan + travel_time

        # wait time constraints
        earliest_start_times = [reach_time, min_task_start_time]
        feasible = True
        if task_id in self.wait_time_constraints:
            for wait_time in self.wait_time_constraints[task_id]:
                if isinstance(wait_time, tuple):
                    prereq_id, wait_dur = wait_time
                elif isinstance(wait_time, dict):
                    prereq_id = wait_time['prerequisite']
                    wait_dur = wait_time['wait_time']
                if self.tasks[prereq_id].assigned_agent is None and prereq_id not in self.schedule:
                    feasible = False
                    # return None, reach_time
                # Prerequisite Task is assigned to an agent
                elif not self.tasks[prereq_id].task_will_complete and self.tasks[prereq_id].expected_completion_time is None:
                    feasible = False
                    # return None, reach_time
                else:
                    # check if the wait time dependency is satisfied
                    earliest_allowed_start_time = self.tasks[prereq_id].expected_completion_time + wait_dur
                    earliest_start_times.append(earliest_allowed_start_time)

        start_time = max(earliest_start_times)
        end_time = start_time + duration
        if end_time > max_task_end_time:
            feasible = False
            end_time = self.deadline

        # capacity check
        agent = self.agents[agent_id]
        new_cost = self._get_cost(agent_id, task_id)

        # capacity is remaining budget
        if hasattr(agent, "capacity"):
            if agent.capacity - new_cost < -1e-8:
                feasible = False

        self.tasks[task_id].expected_completion_time = end_time
        return end_time, reach_time, feasible
        # # The task assignment is not feasible
        # return None, reach_time

    # Edge Feature Functions
    def _get_agent_task_edge_features(self):
        """Return the edge features for the agent-task edges"""
        source_nodes = np.array([agent_id for agent_id in range(self.num_agents) for _ in range(self.num_tasks)])
        task_nodes = np.array([task_id for _ in range(self.num_agents) for task_id in range(self.num_tasks)])
        # [duration, travel_distance]
        edge_features = np.array([
            [
                self._get_duration(agent_id, task_id) / self.deadline,
                self.get_travel_time(agent_id, task_id) / self.deadline
            ] for agent_id in range(self.num_agents)
                for task_id in range(self.num_tasks)
        ])
        return EdgeInstance(source_nodes, task_nodes, edge_features)

    @staticmethod
    def get_agent_to_task_feature_size():
        return 2

    @staticmethod
    def get_agent_to_task_feature_space():
        return ["Duration", "Travel Time"]

    def _get_task_to_task_travel_distance_edge_features(self):
        """Return the edge features for the task to task travel distance"""
        source = np.array([task_id for task_id in range(self.num_tasks) for _ in range(task_id+1, self.num_tasks)])
        target = np.array([other_task_id for task_id in range(self.num_tasks) for other_task_id in range(task_id+1, self.num_tasks)])
        edge_features = np.array([
            [
                self.task_travel_distance[(task_id, other_task_id)] / math.sqrt(self.width ** 2 + self.height ** 2)
            ] for task_id in range(self.num_tasks) for other_task_id in range(task_id+1, self.num_tasks)
        ])
        # Bidirectional Edges
        source_nodes = np.concatenate([source, target])
        target_nodes = np.concatenate([target, source])
        edge_features = np.concatenate([edge_features, edge_features])

        return EdgeInstance(source_nodes, target_nodes, edge_features)

    def _get_wait_time_edge_features(self):
        """Return the edge features for the wait time edges"""
        # self.wait_time_constraints: dict of {task_id: [ {'prerequisite': task_id, 'wait_time': wait_time}]}
        # source_nodes = np.array([wait_time['prerequisite'] for wait_times in self.wait_time_constraints.values() for wait_time in wait_times])
        # target_nodes = np.array([task_id for task_id, wait_times in self.wait_time_constraints.items() for _ in wait_times])
        # # [wait_time]
        # edge_features = np.array([
        #     [
        #         wait_time['wait_time'] / self.deadline
        #     ] for wait_times in self.wait_time_constraints.values() for wait_time in wait_times
        # ])

        source_nodes = []
        target_nodes = []
        edge_features = []
        for task_id, prereqs in self.wait_time_constraints.items():
        
            for prereq in prereqs:
                target_nodes.append(task_id)
                # if the type of prereq is set:
                if isinstance(prereq, tuple):
                    source_nodes.append(prereq[0])
                    edge_features.append(
                        [
                            prereq[1] / self.deadline # wait time normalized by deadline
                        ]
                    )
                elif isinstance(prereq, dict):
                    source_nodes.append(prereq['prerequisite'])
                    edge_features.append(
                        [
                            prereq['wait_time'] / self.deadline # wait time normalized by deadline
                        ]
                    )
                

        source_nodes = np.array(source_nodes)
        target_nodes = np.array(target_nodes)
        edge_features = np.array(edge_features)
        return EdgeInstance(source_nodes, target_nodes, edge_features)

    def _get_assigned_edge_features(self):
        """Return the edge features for the assigned edges"""
        source_nodes = np.array([agent_id for agent_id, agent in enumerate(self.agents) for _ in range(len(agent.assigned_tasks))])
        target_nodes = np.array([task.id for agent in self.agents for task in agent.assigned_tasks])
        return EdgeInstance(source_nodes, target_nodes, None)

    def _get_agent_task_task_travel_time(self):
        """Return the travel time between the tasks for each agent"""
        source_nodes = []
        target_nodes = []
        edge_features = []
        for agent_id, _ in enumerate(self.agents):
            for task_id, _ in enumerate(self.tasks):
                for other_task_id in range(task_id+1, len(self.tasks)):
                    source_nodes.append(self.get_task_assignment_id(agent_id, task_id))
                    target_nodes.append(self.get_task_assignment_id(agent_id, other_task_id))
                    edge_features.append(
                        [
                            self.get_travel_time(agent_id, task_id, other_task_id) / self.deadline,
                            self._get_duration(agent_id, other_task_id)['cost']
                        ]
                    )
        return EdgeInstance(np.array(source_nodes), np.array(target_nodes), np.array(edge_features))

    def _get_task_assignment(self):
        return np.array([
            [
                self._get_duration(agent_id, task_id) / self.deadline
            ]
            for agent_id, _ in enumerate(self.agents)
            for task_id, _ in enumerate(self.tasks)
        ])

    def _get_agent_to_task_assignment(self):
        source_nodes = np.array([agent_id for agent_id, _ in enumerate(self.agents) for _ in self.tasks])
        target_nodes = np.array([agent_id * self.num_tasks + task_id for agent_id, _ in enumerate(self.agents) for task_id, _ in enumerate(self.tasks)])
        edge_features = np.array([
            [
                self.get_travel_time(agent_id, task_id) / self.deadline,
                self._get_cost(agent_id, task_id)
            ]
            for agent_id, _ in enumerate(self.agents)
            for task_id, _ in enumerate(self.tasks)
        ])
        return EdgeInstance(source_nodes, target_nodes, edge_features)

    def _get_task_to_task_assignment(self):
        source_nodes = np.array([task_id for agent_id, _ in enumerate(self.agents) for task_id, _ in enumerate(self.tasks)])
        target_nodes = np.array([agent_id * self.num_tasks + task_id for agent_id, _ in enumerate(self.agents) for task_id, _ in enumerate(self.tasks)])
        return EdgeInstance(source_nodes, target_nodes, None)

    def _get_task_assignment_to_task_assignment(self):
        source_nodes = np.array([agent_id * self.num_tasks + task_id for agent_id, _ in enumerate(self.agents) for task_id, _ in enumerate(self.tasks) for other_task_id, _ in enumerate(self.tasks) if task_id != other_task_id])
        target_nodes = np.array([agent_id * self.num_tasks + other_task_id for agent_id, _ in enumerate(self.agents) for task_id, _ in enumerate(self.tasks) for other_task_id, _ in enumerate(self.tasks) if task_id != other_task_id])
        edge_features = np.array([
            [
                self.get_travel_time(agent_id, task_id, other_task_id) / self.deadline,
                self._get_cost(agent_id, other_task_id)
            ] for agent_id, _ in enumerate(self.agents) for task_id, _ in enumerate(self.tasks) for other_task_id, _ in enumerate(self.tasks) if task_id != other_task_id])
        return EdgeInstance(source_nodes, target_nodes, edge_features)

    def _get_shared_edge_features(self):
        """Return the shared edge features for the agents"""
        source_nodes = []
        target_nodes = []
        edge_features = []
        for agent_id, _ in enumerate(self.agents):
            for task_id, _ in enumerate(self.tasks):
                shared_edge_features = self._get_shared_edge_features_of_agent_task(agent_id, task_id)
                if not shared_edge_features:
                    continue
                source_nodes.append(agent_id)
                target_nodes.append(task_id)

                edge_features.append(shared_edge_features)

        source_nodes = np.array([agent_id for agent_id, _ in enumerate(self.agents) for _ in self.tasks])
        target_nodes = np.array([i for i, _ in enumerate(self.RRG.shared_edge_set)])
        edge_features = np.array([edge.get_feature() for edge in self.RRG.shared_edge_set])
        return EdgeInstance(source_nodes, target_nodes, edge_features)

    def _get_task_to_task_select(self):
        source_nodes = np.array([task.id for task in self.tasks if task.assigned_agent is None])
        target_nodes = np.array([i for i, _ in enumerate(source_nodes)])

        return EdgeInstance(source_nodes, target_nodes, None)

    def get_task_assignment_id(self, agent_id, task_id):
        """Return the task assignment id from the agent id and the task id"""
        return agent_id * self.num_tasks + task_id

    def get_task_agent_id(self, task_assignment_id):
        """Return the agent id and the task id from the task assignment id"""
        return task_assignment_id // self.num_tasks, task_assignment_id % self.num_tasks

    # Feature Space Functions
    @staticmethod
    def get_agent_feature_space():
        """Return the feature space for the agents
        (x, y, speed, current_makespan)"""
        return (4,)

    @staticmethod
    def get_task_feature_space():
        """Return the feature space for the tasks
        (x, y, start_time, end_time, allocated)"""
        return (4,)


    @staticmethod
    def get_task_assignment_feature_space():
        """Return the feature space for the agent-task edges
        (duration, travel_time)"""
        return 1

    @staticmethod
    def get_agent_to_task_assignment_feature_space():
        """Return the feature space for the agent-task edges
        (duration, travel_time)"""
        return (2,)

    @staticmethod
    def get_wait_time_feature_space():
        """Return the feature space for the wait time between the tasks
        (wait_time)"""
        return (1,)

    @staticmethod
    def get_agent_task_task_travel_time_feature_space():
        """Return the feature space for the travel time between the tasks for each agent
        (travel_time)"""
        return (2,)

    @staticmethod
    def get_task_to_task_travel_feature_space():
        """Return the feature space for the travel distance between the tasks
        (travel_distance)"""
        return (1,)

    @staticmethod
    def get_shared_edge_features_space():
        """Return the feature space for the shared edges in the RRG
        (start_time, duration, end_time)"""
        return (3,)

    def get_metadata(self):
        return {
            "num_agents": self.num_agents,
            "num_tasks": self.num_tasks,
            "num_obstacles": self.num_obstacles,
            "max_speed": self.max_speed,
            "max_deadline": self.deadline,
            "map": {
                "width": self.width,
                "height": self.height
            }
        }

    def get_state(self):
        # Return the state of the environment
        ## [num_agents, num_tasks, num_assigned_tasks, num_unassigned_tasks, max_makespan]
        return np.array([
            # len(self.agents),
            # len(self.tasks),
            sum(len(agent.assigned_tasks) for agent in self.agents) / len(self.tasks),
            # len(self.tasks) - sum(len(agent.assigned_tasks) for agent in self.agents),
            self._get_max_makespan() / self.deadline
        ])

    @staticmethod
    def get_state_features():
        return [
            "Assigned Task Percentage",
            "Maximum Makespan"
        ]

    @staticmethod
    def get_state_feature_space():
        return 2

    @staticmethod
    def get_agent_task_feature_space():
        return (2,)

    def _generate_feature_space(self, min=0, max=1, dim=2):
        if dim == 1:
            return gym.spaces.Discrete(max - min + 1, start=min, stop=max)
        else:
            return gym.spaces.Box(low=min, high=max, shape=(dim,))

    def _get_max_makespan(self):
        makespans = [agent.current_makespan for agent in self.agents if agent.assigned_tasks and agent.current_makespan < self.deadline]
        if not makespans:
            return 0.0
        return max(makespans)

    def get_raw_score(self):
        makespan = self._get_max_makespan()
        num_unassigned = self.num_infeasible + (self.num_tasks - self.time_step)
        if num_unassigned == 0:
            return 1.0 - makespan / self.deadline + self.num_tasks
        return float(self.num_tasks - num_unassigned + (1.0 - makespan / self.deadline))
        # return (-1.0 * makespan / self.deadline - num_unassigned -1) # / self.num_tasks

    def get_weighted_tardiness_score(self):
        total_score = 0
        for task in self.tasks:
            if task.expected_completion_time is not None:
                tardiness = max(0, task.expected_completion_time - task.soft_deadline)
                total_score += task.importance * tardiness
        return -total_score  # you might normalize or scale it if needed

    # Path Planning Functions
    def _get_path_planning(self, filename = None):
        """Generate the RRG and he shared paths between the plans
        Path Plan Name is the same as the filename, with the extension "_path.json"
        Args:
            filename (str): The filename to save the path plan. If None, then the path plan is generated.

        """
        if self.mode in ['dijkstra', 'rrg']:
            if filename:
                base_filename = os.path.splitext(filename)[0]
                path_filename = base_filename + '_path.json'
                self.RRG = RRG(self, path_filename) if os.path.exists(path_filename) else RRG(self)
            else:
                self.RRG = RRG(self)
            if not self.RRG.fully_connected:
                raise Exception("RRG is not fully connected, recommend generating a new problem.")
            self.shared_paths = self.RRG.find_shared_edges()
            all_shared_edges = {edge for path in self.shared_paths for edge in path}
        elif self.mode in ['euclidean', 'manhattan']:
            self.RRG = None
            self.shared_paths = None
            all_shared_edges = None

    def _get_path_to_task(self, agent_id, task_id):
        """Get the path to the task from the agent"""
        if self.agents[agent_id].assigned_tasks:
            return self.RRG.task_to_task_paths[(self.agents[agent_id].assigned_tasks[-1], task_id)]
        else:
            return self.RRG.agent_to_task_paths[(agent_id, task_id)]

    def _get_shared_edge_indices(self, agent_id, task_id):
        path = self._get_path_to_task(agent_id, task_id)
        return [self.RRG.shared_edge_set.index(edge) for edge in path if edge in self.RRG.shared_edge_set]

    def _get_shared_edge_features_of_agent_task(self, agent_id, task_id):
        indices = self._get_shared_edge_indices(agent_id, task_id)
        if not indices:
            return np.array([])


        return np.array([self.RRG.shared_edge_set[i].get_feature() for i in indices])

    def _render_to_human(self, fig = None, ax = None, legends_lines = [], labels = []):
        """Render the environment to the screen using Matplotlib"""
        if fig is None and ax is None:
            fig, ax = plt.subplots()

        # Draw the agents as blue triangles
        for agent in self.agents:
            triangle = patches.RegularPolygon((agent.location.x, agent.location.y), numVertices=3, radius=1, orientation=0, color='blue')
            ax.add_patch(triangle)

        # Draw the tasks as red squares
        for task in self.tasks:
            square = patches.Rectangle((task.location.x-1, task.location.y-1), 2, 2, color='red')
            ax.add_patch(square)

        # Draw the obstacles as grey circles
        for obstacle in self.obstacles:
            circle = patches.Circle((obstacle.location.x, obstacle.location.y), obstacle.radius, color='grey')
            ax.add_patch(circle)

        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')

        legends = [
            lines.Line2D([0], [0], marker='^', color='blue', lw=0, label='Agent'),
            lines.Line2D([0], [0], marker='s', color='red', lw=0, label='Task'),
            lines.Line2D([0], [0], marker='o', color='grey', lw=0, label='Obstacle')
        ]
        legends.extend(legends_lines)
        # move legend to the upper right of outside the plot
        ax.legend(legends, ['Agent', 'Task', 'Obstacle'] + labels, loc='upper left', bbox_to_anchor=(1.04, 1))

        return plt, ax

    def _render_to_array(self):
        """Render the environment to a numpy array"""
        # Render the environment using the location of the agents, tasks and obstacles
        map = np.zeros((self.width, self.height))
        for agent in self.agents:
            map[agent.location.x, agent.location.y] = 1
        for task in self.tasks:
            map[task.location.x, task.location.y] = 2
        for obstacle in self.obstacles:
            map[obstacle.location.x, obstacle.location.y] = 3
            # set the area within the radius of the obstacle center
            # Limit the search into a square area
            for i in range(obstacle.location.x - obstacle.radius, obstacle.location.x + obstacle.radius):
                for j in range(obstacle.location.y - obstacle.radius, obstacle.location.y + obstacle.radius):
                    # check if the point is within the radius of the obstacle using distance from location
                    if obstacle.location.distance(Location(i, j)) <= obstacle.radius:
                        map[i, j] = 3
        return map

    # Static Methods for Problem Generator
    @staticmethod
    def _generate_random_config(generator_config, obstacles = None):
        config = {}
        if generator_config['num_agents'][0] == generator_config['num_agents'][1]:
            config['num_agents'] = generator_config['num_agents'][0]
        else:
            config['num_agents'] = np.random.randint(generator_config['num_agents'][0], generator_config['num_agents'][1])[0]

        if generator_config['num_tasks'][0] == generator_config['num_tasks'][1]:
            config['num_tasks'] = generator_config['num_tasks'][0]
        else:
            config['num_tasks'] = np.random.randint(generator_config['num_tasks'][0], generator_config['num_tasks'][1])[0]
        config['max_speed'] = generator_config['agent_config']['speed']['max']

        config['map'] = {
            'width': generator_config['map']['width'],
            'height': generator_config['map']['height']
        }
        
        config['agents'] = [
            {
                'id' : id,
                'x' : np.random.randint(0, config['map']['width']),
                'y' : np.random.randint(0, config['map']['height']),
                'speed' : np.random.randint(generator_config['agent_config']['speed']['min'], generator_config['agent_config']['speed']['max']),
                'capacity': np.random.randint(generator_config['agent_config']['capacity']['min'], generator_config['agent_config']['capacity']['max']) if 'capacity' in generator_config['agent_config'] else 1
            } for id in range(config['num_agents'])
        ]
        # print the name of the config file}")
        # print(f"Generating problem with config: {generator_config}")
        # print(generator_config['agent_config']['capacity'])
        # max deadline = (max travel time + max task duration) * num_tasks
        config['max_deadline'] = (math.sqrt(config['map']['width'] ** 2 + config['map']['height'] ** 2) / generator_config['agent_config']['speed']['min'] + generator_config['task_config']['duration']['max']) * config['num_tasks'] * 2 / config['num_agents']

        config['tasks'] = []

        tw_candidates = []
        tw_candidates_for_start_time = []
        tw_candidates_for_end_time = []
        # Adding tw% part:
        if 'time_window_per' in generator_config['task_config']:
            if generator_config['task_config']['time_window_per'][0] == \
                    generator_config['task_config']['time_window_per'][1]:
                time_window_per = generator_config['task_config']['time_window_per'][0]
            else:
                time_window_per = np.random.rand() * (generator_config['task_config']['time_window_per'][1] -
                                                           generator_config['task_config']['time_window_per'][0]) + \
                                       generator_config['task_config']['time_window_per'][0]
            config['time_window_per'] = time_window_per

            # get the number of tasks with time windows
            num_time_window_tasks = int(config['num_tasks'] * time_window_per)
            # randomly select the tasks with time windows
            # tw_candidates = np.random.choice(config['num_tasks'], num_time_window_tasks, replace=False)
            tw_candidates_for_start_time = np.random.choice(config['num_tasks'], num_time_window_tasks, replace=False)
            tw_candidates_for_end_time = np.random.choice(config['num_tasks'], num_time_window_tasks, replace=False)
        tw_candidates = set(tw_candidates_for_start_time).union(set(tw_candidates_for_end_time))

        for id in range(config['num_tasks']):
            task = {
                'id': id,
                'x': np.random.randint(0, config['map']['width']),
                'y': np.random.randint(0, config['map']['height'])
            }

            # if id not in tw_candidate:
            #     task['start_time'] = 0.0
            #     task['end_time'] = config['max_deadline']
            # else:
            # time window percentage is between min_percentage and max_percentage
            time_window_percentage = np.random.random() * (generator_config['task_config']['time_window_percentage'][1] - generator_config['task_config']['time_window_percentage'][0]) + generator_config['task_config']['time_window_percentage'][0]
            # start time is between 0 and (1 - time_window_percentage) * max_deadline
            if time_window_percentage == 1.0:
                task['start_time'] = 0.0
                task['end_time'] = config['max_deadline']
            else:
                start_time = np.random.randint(0, config['max_deadline'] * (1.0 - time_window_percentage))
                end_time = start_time + int(config['max_deadline'] * time_window_percentage)

                if id in tw_candidates_for_start_time:
                    task['start_time'] = start_time
                else:
                    task['start_time'] = 0.0

                if id in tw_candidates_for_end_time:
                    task['end_time'] = end_time
                else:
                    task['end_time'] = config['max_deadline']

                # if id in tw_candidates:
                #     task['start_time'] = start_time
                #     task['end_time'] = end_time
                # else:
                #     task['start_time'] = 0.0
                #     task['end_time'] = config['max_deadline']

            if 'importance' in generator_config['task_config']:
                task['importance'] = np.random.randint(generator_config['task_config']['importance']['min'], generator_config['task_config']['importance']['max'])

            if 'cost' in generator_config['task_config']:
                if generator_config['task_config']['cost']['min'] == generator_config['task_config']['cost']['max']:
                    task['cost'] = generator_config['task_config']['cost']['min']
                else:
                    task['cost'] = np.random.randint(generator_config['task_config']['cost']['min'], generator_config['task_config']['cost']['max'])

            config['tasks'].append(task)

        config['durations'] = []
        # Heterogenous Durations for Task Agent Pairing
        for i in range(config['num_agents']):
            for j in range(config['num_tasks']):
                if 'cost' in generator_config['task_config']:
                    if generator_config['task_config']['cost']['min'] == generator_config['task_config']['cost']['max']:
                        cost = generator_config['task_config']['cost']['min']
                    else:
                        cost = np.random.randint(generator_config['task_config']['cost']['min'], generator_config['task_config']['cost']['max'])
                else:
                    cost = 0
                config['durations'].append(
                    {
                        'agent': i,
                        'task': j,
                        'duration': np.random.randint(generator_config['task_config']['duration']['min'], generator_config['task_config']['duration']['max']),
                        'cost': cost
                    }
                )
        config['wait_time_percentage'] = np.random.rand() * (generator_config['task_config']['wait_time_percentage'][1] - generator_config['task_config']['wait_time_percentage'][0]) + generator_config['task_config']['wait_time_percentage'][0]
        wait_time_percentage = np.random.rand() * (generator_config['task_config']['wait_time_percentage'][1] - generator_config['task_config']['wait_time_percentage'][0]) + generator_config['task_config']['wait_time_percentage'][0]
        config['num_wait_time'] = config['num_tasks'] * wait_time_percentage

        if generator_config['task_config']['wait_time_percentage'][0] == generator_config['task_config']['wait_time_percentage'][1]:
            wait_time_percentage = generator_config['task_config']['wait_time_percentage'][0]
        else:
            wait_time_percentage = np.random.rand() * (generator_config['task_config']['wait_time_percentage'][1] - generator_config['task_config']['wait_time_percentage'][0]) + generator_config['task_config']['wait_time_percentage'][0]


        config['wait_time'] = {}
        for _ in range(int(wait_time_percentage * config['num_tasks'])):
            task_id = int(np.random.randint(0, config['num_tasks']))

            prerequisite_task = int(np.random.choice([j for j in range(config['num_tasks']) if j != task_id]))

            if task_id not in config['wait_time']:
                config['wait_time'][task_id] = []

            config['wait_time'][task_id].append(
                {
                    'prerequisite': prerequisite_task,
                    'wait_time': np.random.randint(generator_config['task_config']['wait_time_duration'][0], generator_config['task_config']['wait_time_duration'][1])
                }
            )

        if obstacles is None:
            if generator_config['obstacle_config']['number'][0] == generator_config['obstacle_config']['number'][1]:
                config['num_obstacles'] = generator_config['obstacle_config']['number'][0]
            else:
                config['num_obstacles'] = np.random.randint(generator_config['obstacle_config']['number'][0], generator_config['obstacle_config']['number'][1])

            config['obstacles'] = SchedulingEnvironment._generate_obstacles(config, generator_config)
        else:
            config['num_obstacles'] = len(obstacles)
            # config['obstacles'] = obstacles
        return config

    @staticmethod
    def _generate_obstacles(config, generator_config):
        """Generate the obstacles for the environment
        Check if the obstacles are not overlapping with the agents and tasks and are within the map
        Args:
            config (dict): The configuration of the environment
            generator_config (dict): The configuration of the generator
        Returns:
            list: The list of obstacles for the environment
        """
        obstacles = []
        while len(obstacles) < config['num_obstacles']:
            # Generate the obstacle with random location and radius
            obstacle = Obstacle(
                np.random.randint(0, config['map']['width']),
                np.random.randint(0, config['map']['height']),
                np.random.randint(
                        generator_config['obstacle_config']['radius'][0],
                        generator_config['obstacle_config']['radius'][1]
                    )
                )
            # Check if the obstacle is not overlapping with the agents and tasks
            feasible = True
            for obj_type in ['agents', 'tasks']:
                for obj in config[obj_type]:
                    if obstacle.location.distance(Location(obj['x'], obj['y'])) < obstacle.radius:
                        feasible = False
                        break
                if not feasible:
                    break
            # If the obstacle is covering an agent or a task, then it is not feasible
            if not feasible:
                continue
            obstacles.append(obstacle.__dict__())
        return obstacles

    def solve(self, feasible_only = False, time_limit=60):
        """Solve the environment using the MILP Solver"""
        if self.verbose:
            print("Solving the Environment using MILP Solver")
        self.reset()
        feasible, _, _, schedule, _, info = solve_with_MILP(self, feasible_only=feasible_only, time_limit=time_limit)
        print(f"...Solved the Environment with Feasibility: {feasible}, Schedule: {schedule}...")
        return feasible, schedule, info

    @staticmethod
    def combine_problems(save_paths, target_path, mode):
        """Combine all the problems in the save path into a single larger problem with and store it in the target path"""
        combined_env = SchedulingEnvironment(target_path, mode=mode, merged=True)
        combined_env.tasks = []
        combined_env.agents = []
        combined_env.obstacles = []
        combined_env.duration = []
        combined_env.wait_time_constraints = {}
        schedule = []
        total_deadline = 0
        for save_path in save_paths:
            sub_env = SchedulingEnvironment(config_file=save_path, mode=mode)
            sub_schedule = sub_env._get_schedule_from_file()
            task_map = {}
            total_deadline += sub_env.deadline
            for task in sub_env.tasks:
                task_map[task.id] = len(combined_env.tasks)
                task.id = len(combined_env.tasks)
                combined_env.tasks.append(task)
            agent_map = {}
            for agent in sub_env.agents:
                agent_map[agent.id] = len(combined_env.agents)
                agent.id = len(combined_env.agents)
                combined_env.agents.append(agent)

            # only add the obstacles from one of the environments
            if not combined_env.obstacles:
                combined_env.obstacles = sub_env.obstacles

            for key, value in sub_env.wait_time_constraints.items():
                combined_env.wait_time_constraints[task_map[key]] = [
                    {
                        'prerequisite': task_map[v['prerequisite']],
                        'wait_time': v['wait_time']
                    } for v in value
                ]
            # durations map
            for element in sub_env.duration:
                combined_env.duration.append({
                    'agent': agent_map[element['agent']],
                    'task': task_map[element['task']],
                    'duration': element['duration'],
                    'cost':     element['cost']
                })

            for task_id, agent_id in sub_schedule:
                schedule.append((task_map[task_id], agent_map[agent_id]))
        # add random durations for missing pairings in the duration map
        for agent_id in range(len(combined_env.agents)):
            for task_id in range(len(combined_env.tasks)):
                # if the agent-task pairing is not in the same sub_env
                if agent_id // sub_env.num_agents != task_id // sub_env.num_tasks:
                    combined_env.duration.append({
                        'agent': agent_id,
                        'task': task_id,
                        'duration': np.random.randint(10, 100), # TODO: replace this with actual
                        'cost': np.random.randint(2, 6)
                    })

        combined_env.num_agents = len(combined_env.agents)
        combined_env.num_tasks = len(combined_env.tasks)
        combined_env.num_obstacles = len(combined_env.obstacles)

        combined_env._get_path_planning(target_path)
        combined_env._generate_travel_times()
        combined_env._setup_observation_space()
        combined_env._setup_action_space()
        combined_env.time_step = 0
        combined_env.num_infeasible = 0
        # combined_env.deadline = sub_env.deadline
        combined_env.deadline = total_deadline

        combined_env.max_speed = sub_env.max_speed
        combined_env.width = sub_env.width
        combined_env.height = sub_env.height


        print(schedule)
        # check the feasibility of the combined environment
        # NOTE: The Solver is having problem with this stage, due to the size of the MILP Solver. Since the Combined schedule is feasible, we will use that as the solution from the optimal solver.
        # feasible, schedule = combined_env.solve()
        feasible =  True
        if not feasible:
            raise
        schedule_path = combined_env.get_schedule_location()
        with open(schedule_path, 'w') as f:
            # write the schedule into the file
            f.write(", ".join([str(s) for s in schedule]))

        combined_env.save()
        return combined_env


    def get_continuous_score(self, 
                                schedule, 
                                score_weights = {
                                    "makespan": 0.35,
                                    "tardiness": 0.25,
                                    "waiting_time": 0.15,
                                    "capacity_violation": 0.10,
                                    "solver_time": 0.15,
                                    "warmstart_solution": 0.35,
                                    'warmstart_alltimes': 0.0,
                                    'primal_reward': 0.0,
                                    'primal_accept_reward': 0.0,
                                    'primal_feasible_reward': 0.0
                                    },
                                skip_warmstart = False,
                                time_limit = 10.0,
                                use_heuristics = 0,
                                evaluation=False,
                                milp_seeds = [10],
                                *,
                                neural_dive_fraction=None
                            ):
        """ Get the continuous score of a given schedule

        Score = (1 - makespan / max_makespan) - sum(min(0, task_completion_time - task_deadline)) - sum(sum(task_start_time - (prerequisite_task_completion_time + wait_time)))

        (1) Minimize the Normalized Makespan: (1 - makespan / max_makespan)
        (2) Penalize Late Task Completions: - sum_{all tasks}(min(0, task_completion_time - task_deadline))
        (3) Penalize Wait Time Violations: - sum_{all tasks}(sum_{prerequisite_tasks}(task_start_time - (prerequisite_task_completion_time + wait_time)))

        Args:
            schedule (list): The complete schedule to evaluate.
            neural_dive_fraction (float or None): None retains the original full
                warm-start path. A fraction in [0, 1] hard-fixes a feasible
                subsequence of the raw schedule prefix in a restricted MILP.
        Returns:
            tuple: score, [step_penalties], component_dictionary.
        """
        # Validate before reset; the default path needs no diving imports.
        if neural_dive_fraction is not None:
            schedule = list(schedule)
            requested_prefix_count = len(
                select_schedule_prefix(schedule, neural_dive_fraction)
            )
        solver_called = False

        # reset the environment
        self.reset()
        print("Evaluating Schedule: ", schedule)

        order = [task_id for task_id, _ in schedule]
        # This is easier to do for each agent separately
        # 
        penalty_sum = 0.0
        step_penalties = []
        agent_capacities = {agent.id: getattr(agent, "max_capacity", None) for agent in self.agents}

        waiting_for_tasks = {} # prerequisite_task_id -> list of (task_id, wait_time) that need to be satisfied before this task can start. This is used to calculate the wait time violation penalty for the schedule.

        # Apply the schedule to the environment
        for i, (task_id, agent_id) in enumerate(schedule):
            current_makespan = self.agents[agent_id].current_makespan
            duration = self._get_duration(agent_id, task_id)
            travel_time = self.get_travel_time(agent_id, task_id)

            min_task_start_time = self.tasks[task_id].start_time
            max_task_end_time = self.tasks[task_id].end_time

            reach_time = current_makespan + travel_time
            earliest_start_times = [reach_time, min_task_start_time]
            wait_time_penalties = 0.0

            if task_id in self.wait_time_constraints:
                prerequisite_tasks = self.wait_time_constraints[task_id]
                for (prerequisite_task, wait_time) in prerequisite_tasks:
                    if self.tasks[prerequisite_task].assigned_agent is None or self.tasks[prerequisite_task].expected_completion_time is None:
                        prerequisite_task_index = order.index(prerequisite_task) if prerequisite_task in order else None
                        if prerequisite_task_index is None:
                            raise Exception("Prerequisite Task is not in the schedule")

                        if prerequisite_task_index > i:
                            wait_time_penalties += (prerequisite_task_index - i) # relative distance to the current task
                        earliest_start_times.append(self.deadline)
                    # Prerequisite Task is assigned to an agent and task completion time is None (infeasible)
                    elif not self.tasks[prerequisite_task].task_will_complete or self.tasks[prerequisite_task].expected_completion_time is None:
                        prerequisite_task_index = order.index(prerequisite_task) if prerequisite_task in order else None
                        if prerequisite_task_index is None:
                            raise Exception("Prerequisite Task is not in the schedule")
                        if prerequisite_task_index > i:
                            wait_time_penalties += (prerequisite_task_index - i) # relative distance to the current task
                        earliest_start_times.append(self.deadline)
                    # Prerequisite Task is assigned to an agent and task completion time is known
                    else:
                        earliest_allowed_start_time = self.tasks[prerequisite_task].expected_completion_time + wait_time
                        earliest_start_times.append(min(earliest_allowed_start_time, self.deadline)) # if the prerequisite task is completed after the deadline, ie. the wait time for the prior task cannot be satisfied, then this task cannot start until the deadline either, making it infeasible.

            # capacity constraint violation penalty:
            capacity_cost = self._get_cost(agent_id, task_id)

            if agent_capacities[agent_id] is not None and capacity_cost is not None:
                if agent_capacities[agent_id] < 0.0: # if already out of capacity
                    capacity_penalty = capacity_cost
                elif agent_capacities[agent_id] < capacity_cost: # if capacity overflow
                    capacity_penalty = (capacity_cost - agent_capacities[agent_id])
                else: # agent has enough capacity for the task
                    capacity_penalty = 0.0
                agent_capacities[agent_id] -= capacity_cost
            else:
                capacity_penalty = 0.0

            if capacity_penalty > 0.0:
                # out of capacity means the task cannot be completed, so we set the expected completion time to be None and add a large penalty
                earliest_start_times.append(self.deadline) # this will make the task infeasible and cause all subsequent tasks that depend on it to also be infeasible, which is what we want since the task cannot be completed due to capacity violation

            max_task_start_time = max_task_end_time - duration
            start_time = max(earliest_start_times) # pick the maximum from valid start times
            end_time = start_time + duration
            if end_time > max_task_end_time or start_time > max_task_start_time:
                deadline_penalty = (end_time - max_task_end_time) + 10*self.deadline # Large penalty for missing the deadline
            else:
                deadline_penalty = 0.0


            if end_time >= self.deadline or capacity_penalty > 0.0 or wait_time_penalties > 0.0:
                self.agents[agent_id].step(self.tasks[task_id], self.deadline)
                self.tasks[task_id].step(self.agents[agent_id], self.deadline, False)
            else:
                # Assign the task to the agent
                self.agents[agent_id].step(self.tasks[task_id], end_time)
                self.tasks[task_id].step(self.agents[agent_id], end_time, True)
            task_assignment_penalty = deadline_penalty
            penalty_sum += task_assignment_penalty
            step_penalties.append(task_assignment_penalty)
            # print(f"Assigned - {(task_id, agent_id)}: Start Time: {start_time:.2f}, End Time: {end_time:.2f}, Deadline Penalty: {deadline_penalty:.2f}, Wait Time Penalty: {wait_time_penalties:.2f}, Total Penalty: {task_assignment_penalty:.2f}")

        schedule_makespan = np.max([agent.current_makespan for agent in self.agents if agent.assigned_tasks and agent.current_makespan < self.deadline] + [0.0])
        # score = (self.deadline - schedule_makespan) - penalty_sum
        if np.any(np.array(step_penalties) > 0.0):
            schedule_makespan = self.deadline
        # if partial schedule is give, set rest of them to be self.deadline penalty
        unassigned_tasks = set(range(self.num_tasks)) - set([task_id for task_id, _ in schedule])
        for task_id in unassigned_tasks:
            task_deadline = self.tasks[task_id].end_time
            task_penalty = self.deadline - task_deadline + 10*self.deadline # Large penalty for not scheduling a task
            penalty_sum += task_penalty
            step_penalties.append(task_penalty)

        warmstart_solution = 0.0 # The object value found post warm-start.

        infeasible_time = 0.0
        R_solver = 0.0

        def evaluate_with_solver():
            nonlocal solver_called
            solver_called = True
            solver_kwargs = dict(
                verbose=False,
                time_limit=time_limit,
                use_heuristics=use_heuristics,
                milp_seeds=milp_seeds,
            )
            if neural_dive_fraction is None:
                # EXACT ORIGINAL PATH: full feasible subsequence as a MIP start.
                kept = self.greedy_feasible_subsequence_from_schedule(
                    schedule, step_penalties=step_penalties
                )
                return warmstart_MILP(self, kept, **solver_kwargs)

            # The backend selects the raw prefix BEFORE feasibility filtering.
            # It fixes assignments/order and solves once, without a full MIP start.
            neural_dive_MILP = make_neural_dive_solver(warmstart_MILP)
            return neural_dive_MILP(
                self, schedule, fraction=neural_dive_fraction, **solver_kwargs
            )

        if not skip_warmstart:
            if penalty_sum < 1e-6:
                # only use the warm-start if the schedule is feasible in terms of hard constraints, otherwise the warm-start can lead to worse performance
                # feasible, status, obj, _, base_t_found, info_base = solve_with_MILP(self, verbose=False, time_limit=time_limit)
                sub_feasible, status, obj, post_schedule, ws_t_found, info = evaluate_with_solver()
                # if sub_feasible and not info["rejected_ws"] and ws_t_found <= base_t_found:
                #     R_solver = max(0.0, min(1.0, (base_t_found - ws_t_found) / max(base_t_found, 1e-6)))
                # else:
                #     R_solver = 0.0

                if sub_feasible:
                    warmstart_solution = obj # don't care if rejected or not, just want to see if we can get a good solution from the warm-start
                    if not info['rejected_ws'] and 'primal_reward' in score_weights and score_weights['primal_reward'] > 0.0:
                        R_solver += score_weights['primal_reward'] * info['PrimalIntegralReward']
                    elif not info["rejected_ws"] and ws_t_found <= time_limit:
                        R_solver = 1000 * max(0.0, min(1.0, (time_limit - info['optimal_found_t']) / max(time_limit, 1e-6)))
                        # R_solver = -1000 * (time_limit - ws_t_found)
                    else: # timeout or rejected
                        R_solver = 0.0
            elif score_weights['warmstart_alltimes'] > 0.0 or score_weights['primal_accept_reward'] > 0.0 or evaluation is True: # skip for the rest to make training faster, since it is a bit redundant to run the warm-start if the schedule is already infeasible, and we will get a score based on the infeasibility time instead of the warm-start solution quality
                sub_feasible, status, obj, post_schedule, ws_t_found, info = evaluate_with_solver()
                # if sub_feasible and not info["rejected_ws"] and ws_t_found <= base_t_found:
                #     R_solver = max(0.0, min(1.0, (base_t_found - ws_t_found) / max(base_t_found, 1e-6)))
                # else:
                #     R_solver = 0.0

                if sub_feasible:
                    warmstart_solution = obj # don't care if rejected or not, just want to see if we can get a good solution from the warm-start
                    if not info["rejected_ws"] and ws_t_found <= time_limit:
                        infeasible_time = 1000 * max(0.0, min(1.0, (time_limit - info['optimal_found_t']) / max(time_limit, 1e-6)))
                    else:
                        infeasible_time = 0.0

                else:
                    R_solver = 0.0
            else:
                info = None
                warmstart_solution = 0.0
                R_solver = 0.0
                infeasible_time = 0.0
        else:
            warmstart_solution = 0.0
            R_solver = 0.0
            infeasible_time = 0.0
            info = None
        # make it so that if there are any penalties, the score is negative, otherwise it is positive and based on the makespan
        # print("INFO: ", info)
        # each score is out of 10k for fairness
        objective_reward = score_weights["makespan"] * (self.deadline - schedule_makespan) * 10000 / self.deadline + score_weights["solver_time"] * R_solver * 10 + score_weights["warmstart_solution"] * (self.deadline - warmstart_solution) * 10000 / self.deadline
        constraint_reward = (penalty_sum) * score_weights['tardiness'] # square the penalty to emphasize larger violations

        if 'primal_reward' in score_weights and score_weights['primal_reward'] > 0.0 and info is not None:
            objective_reward += score_weights['primal_reward'] * R_solver
        if 'primal_feasible_reward' in score_weights and score_weights['primal_feasible_reward'] > 0.0 and penalty_sum < 1e-6 and info is not None:
            objective_reward += score_weights['primal_feasible_reward'] * R_solver
        if 'primal_accept_reward' in score_weights and score_weights['primal_accept_reward'] > 0.0 and info is not None and not info["rejected_ws"]:
            objective_reward += score_weights['primal_accept_reward'] * R_solver

        # Have a large value that ensures feasible solutions are always getting higher reward than infeasible solutions, while still allowing for differentiation among feasible solutions based on the makespan and solver time.
        M = (score_weights["makespan"] + score_weights["warmstart_solution"]) + score_weights["solver_time"] * 10000 # a large constant to ensure that any feasible solution is better than any infeasible solution

        # k = 10.0 # steepness of the sigmoid function, can be tuned based on how much we want to differentiate between different levels of infeasibility
        # g_x = -1 * constraint_reward
        # gate = 1 / (1 + np.exp(-k * g_x))        
        # reward = gate * objective_reward - (1 - gate) * constraint_reward
        # score = reward
        if 'primal_reward' in score_weights and score_weights['primal_reward'] > 0.0 and info is not None:
            score = objective_reward * 100
        elif 'primal_feasible_reward' in score_weights and score_weights['primal_feasible_reward'] > 0.0 and penalty_sum < 1e-6 and info is not None:
            score = objective_reward * 100
        elif 'primal_accept_reward' in score_weights and score_weights['primal_accept_reward'] > 0.0 and info is not None and not info["rejected_ws"]: # accepted
            score = objective_reward * 100
        elif penalty_sum < 1e-6:
            score = objective_reward * 100
        else:
            score = -constraint_reward

        if score_weights['warmstart_alltimes'] > 0.0:
            score = infeasible_time * 10 # scale it to be out of 10000ms 

        # info["sol_time"] = duration
        # info["optimal_found_t"] = m._last_time
        # info["rejected_ws"] = m._mipstart_rejected
        # info["timelimit_hit"] = m._timelimit_hit
        comp = {
            "makespan": (self.deadline - schedule_makespan) * (penalty_sum <= 0.0),
            "tardiness": 0,
            "waiting_time": 0,
            "capacity_violation": 0,
            "solver_time": R_solver * (penalty_sum <= 0.0),
            'warmstart_solution': (self.deadline - warmstart_solution),
            "infeasible_time": infeasible_time,

            'R_mk': 0,
            'tard_norm': 0,
            'wait_norm': 0,
            'cap_comp': 0,
            'R_solver': 0,
            't_found': 0.0,
            'base_t_found': 0.0,


            'Feasible Task Count': self.num_tasks - np.count_nonzero(np.array(step_penalties)),
            'Total Task Count': self.num_tasks,
            'Makespan': schedule_makespan if penalty_sum < 1e-6 else '-', # if there are any penalties, we consider the makespan to be invalid and set it to '-'
            'Max Makespan': self.deadline,

            'Warm-Start Accepted': not info["rejected_ws"] if info is not None and "rejected_ws" in info else False,
            'Warm-Start Model Run Time': info["sol_time"] if info is not None and "sol_time" in info else 0.0,
            'Warm-Start Max Time Limit': time_limit,
            'Warm-Start Max Time Limit Hit': info["timelimit_hit"] if info is not None and "timelimit_hit" in info else False,
            'Warm-Start Objective': info["ObjVal"] if info is not None and "ObjVal" in info and info['ObjVal'] is not None else '-', # the objective value of the warm-start solution
            'Root Time': info["RootTime"] if info is not None and "RootTime" in info and info['RootTime'] is not None else '-', # time spent in the root phase (presolve, root relaxation, cuts)
            'Branch and Bound Time': info["BBTime"] if info is not None and "BBTime" in info and info['BBTime'] is not None else '-', # time spent in branch and bound phase
            'Number of Branch and Bound Nodes Explored': info["NodesExplored"] if info is not None and "NodesExplored" in info and info['NodesExplored'] is not None else '-', # number of nodes explored in branch and bound
            'Solution Found Time': info['optimal_found_t'] if info is not None and 'optimal_found_t' in info and info['optimal_found_t'] is not None else '-', # time at which the best solution was found, prior to verification.
            'Time Taken to Verify Optimality': (info["sol_time"] - info['optimal_found_t']) if info is not None and "sol_time" in info and info["sol_time"] is not None and "optimal_found_t" in info and info['optimal_found_t'] is not None else '-', # time taken after finding the best solution to verify optimality (i.e. to prove that there are no better solutions).
            'Upper Bound from Gurobi After Warm-Start': info["ObjVal"] if info is not None and "ObjVal" in info and info['ObjVal'] is not None else '-', # the upper bound on the optimal solution value after the warm-start optimization finishes. If the warm-start solution is accepted and optimality is proven, this should be equal to the warm-start solution value.
            'Lower Bound from Gurobi After Warm-Start': info["ObjBound"] if info is not None and "ObjBound" in info and info['ObjBound'] is not None else '-', # the lower bound on the optimal solution value after the warm-start optimization finishes. This is initialized to 0.0 and should be updated with the actual lower bound from Gurobi if it can be obtained from the info returned by the warmstart_MILP function.
            'Warm-Start Optimality Gap': info["MIPGap"] if info is not None and "MIPGap" in info and info['MIPGap'] is not None else '-', # the optimality gap of the warm-start solution after the optimization finishes. This is calculated as (Upper Bound - Lower Bound) / max(abs(Upper Bound), 1e-6) and should be updated with the actual values from the warmstart_MILP function.
            'Warm-Start Solution Count': info["SolCount"] if info is not None and "SolCount" in info and info['SolCount'] is not None else '-', # the number of solutions found during the warm-start optimization. This should be updated with the actual value from the warmstart_MILP function and can provide insight into how many feasible solutions were found during the optimization process, which can be an indicator of the difficulty of the problem instance.
            "Post-Warmstart Schedule": post_schedule if info is not None and "SolCount" in info and info['SolCount'] > 0 else None,
            "Primal Integral Reward": info['PrimalIntegralReward'] if info is not None and 'PrimalIntegralReward' in info and info['PrimalIntegralReward'] is not None else '-', # the primal integral of the warm-start optimization, which measures the quality of solutions found over time and can provide insight into how quickly good solutions were found during the optimization process.

            # info["PrimalIntegralReward_NonNormalized"] = primal_integral_reward_non_normalized
            # info["PrimalIntegralUpperBound"] = primal_integral_upper_bound
            "Primal Integral Non-Normalized": info['PrimalIntegralReward_NonNormalized'] if info is not None and 'PrimalIntegralReward_NonNormalized' in info and info['PrimalIntegralReward_NonNormalized'] is not None else '-',
            "Primal Integral Upper Bound": info['PrimalIntegralUpperBound'] if info is not None and 'PrimalIntegralUpperBound' in info and info['PrimalIntegralUpperBound'] is not None else '-',


            # PrimalData and DualData can also be added if needed for further analysis of the optimization process, such as understanding the convergence behavior and the quality of the bounds over time.
            "PrimalData": list_of_tuples_to_string(info['PrimalData']) if info is not None and 'PrimalData' in info and info['PrimalData'] is not None else '-',
            "DualData": list_of_tuples_to_string(info['DualData']) if info is not None and 'DualData' in info and info['DualData'] is not None else '-'
        }
        if neural_dive_fraction is not None:
            dive_info = info or {}
            comp.update({
                "Solver Mode": "neural_dive",
                "Neural-Dive Fraction": neural_dive_fraction,
                "Neural-Dive Requested Task Count": requested_prefix_count,
                "Neural-Dive Fixed Task Count": dive_info.get("neural_dive_fixed_task_count", 0),
                "Neural-Dive Fixed Variable Count": dive_info.get("neural_dive_fixed_variable_count", 0),
                "Neural-Dive Fixed Tasks": dive_info.get("neural_dive_fixed_tasks", []),
                "Neural-Dive Solver Called": solver_called,
                "Neural-Dive Optimality Scope": "restricted_subproblem",
                "Neural-Dive Lower Bound": dive_info.get("ObjBound"),
                "Neural-Dive Optimality Gap": dive_info.get("MIPGap"),
                "Neural-Dive Subproblem Verification Time": comp["Time Taken to Verify Optimality"],
            })
            # A dive supplies hard fixings, not a MIP start. Its lower bound and gap
            # concern the restricted subproblem, not the original problem.
            comp["Warm-Start Accepted"] = False
            comp["Lower Bound from Gurobi After Warm-Start"] = "-"
            comp["Warm-Start Optimality Gap"] = "-"
            comp["Time Taken to Verify Optimality"] = "-"

        return score, [step_penalties], comp

def generate_environment_config(filename):
    config = {
        'num_agents': [5, 5],
        'num_tasks': [10, 10],
        'map': {
            'width': 100,
            'height': 100
        },
        'task_config': {
            'duration': {
                'min': 10,
                'max': 100
            },
            'time_window_percentage': [0.2, 0.8],
            'wait_time_percentage': [0.5, 0.5],
            'wait_time_duration': [10, 100]
        },
        'agent_config': {
            'speed': {
                'min': 1,
                'max': 10
            }
        },
        'obstacle_config': {
            'number': [5, 10],
            'radius': [5, 25]
        },
    }
    # save the config into json file
    with open(filename, 'w') as f:
        json.dump(config, f, indent=4)

def generate_environment(config_file, save_location = None):
    env = SchedulingEnvironment(generator_config = config_file)
    if save_location is not None:
        env.save(save_location)
    return env

def make_env(env_location, env_id, min=1, max=2000, mode='euclidean', reward_mode='base'):
    # TODO: add the scheduling environment
    # save location is "test/sample_problem_5_10_problem_XXXXX.json" where XXXXX is the env_id padded with 0s
    id = ((env_id - min) % (max - min + 1)) + min
    save_location = f"{env_location}/problem_{str(id).zfill(5)}.json"
    print(f"Loading Environment: {save_location}")
    env = SchedulingEnvironment(save_location, mode=mode, reward_mode='base')
    return env

class Environments():
    def __init__(self, env_location, mode='euclidean') -> None:
        self.envs = [SchedulingEnvironment(env) for env in env_location]

    def reset(self):
        return [env.reset() for env in self.envs]

from gym import Wrapper

class DictObservationWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict(self.observation_space.spaces)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs, reward, done, info
