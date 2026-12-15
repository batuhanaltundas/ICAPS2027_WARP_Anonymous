import json
import math
import random
import os

from collections import defaultdict
import numpy as np

from environment import SchedulingEnvironment as env

def rand_int(r):
    return random.randint(r[0], r[1])


def rand_float(r):
    return random.uniform(r[0], r[1])


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def generate_random_schedule(num_agents, num_tasks, agents, tasks, duration_lookup, num_samples=10):
    # instead of a single schedule, we will generate 10 schedules and pick the one with the minimum makespan without constraints. The goal is to generate a schedule that is as close to optimal as possible without any constraints. This will help us generate a schedule that is harder to solve for the solver, and will also help us generate a schedule that is more realistic. We will use the duration_lookup to calculate the makespan of each schedule, and pick the one with the minimum makespan.
    best_assignment = None
    best_order = None
    best_makespan = float("inf")
    worst_makespan = float("-inf")
    for _ in range(num_samples):
        assignment = defaultdict(list)
        task_to_agent = {}
        order = list(range(num_tasks))
        random.shuffle(order)
        for task in order:
            agent = random.randint(0, num_agents - 1)
            assignment[agent].append(task)
            task_to_agent[task] = agent

        # calculate makespan using the travel time and duration lookup
        agent_makespans = {agent: 0 for agent in range(num_agents)}
        last_agent_assignment = {agent: None for agent in range(num_agents)}
        for task in order:
            agent = task_to_agent.get(task)
            if agent is None: # this should never happen, but just in case, we will skip this task
                continue
            if last_agent_assignment[agent] is None:
                location = (agents[agent]["x"], agents[agent]["y"])
            else:
                location = (tasks[last_agent_assignment[agent]]["x"], tasks[last_agent_assignment[agent]]["y"])
            travel_time = distance(
                (agents[agent]["x"], agents[agent]["y"]),
                (tasks[task]["x"], tasks[task]["y"])
            )
            agent_makespans[agent] += travel_time + duration_lookup[(agent, task)]
            last_agent_assignment[agent] = task

        makespan = max(agent_makespans.values())
        if makespan < best_makespan:
            best_makespan = makespan
            best_assignment = assignment
            best_order = order
        if makespan > worst_makespan:
            worst_makespan = makespan

    return best_assignment, best_order, best_makespan, worst_makespan

def main(config_file, output_file, num_samples=10):

    with open(config_file) as f:
        cfg = json.load(f)

    width = cfg["map"]["width"]
    height = cfg["map"]["height"]

    num_agents = rand_int(cfg["num_agents"])
    num_tasks = rand_int(cfg["num_tasks"])

    ####################################################
    # Generate agents
    ####################################################

    agents = []

    for i in range(num_agents):
        agents.append({
            "id": i,
            "x": random.randint(0, width),
            "y": random.randint(0, height),
            "speed": rand_int([
                cfg["agent_config"]["speed"]["min"],
                cfg["agent_config"]["speed"]["max"]
            ]),
            "capacity": rand_int([
                cfg["agent_config"]["capacity"]["min"],
                cfg["agent_config"]["capacity"]["max"]
            ])
        })

    ####################################################
    # Generate task locations
    ####################################################

    tasks = []

    for t in range(num_tasks):

        tasks.append({
            "id": t,
            "x": random.randint(0, width),
            "y": random.randint(0, height),
            "importance": 1.0,
            "cost": rand_int([
                cfg["task_config"]["cost"]["min"],
                cfg["task_config"]["cost"]["max"]
            ]),
            "prereqs": 0
        })

    ####################################################
    # Duration matrix
    ####################################################

    duration_lookup = {}
    durations = []

    dmin = cfg["task_config"]["duration"]["min"]
    dmax = cfg["task_config"]["duration"]["max"]

    for a in agents:
        for t in tasks:

            d = random.randint(dmin, dmax)

            duration_lookup[(a["id"], t["id"])] = d

            durations.append({
                "agent": a["id"],
                "task": t["id"],
                "duration": d,
                "cost": t["cost"]
            })

    ####################################################
    # Random assignment
    ####################################################
    assignment, order, best_makespan, worst_makespan = generate_random_schedule(num_agents, num_tasks, agents, tasks, duration_lookup, num_samples=num_samples)
    ####################################################
    # Hidden schedule
    ####################################################

    wait_cfg = cfg["task_config"]["wait_time_percentage"]
    wait_pct = random.uniform(wait_cfg[0], wait_cfg[1])
    # to prevent any deadlocks, we need to ensure that the wait time constraints are acyclic. We can do this by only allowing a task to wait for a task that is scheduled before it in the assignment order. This way, we can guarantee that there are no cycles in the wait time constraints.

    prerequisite_tasks_id_in_order = random.sample(range(num_tasks-1), k=int(num_tasks * wait_pct))
    prerequisite_tasks_id_in_order.sort() # sort the indices for easier processing later

    tasks_with_prerequisites = [random.sample(range(id+1, num_tasks), k=1)[0] for id in prerequisite_tasks_id_in_order]
    wait_duration = cfg["task_config"]["wait_time_duration"]

    # -------------------
    # Adding Time Window Constraints
    # -------------------

    if cfg["task_config"]["time_window_per"][0] == cfg["task_config"]["time_window_per"][1]:
        num_start_window_tasks = int(num_tasks * cfg["task_config"]["time_window_per"][0])
        num_end_window_tasks = int(num_tasks * cfg["task_config"]["time_window_per"][0])
    else:
        num_start_window_tasks = int(num_tasks * random.uniform(cfg["task_config"]["time_window_per"][0], cfg["task_config"]["time_window_per"][1]))
        num_end_window_tasks = int(num_tasks * random.uniform(cfg["task_config"]["time_window_per"][0], cfg["task_config"]["time_window_per"][1]))

    # pick random tasks to have time windows
    start_window_tasks = random.sample(range(num_tasks), num_start_window_tasks)
    end_window_tasks = random.sample(range(num_tasks), num_end_window_tasks)

    order_constraints = {}
    for i, j in zip(prerequisite_tasks_id_in_order, tasks_with_prerequisites):
        if order[j] not in order_constraints:
            order_constraints[order[j]] = []
        order_constraints[order[j]].append({
            "prerequisite": order[i],
            "wait_time": random.randint(
                wait_duration[0],
                wait_duration[1]
            )
        })

    task_assignments = {task: agent for agent, tasks in assignment.items() for task in tasks}
    agent_makespans = {agent: 0 for agent in range(num_agents)}
    task_start_times = {}
    task_finish_times = {}
    last_agent_assignment = {agent: None for agent in range(num_agents)}
    # max_deadline = (math.sqrt(config['map']['width'] ** 2 + config['map']['height'] ** 2) / generator_config['agent_config']['speed']['min'] + generator_config['task_config']['duration']['max']) * config['num_tasks'] * 2 / config['num_agents']
    max_deadline = (math.sqrt(cfg['map']['width'] ** 2 + cfg['map']['height'] ** 2) / cfg['agent_config']['speed']['min'] + cfg['task_config']['duration']['max']) * num_tasks * 2/ num_agents
    for task in order:
        agent_id = task_assignments[task]
        current_time = agent_makespans[agent_id]

        current_agent_position = [
            agents[agent_id]["x"],
            agents[agent_id]["y"]
        ] if last_agent_assignment[agent_id] is None else [
            tasks[last_agent_assignment[agent_id]]["x"],
            tasks[last_agent_assignment[agent_id]]["y"]
        ]

        task_position = [
            tasks[task]["x"],
            tasks[task]["y"]
        ]

        travel_time = distance(current_agent_position, task_position) / agents[agent_id]["speed"]

        task_start_time = max(current_time + travel_time, max([task_finish_times[prereq["prerequisite"]] + prereq["wait_time"] for prereq in order_constraints.get(task, [])], default=0))

        # now we determine the start and end time constraints
        if cfg["task_config"]["time_window_percentage"][0] == cfg["task_config"]["time_window_percentage"][1]:
            time_window_percentage = cfg["task_config"]["time_window_percentage"][0]
        else:
            time_window_percentage = np.random.random() * (cfg["task_config"]["time_window_percentage"][1] - cfg["task_config"]["time_window_percentage"][0]) + cfg["task_config"]["time_window_percentage"][0]
        
        time_window_amount = time_window_percentage * max_deadline
        
        earliest_start_time = task_start_time
        earliest_end_time = task_start_time + duration_lookup[(agent_id, task)]

        earliest_start_time_constraint_possible = earliest_end_time - time_window_amount
        task_start_time_window = random.uniform(earliest_start_time_constraint_possible, max_deadline) 
        task_end_time_window = task_start_time_window + time_window_amount

        if task not in start_window_tasks:
            task_start_time_window = 0
        if task not in end_window_tasks:
            task_end_time_window = max_deadline

        start_time = max(task_start_time, task_start_time_window) # the start time of the task should be the maximum of the calculated start time and the start time window
        task_start_times[task] = start_time
        task_finish_times[task] = start_time + duration_lookup[(agent_id, task)]

        if task_finish_times[task] > max_deadline:
            max_deadline = task_finish_times[task] + 1 # add 1 to ensure that the max_deadline is always greater than the finish time of the last task
        if task_finish_times[task] > task_end_time_window:
            task_end_time_window = task_finish_times[task] + 1 # add 1 to ensure that the end time window is always greater than the finish time of the last task
            # raise ValueError(f"Task {task} finish time {task_finish_times[task]} exceeds end time window {task_end_time_window}")
        agent_makespans[agent_id] = task_finish_times[task]
        last_agent_assignment[agent_id] = task

        tasks[task]["start_time"] = task_start_time_window
        tasks[task]["end_time"] = task_end_time_window
        tasks[task]['prereqs'] = len(order_constraints.get(task, []))
    makespan = max(agent_makespans.values())
    max_deadline = max(2.0 * makespan, max_deadline)  # ensure that the max_deadline is at least twice the makespan
    # 2 decimal places for makespan, best_makespan, worst_makespan, and max_deadline
    print(f"Generated schedule with makespan: {makespan:.2f}, best_makespan: {best_makespan:.2f}, worst_makespan: {worst_makespan:.2f}, max_deadline: {max_deadline:.2f} - id: {output_file.split('.')[0][-5:]}")
    # since we know when each task is schedule to start and finish, we can set the time windows accordingly
    # note that this should add some
    
    ####################################################
    # Output
    ####################################################

    output = {
        "num_agents": num_agents,
        "num_tasks": num_tasks,
        "num_obstacles": 0,
        "max_speed": max(a["speed"] for a in agents),
        "max_deadline": max_deadline,
        "map": cfg["map"],
        "tasks": tasks,
        "agents": agents,
        "durations": durations,
        "wait_time": order_constraints,
        "obstacles": []
    }

    with open(output_file, "w") as f:
        json.dump(output, f, indent=4)
    # print(assignment)
    # convert schedule to the format used by the environment, list of (task_id, agent_id) ordered by start time
    schedule = [(tid, task_assignments[tid]) for tid in sorted(task_start_times, key=task_start_times.get)]
    # print(f"Generated schedule with {len(schedule)} tasks and {num_agents} agents.")
    schedule_file = output_file.replace(".json", "_schedule.json")
    with open(schedule_file, "w") as f:
        f.write(", ".join(f"({t_id}, {a_id})" for t_id, a_id in schedule))

    return schedule

def parse_arguments():
    import argparse

    parser = argparse.ArgumentParser(description="Generate a random scheduling problem instance.")
    # r6_t20
    parser.add_argument("--config_file", default="new_data/problem_r6_t20_s15_f35_tw15_w25_no_capacity_config.json", type=str, help="Path to the configuration file.")
    parser.add_argument("--shared_folder", default="new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first", type=str, help="Path to the output file.")
    # # r6_t40
    # parser.add_argument("--config_file", default="new_data/problem_r6_t40_s15_f35_tw15_w25_no_capacity_config.json", type=str, help="Path to the configuration file.")
    # parser.add_argument("--shared_folder", default="new_data/problem_set_r6_t40_s15_f35_tw15_w25_no_capacity_schedule_first", type=str, help="Path to the output file.")
    # # r12_t80
    # parser.add_argument("--config_file", default="new_data/problem_r12_t80_s15_f35_tw15_w25_no_capacity_config.json", type=str, help="Path to the configuration file.")
    # parser.add_argument("--shared_folder", default="new_data/problem_set_r12_t80_s15_f35_tw15_w25_no_capacity_schedule_first", type=str, help="Path to the output file.")
    # # r48_t1000
    # parser.add_argument("--config_file", default="new_data/problem_r48_t1000_s15_f35_tw15_w25_no_capacity_config.json", type=str, help="Path to the configuration file.")
    # parser.add_argument("--shared_folder", default="new_data/problem_set_r48_t1000_s15_f35_tw15_w25_no_capacity_schedule_first", type=str, help="Path to the output file.")
    
    parser.add_argument("--seed", type=int, default=2000, help="Random seed for reproducibility.")
    parser.add_argument("--start_problem", type=int, default=1, help="Starting index for problem instances.")
    parser.add_argument("--end_problem", type=int, default=250, help="Ending index for problem instances.")
    parser.add_argument("--num_samples", type=int, default=1000, help="Number of random schedules to generate for each problem instance.")

    return parser.parse_args()
if __name__ == "__main__":
    
    args = parse_arguments()
    if args.shared_folder and not os.path.exists(args.shared_folder):
        os.makedirs(args.shared_folder) # make sure the shared folder exists
        
    i = 0
    for problem_index in range(args.start_problem, args.end_problem + 1):
        while True:
            random.seed(args.seed + i)
            
            i += 1
            try:
                # save to the shared folder (e.g., problem_00001.json, problem_00002.json, etc.)
                schedule = main(
                    args.config_file,
                    os.path.join(args.shared_folder, f"problem_{problem_index:05}.json"),
                    args.num_samples
                    )
                break
            except Exception as e:
                print(f"Error generating problem {problem_index} with seed {args.seed + i}: {e}")
