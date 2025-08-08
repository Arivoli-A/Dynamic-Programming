import os
import numpy as np
import gymnasium as gym
import pickle
import matplotlib.pyplot as plt
import imageio
import random

from minigrid.core.world_object import Goal, Key, Door


from src import create_env

MF = 0  # Move Forward
TL = 1  # Turn Left
TR = 2  # Turn Right
PK = 3  # Pickup Key
UD = 4  # Unlock Door


PRECISION = np.float16



def step_cost(action):
    # You should implement the stage cost by yourself
    # Feel free to use it or not
    # ************************************************
    return 0  # the cost of action


def step(env, action):
    """
    Take Action
    ----------------------------------
    actions:
        0 # Move forward (MF)
        1 # Turn left (TL)
        2 # Turn right (TR)
        3 # Pickup the key (PK)
        4 # Unlock the door (UD)
    """
    actions = {
        0: env.unwrapped.actions.forward,
        1: env.unwrapped.actions.left,
        2: env.unwrapped.actions.right,
        3: env.unwrapped.actions.pickup,
        4: env.unwrapped.actions.toggle,
    }

    (obs, reward, terminated, truncated, info) = env.step(actions[action])
    return step_cost(action), terminated


def generate_random_env(seed, task):
    """
    Generate a random environment for testing
    -----------------------------------------
    seed:
        A Positive Integer,
        the same seed always produces the same environment
    task:
        'MiniGrid-DoorKey-5x5-v0'
        'MiniGrid-DoorKey-6x6-v0'
        'MiniGrid-DoorKey-8x8-v0'
    """
    if seed < 0:
        seed = np.random.randint(50)
    env = gym.make(task, render_mode="rgb_array")
    env.reset(seed=seed)
    return env


def load_env(path):
    """
    Load Environments
    ---------------------------------------------
    Returns:
        gym-environment, info
    """
    with open(path, "rb") as f:
        env = pickle.load(f)

    info = {
        "height": env.unwrapped.height, 
        "width": env.unwrapped.width, 
        "init_agent_pos": env.unwrapped.agent_pos, 
        "init_agent_dir": env.unwrapped.dir_vec,
    }

    for i in range(env.unwrapped.height):
        for j in range(env.unwrapped.width):
            if isinstance(env.unwrapped.grid.get(j, i), Key):
                info["key_pos"] = np.array([j, i])
            elif isinstance(env.unwrapped.grid.get(j, i), Door):
                info["door_pos"] = np.array([j, i])
            elif isinstance(env.unwrapped.grid.get(j, i), Goal):
                info["goal_pos"] = np.array([j, i])

    return env, info


def load_random_env(env_folder):
    """
    Load a random DoorKey environment
    ---------------------------------------------
    Returns:
        gym-environment, info
    """
    env_list = [os.path.join(env_folder, env_file) for env_file in os.listdir(env_folder) if env_file.endswith(".env")]
    env_path = random.choice(env_list)
    with open(env_path, "rb") as f:
        env = pickle.load(f)

    info = {
        "height": env.unwrapped.height,
        "width": env.unwrapped.width,
        "init_agent_pos": env.unwrapped.agent_pos,
        "init_agent_dir": env.unwrapped.dir_vec,
        "door_pos": [],
        "door_open": [],
    }

    for i in range(env.unwrapped.height):
        for j in range(env.unwrapped.width):
            if isinstance(env.grid.get(j, i), Key):
                info["key_pos"] = np.array([j, i])
            elif isinstance(env.grid.get(j, i), Door):
                info["door_pos"].append(np.array([j, i]))
                if env.grid.get(j, i).is_open:
                    info["door_open"].append(True)
                else:
                    info["door_open"].append(False)
            elif isinstance(env.grid.get(j, i), Goal):
                info["goal_pos"] = np.array([j, i])

    return env, info, env_path


def save_env(env, path):
    with open(path, "wb") as f:
        pickle.dump(env, f)


def plot_env(env):
    """
    Plot current environment
    ----------------------------------
    """
    img = env.render()
    plt.figure()
    plt.imshow(img)
    plt.show()


def draw_gif_from_seq(seq, env, path="./gif/doorkey.gif"):
    """
    Save gif with a given action sequence
    ----------------------------------------
    seq:
        Action sequence, e.g [0,0,0,0] or [MF, MF, MF, MF]

    env:
        The doorkey environment
    """
    with imageio.get_writer(path, mode="I", duration=0.8) as writer:
        img = env.render()
        writer.append_data(img)
        for act in seq:
            step(env, act)
            img = env.render()
            writer.append_data(img)
    print(f"GIF is written to {path}")
    return
    
def build_known_env_from_config(map_list_ind):
    known_env = list(create_env.known_map_configs.keys())

    config = create_env.known_map_configs[known_env[map_list_ind]]
    layout = config['layout']
    size = config['size']
    agent_dir = config['agent_init_direction']
    

    WALL = 0
    FLOOR = 1
    KEY = 2
    AGENT = 3
    DOOR = 4
    GOAL = 5

    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3

    # Parse layout for object locations
    key_pos = np.flip(np.argwhere(layout == KEY)[0]) + 1 # +1 due to wall, flipping to accodomate for my definition
    agent_pos = np.flip(np.argwhere(layout == AGENT)[0]) + 1
    goal_pos = np.flip(np.argwhere(layout == GOAL)[0]) + 1
    door_positions = np.flip(np.argwhere(layout == DOOR), axis=1) + 1
    wall_positions = np.flip(np.argwhere(layout == WALL), axis=1) + 1

    # Create full door array with np.nan padding for missing doors
    max_doors = 2  
    door_array = np.full((max_doors, 2), np.nan, dtype=PRECISION)
    for i, pos in enumerate(door_positions):
        door_array[i] = pos.astype(PRECISION)
    
    # Build environment parameters
    env_param = {
        'key': key_pos.astype(PRECISION),
        'goal': goal_pos.astype(PRECISION),
        'wall': wall_positions.astype(PRECISION),
        'door': door_array
    }

    # Compute limits
    x_max = size - 2  # [1, size-2]
    y_max = size - 2
    z_max = 3         # directions: 0-3
    k_max = 1         # key possession: 0/1
    d1_max = 1         # door states: 0/1 
    d2_max = 0         # door states: 0/1 
    
    st_range = [(1, x_max, 1),  # x
                (1, y_max, 1),  # y
                (0, z_max, 1),  # direction
                (0, k_max, 1),  # key
                (0, d1_max, 1),  # door1
                (0, d2_max, 1)]  # door2 

    ctl_range = [(-2, 2, 1)]    # actions


    # Initial state vector: x, y, direction, has_key, door1, door2
    num_doors = 2
    x0 = np.zeros(4 + num_doors, dtype=PRECISION)
    x0[0] = agent_pos[0]  # x position
    x0[1] = agent_pos[1]  # y position
    x0[2] = 3 - agent_dir  # direction
    x0[3] = 0  # has_key = 0
    x0[4:] = 0  # all doors initially locked

    return env_param, st_range, ctl_range, x0

def visualize(case, env_key, action_seq, env_index):
    # case : 'known_env', 'random_env'
    env_path = f'./src/envs/{case}s/{env_key[env_index]}.env'
    
    gym_env, info = load_env(path = env_path)
    
    gif_folder = f'./gif/{case}'
    os.makedirs(gif_folder, exist_ok=True)

    gif_path = f'{gif_folder}/{env_key[env_index]}.gif'
    draw_gif_from_seq(seq = action_seq, env = gym_env, path=gif_path)   


def build_random_env_from_config(map_list_ind):
    env_path = './src/envs/random_envs/DoorKey-10x10-'+str(map_list_ind)+'.env'
    _, info = load_env(path = env_path)

    size = 10
    agent_dir = 0
    


    WALL = 0
    FLOOR = 1
    KEY = 2
    AGENT = 3
    DOOR = 4
    GOAL = 5

    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3

    # Parse layout for object locations
    key_pos = info['key_pos'] 
    goal_pos = info['goal_pos']
    door_positions = np.array([[5,3],[5,7]])
    wall_positions = np.array([[5,1],[5,2],[5,4],[5,5],[5,6],[5,8]],dtype = PRECISION)

    # Create full door array with np.nan padding for missing doors
    max_doors = 2  
    door_array = np.full((max_doors, 2), np.nan, dtype=PRECISION)
    for i, pos in enumerate(door_positions):
        door_array[i] = pos.astype(PRECISION)
    
    # Build environment parameters
    env_param = {
        'key': key_pos.astype(PRECISION),
        'goal': goal_pos.astype(PRECISION),
        'wall': wall_positions.astype(PRECISION),
        'door': door_array
    }

    # Compute limits
    x_max = size - 3  # [1, size-2]
    y_max = size - 2
    z_max = 3         # directions: 0-3
    k_max = 1         # key possession: 0/1
    d1_max = 1         # door states: 0/1 
    d2_max = 1         # door states: 0/1 
    xg = np.array([6,7])
    yg = np.array([1,3,6])
    xk = np.array([1,2])
    yk = np.array([2,3,6])


    st_range = [(1, x_max, 1),  # x
                (1, y_max, 1),  # y
                (0, z_max, 1),  # direction
                (0, k_max, 1),  # key
                (0, d1_max, 1),  # door1
                (0, d2_max, 1)]  # door2 

    ctl_range = [(-2, 2, 1)]    # actions

    env_range = [xg,yg,xk,yk]

    # Initial state vector: x, y, direction, has_key, door1, door2
    num_doors = 2
    x0 = np.zeros(10, dtype=PRECISION)
    x0[0] = 4  # x position
    x0[1] = 8  # y position
    x0[2] = agent_dir  # direction
    x0[3] = 0  # has_key = 0
    x0[4] = int((np.mod(map_list_ind,4) == 1 ) | (np.mod(map_list_ind,4) == 2 ))  # all doors initially locked
    x0[5] = int((np.mod(map_list_ind,4) == 1 ) | (np.mod(map_list_ind,4) == 3 ))
    x0[6] = goal_pos[0]
    x0[7] = goal_pos[1]
    x0[8] = key_pos[0]
    x0[9] = key_pos[1]

    return env_param, st_range, env_range, ctl_range, x0

