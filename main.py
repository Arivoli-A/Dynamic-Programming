import numpy as np

from minigrid.envs.doorkey import DoorKeyEnv
from gymnasium.envs.registration import register

from src import create_env, utils
from src.DP import DP
from src.DP_known_env import DP_key_door, ocp_solve
from src.DP_random_env import DP_key_door_random, ocp_random_solve

PRECISION = np.float16
INF = np.finfo(PRECISION).max/3
EPS = 0.1 
save = False

def fwd(x0, problem):
    # opt_policy, opt_state, opt_value for different intial state
    
    opt_policy, opt_state, opt_value = problem.forward(np.array([x0]))
    print('Initial state : ', x0)
    print('Optimal value function : ', opt_value)
    print('Optimal policy : ', opt_policy)
    print('Optimal states : ', opt_state)
    print('\n')

    return opt_policy, opt_state, opt_value

def example():
    st_range = [(-2,2,0.01)]
    ctl_range = [(-2,2,0.01),(-2,2,0.01)]
    T_h = 2
    example = DP(x0 = 5,state_range = st_range, control_range = ctl_range,T = T_h)

    # Backward pass in DP
    example.backward()
    print('\n')
    for x0 in [0, np.sqrt(3)]:
        fwd(x0, example)

def known_env_DP(save_sol = save):

    known_env_list = list(create_env.known_map_configs.keys())

    solution = []
    optimal_seq = []
    optimal_value_fn = []

    for i in range(len(known_env_list)):
        env_obj, mapped_seq, opt_value  =  ocp_solve(env_ind = i, Th = 40)
        utils.visualize('known_env', known_env_list, mapped_seq, i)

        solution.append(env_obj)
        optimal_seq.append(mapped_seq)
        optimal_value_fn.append(opt_value)

    if save_sol: 
        with open('ocp_solutions.pkl', 'wb') as f:
            pickle.dump({
                'solution': solution,
                'optimal_seq': optimal_seq,
                'optimal_value_fn': optimal_value_fn
            }, f)

    seq_map = {
        0: 'MF',  # Move Forward
        1: 'TL',  # Turn Left
        2: 'TR',  # Turn Right
        3: 'PK',  # Pick Key
        4: 'UD'   # Unlock Door
    }

    # Print solution 

    for i in range(len(known_env_list)):
        print(known_env_list[i],' : ',[seq_map[a] for a in optimal_seq[i]])

def random_env_DP(save_sol = save):
    random_env = 23
    env_param, st_range, env_range, ctl_range, x0 = utils.build_random_env_from_config(map_list_ind = random_env)
    env_obj_final = DP_key_door_random(x0 = x0, state_range = st_range, control_range = ctl_range, T = 20, env_range = env_range, param = env_param)
    env_obj_final.backward()

    solution_rand = []
    optimal_seq_rand = []
    optimal_value_fn_rand = []

    env_key = ['DoorKey-10x10-'+str(index) for index in range(37)]
    for i in range(1,37):
        print(i)
        mapped_seq, opt_value  =  ocp_random_solve(env_ind = i, env_obj = env_obj_final)
        utils.visualize('random_env', env_key, mapped_seq, i)
        optimal_seq_rand.append(mapped_seq)
        optimal_value_fn_rand.append(opt_value)

    if save_sol : 
        with open('ocp_solutions_rand.pkl', 'wb') as f:
            pickle.dump({
                'solution': env_obj_final,
                'optimal_seq': optimal_seq_rand,
                'optimal_value_fn': optimal_value_fn_rand
            }, f)


class DoorKey10x10Env(DoorKeyEnv):
    def __init__(self, **kwargs):
        super().__init__(size=10, **kwargs)



if __name__ == "__main__":
    
    register(
    id='MiniGrid-DoorKey-10x10-v0',
    entry_point='__main__:DoorKey10x10Env')
    
    example()
    known_env_DP()
    random_env_DP()
    