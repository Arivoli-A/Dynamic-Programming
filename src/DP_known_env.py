import numpy as np
from tqdm import tqdm
import scipy.linalg as mat

from src import utils

PRECISION = np.float16
INF = np.finfo(PRECISION).max/3
EPS = 0.1 

class DP_key_door:
    def __init__(self,x0,state_range,control_range,T,param):
        self.x0 = x0   #(n,)
        self.state_range = state_range       # Defines minimum and maximum values of each component of state vector [Collection of tuples]
        self.control_range = control_range     # Defines minimum and maximum values of each component of control vector [Collection of tuples]
        self.T = T  # Time horizon
        self.param = param # Parameters of the environment
        self.value = 0  # Value function matrix to be updated after backward path
        self.policy = 0 # Optimal policy matrix to be updated after backward path
        
    def state(self,x,u): # State transition function
        # x :(N,4); u : (M,1), x_next : (N,M,4)   
        if x.ndim == 1:
            u = u.item()
            x_next = np.zeros_like(x,dtype=PRECISION)
            x_next[0] = x[0] - (u==0)*np.sin(np.pi*x[2]/2) # x
            x_next[1] = x[1] - (u==0)*np.cos(np.pi*x[2]/2) # y
            x_next[2] = np.mod(x[2] + (u==1) - (u==-1),4)  # z
            x_next[3] = np.maximum(x[3], (u==2)*(mat.norm(np.array([x[0] - np.sin(np.pi*x[2]/2),x[1] - np.cos(np.pi*x[2]/2)]) - self.param['key']) <= EPS))

            for i in np.arange(0,self.param['door'].shape[0]):
                if(np.any(np.isnan(self.param['door'][i]))):
                    continue
                else: 
                    x_next[4+i] = np.maximum(x[4+i],(u==-2)*(mat.norm(np.array([x[0] - np.sin(np.pi*x[2]/2),x[1] - np.cos(np.pi*x[2]/2)]) - self.param['door'][i]) <= EPS)*(x[3]==1))
        
        else: 
            x_next = np.broadcast_to(x[:, None, :], (x.shape[0], u.shape[0], x.shape[-1])).copy() #(N,M,4)
            
            #x_next[:,:,0] = x_grid[:,:,0] - (u_grid==0)*np.sin(np.pi*x_grid[:,:,2]/2) # x - OLD 

            x_next[:,2,0] = x[:,0] - np.sin(np.pi*x[:,2]/2) # x : For all combinations of state action 2 (MF) is taken

            x_next[:,2,1] = x[:,1] - np.cos(np.pi*x[:,2]/2) # y : For all combinations of state action 2 (MF) is taken

            x_next[:,1,2] = np.mod(x[:,2] - 1 ,4) # z : For all combinations of state action 1 (TR) is taken

            x_next[:,3,2] = np.mod(x[:,2] + 1 ,4) # z : For all combinations of state action 3 (TL) is taken

            not_curr_key = mat.norm(x[:, :2] - self.param['key'], axis=-1) > EPS # Agent is not currently at the key
            next_key = mat.norm(x_next[:, 2, :2] - self.param['key'], axis=-1) <= EPS # Agent will be at the key after transition (MF transition)
            pickup = not_curr_key & next_key  # Pickup condition: agent takes pickup action, wasn't already at key, and ends up at key

            x_next[:, 4, 3] = np.maximum(x[:, 3], pickup) # k : For all combinations of state action 4 (PK) is taken

            for i in np.arange(0,self.param['door'].shape[0]):
                
                if(np.any(np.isnan(self.param['door'][i]))):
                    continue
                else: 
                    next_door = mat.norm(x_next[:, 2, :2] - self.param['door'][i], axis=-1) <= EPS # Agent will be at the door after transition (MF transition)

                    not_curr_door = mat.norm(x[:, :2] - self.param['door'][i], axis=-1) > EPS # Agent is not currently at the key

                    unlock = not_curr_door & next_door & (x[:,3]==1)  # unlock condition: agent takes unlock door action, wasn't already at door, and ends up at door and has key at the present. 

                    x_next[:,0,4+i] = np.maximum(x[:,4+i], unlock)


        return x_next
        
    def cost(self,t,x,x_nxt=None,u=None): # Stage and terminal cost function
        
        N = x.shape[0]
        

        if (t == self.T) & (u is None): # Terminal cost

            # X : (N,4) , output (N,) # Calculating Manhattan Distance

            cost = mat.norm(x[:,:2]-self.param['goal'],ord=1,axis=1)

            return cost

        else:  # Stage cost
            
            M = u.shape[0]
            
            # x : (N,4), x_nxt : (N,M,4), u : (M,1), output : (N,M)
            cost = np.ones((N,M),dtype=PRECISION)

            idx_goal = mat.norm(x[:,:2] - self.param['goal'],axis=1)<=EPS

            cost[idx_goal,:] = 0 # There is no cost once the goal state is reached

            idx_wall_curr = np.zeros(N, dtype=bool)
            idx_wall_nxt = np.zeros(N, dtype=bool)

            # Check walls constraint
            for wall in self.param['wall']:
                idx_wall_curr  = idx_wall_curr | (mat.norm(x[:, :2] - wall,axis=1) <= EPS) # Part 1 : Agent must not be in the wall in all the combinations of state. 

                idx_wall_nxt = idx_wall_nxt | (mat.norm(x_nxt[:, 2, :2] - wall,axis=1) <= EPS) # Part 2 : Due to action, the agent must not go inside wall.  (2N -> 3N corresponds to (0) MF command [-2,2])
            
            cost[idx_wall_curr,:] = INF # Infinite cost if agent is in a wall.
            cost[idx_wall_nxt,2] = INF # Infinite cost if agent tries to go through wall.

            idx_door_curr = np.zeros(N, dtype=bool)
            idx_door_nxt = np.zeros(N, dtype=bool)

            # Check door constraint
            # for door, lock in  zip(self.param['door'], self.param['lock']):
            for i in np.arange(0,self.param['door'].shape[0]):
                
                if(np.any(np.isnan(self.param['door'][i]))):
                    continue
                else:
                    idx_door_curr  = idx_door_curr | ((mat.norm(x[:, :2] - self.param['door'][i], axis=1) <= EPS)&(x[:,4+i]==0))#&(x[:, 3]==0)) # Part 1 : Agent must not be in the door if it is locked and agent doesnt have key. The key condition is removed as it says if key is present agent can move irrespective of lock condition of door.

                    idx_door_nxt = idx_door_nxt | ((mat.norm(x_nxt[:, 0,:2] - wall, axis=1) <= EPS)&(x[:,4+i]==0))#&(x[:, 3]==0))# Part 2 : Due to action, the agent must not go inside locked door without key.  
            
            cost[idx_door_curr,:] = INF # Infinite cost if agent is in a locked door without key.
            cost[idx_door_nxt,0] = INF # Infinite cost if agent tries to go through locked door without key.

        return cost

    
    def backward(self):
        
        X = self.create_grid(self.state_range)         # shape: (*state_shape, dx)
        U = self.create_grid(self.control_range)       # shape: (*control_shape, du)

        dx = X.shape[-1]                               # number of state dimensions
        du = U.shape[-1]                               # number of control dimensions
        state_shape = X.shape[:-1]                     # (S_1, S_2, ..., S_d)
        control_shape = U.shape[:-1]                   # (C_1, C_2, ..., C_k)
        N = np.prod(state_shape)                       # total number of state grid points
        M = np.prod(control_shape)                     # total number of control grid points
        
        value = np.zeros((self.T+1,*state_shape),dtype = PRECISION)
        policy = np.zeros((self.T,*state_shape,du),dtype = PRECISION)  # This unpacks the num_state and appends it to the first dimension T, resulting in a shape like (T, X.shape[0], X.shape[1], ...)

        X_flat = X.reshape(-1, dx)                     # shape: (N, dx)
        U_flat = U.reshape(-1, du)                     # shape: (M, du)
        
        # Apply all controls to all states → shape: (N, M)
        X_next = self.state(X_flat,U_flat)   # shape: (N, M, dx) It is done as here it is time independent. 

        # Get grid indices of x_next (vectorized)
        idx_next = self.get_index(self.state_range, X_next.reshape(-1,dx))  # returns tuple of arrays
        
        # Terminal cost
        value[self.T,:] = self.cost(self.T,X_flat).reshape(*state_shape)

        for t in tqdm(range(self.T-1,-1,-1), desc="Progress", unit="time step",colour='green'):
            
                                                             
            # Compute value function at next states
            future_value = value[t + 1][idx_next].reshape(N,M)  # shape: (N, M)

            # Compute stage cost
            stage_cost = self.cost(
                t,                                         
                X_flat,     # shape: (N, dx)
                X_next,     # shape: (N, M, dx)
                U_flat      # shape: (M, du)
            )               # output shape: (N, M)

            # Total cost-to-go
            total_cost = stage_cost + future_value                   # shape: (N, M)

            # Find best control
            best_idx = np.argmin(total_cost, axis=1)                 # shape: (N,) - if have multiple same value the index with lowest magnitude is choses (i.e 0)
            best_cost = np.min(total_cost, axis=1)                   # shape: (N,)
            best_u = U_flat[best_idx]                                # shape: (N, du)

            # Reshape back to grid
            value[t] = best_cost.reshape(*state_shape)               # shape: (*state_shape)
            policy[t] = best_u.reshape(*state_shape, du)             # shape: (*state_shape, du)

        self.value = value                   # shape: (T+1, *state_shape)
        self.policy = policy                 # shape: (T, *state_shape, du)

    def forward(self,x0):
        
        opt_policy = []
        opt_state = [x0]

        idx = self.get_index(self.state_range, opt_state[-1])
        opt_value = self.value[0][idx]   # Optimal value function when started from state x0

        for t in tqdm(range(0,self.T), desc="Progress", unit="time step",colour='green'):
            
            idx = self.get_index(self.state_range, opt_state[-1])
            opt_policy.append(self.policy[t][idx])
            opt_state.append(self.state(opt_state[-1],opt_policy[-1]))

        return opt_policy, opt_state, opt_value
            
  
    def create_grid(self,input):
        """
        Create a grid of all combinations of state values within specified (min, max, delta) ranges.

        Args:
            state_range: List of (min, max, delta) tuples for each dimension.

        Returns:
            A NumPy array of shape (*grid_shape, D), where D is number of dimensions,
            and each element is a coordinate [x1, x2, ..., xn].
        """
        axes = [np.arange(start, end + d, d, dtype = PRECISION) for start, end, d in input]
        mesh = np.meshgrid(*axes, indexing='ij')
        grid = np.stack(mesh, axis=-1)  # shape: (*grid_shape, D)

        return grid
    
    def get_index(self, range_input, x):
        """
        Convert batch of state values to index coordinates on grid.

        Args:
            x: np.ndarray of shape (K, D), where D is the number of state dimensions.

        Returns:
            A tuple of integer arrays (i1, i2, ..., iD) for advanced indexing.
        """
        # Convert self.state_range to a numpy array of shape (D, 3)
        range_inp = np.array(range_input)  # shape: (D, 3)
        
        # Extract mins, deltas, and calculate shape 
        mins = range_inp[:, 0]  # shape: (D,)
        deltas = range_inp [:, 2]  # shape: (D,)
        shape = ((range_inp [:, 1] - mins) / deltas + 1).astype(int)  # shape: (D,)

        x = np.atleast_2d(x)  # Ensure x is 2D: (K, D)

        # Calculate the zero-based indices
        idx = np.round((x - mins) / deltas).astype(int)  # shape: (K, D)

        # Clip indices to stay within bounds
        for d in range(len(shape)):
            idx[:, d] = np.clip(idx[:, d], 0, shape[d] - 1)

        return tuple(idx.T)  # returns (i1, i2, ..., iD) for advanced indexing


def ocp_solve(env_ind, Th = 9):
    
    '''
    MF = 0  # Move Forward 0
    TL = 1  # Turn Left 1 
    TR = 2  # Turn Right -1 
    PK = 3  # Pickup Key 2 
    UD = 4  # Unlock Door -2 
    '''

    # Mapping from sequence values to custom indices
    action_map = {
        0: 0,   # MF
        1: 1,   # TL
        -1: 2,   # TR
        2: 3,   # PK
        -2: 4    # UD
    }
    
    env_param, st_range, ctl_range, x0 = utils.build_known_env_from_config(map_list_ind = env_ind)

    env_obj = DP_key_door(x0 = x0, state_range = st_range, control_range = ctl_range, T = Th, param = env_param)

    env_obj.backward()

    opt_policy, opt_state, opt_value = env_obj.forward(env_obj.x0) 

    mapped_seq = [action_map[u.item()] for u in opt_policy]

    return env_obj, mapped_seq, opt_value
