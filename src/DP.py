import numpy as np
from tqdm import tqdm

class DP:
    def __init__(self,x0,state_range,control_range,T):
        self.x0 = x0   #(n,)
        self.state_range = state_range       # Defines minimum and maximum values of each component of state vector [Collection of tuples]
        self.control_range = control_range     # Defines minimum and maximum values of each component of control vector [Collection of tuples]
        self.T = T  # Time horizon
        self.value = 0  # Value function matrix to be updated after backward path
        self.policy = 0 # Optimal policy matrix to be updated after backward path
        
    def state(self,x,u): # State transition function
        # x :(N,); u : (M,2), x_next : (N,M) 
        x_next = np.stack([x, np.ones_like(x)], axis=1)@u.T  
        return x_next
        
    def cost(self,t,x,u=None): # Stage and terminal cost function
        
        if (t == self.T) & (u is None): # Terminal cost
            return x 
        else:  # Stage cost
            return np.sum(u**2, axis=-1)

    
    def backward(self):
        
        X = self.create_grid(self.state_range)        # shape: (*state_shape, dx)
        U = self.create_grid(self.control_range)      # shape: (*control_shape, du)

        dx = X.shape[-1]                               # number of state dimensions
        du = U.shape[-1]                               # number of control dimensions
        state_shape = X.shape[:-1]                     # (S_1, S_2, ..., S_d)
        control_shape = U.shape[:-1]                   # (C_1, C_2, ..., C_k)
        N = np.prod(state_shape)                       # total number of state grid points
        M = np.prod(control_shape)                     # total number of control grid points
        
        value = np.zeros((self.T+1,*state_shape),dtype = np.float16)
        policy = np.zeros((self.T,*state_shape,du),dtype = np.float16)  # This unpacks the num_state and appends it to the first dimension T, resulting in a shape like (T, X.shape[0], X.shape[1], ...)

        X_flat = X.reshape(-1, dx)                     # shape: (N, dx)
        U_flat = U.reshape(-1, du)                     # shape: (M, du)

        x_b = np.broadcast_to(X_flat[:, None, :], (N, M, dx)).reshape(-1, dx)  # shape: (N*M, dx)
        u_b = np.broadcast_to(U_flat[None, :, :], (N, M, du)).reshape(-1, du)  # shape: (N*M, du)

        x_b = x_b.reshape(-1)
        X = X.reshape(-1)
        
        
        # Terminal cost
        value[self.T,:] = self.cost(self.T,X)

        for t in tqdm(range(self.T-1,-1,-1), desc="Progress", unit="time step",colour='green'):
            
            # Apply all controls to all states → shape: (N, M)
            X_next = self.state(X,U_flat)   # shape: (N*M, dx)

            # Get grid indices of x_next (vectorized)
            idx_next = self.get_index(self.state_range, X_next.reshape(-1,1))  # returns tuple of arrays
                                                             
            # Compute value function at next states
            future_value = value[t + 1][idx_next].reshape(N,M)  # shape: (N, M)

            # Compute stage cost
            stage_cost = self.cost(
                t,                                         
                x_b, #X_flat[:, None, :],            # shape: (N, 1, dx)
                u_b.reshape((N,M,du))  #U_flat[None, :, :]             # shape: (1, M, du)
            )                                  # output shape: (N, M)

            # Total cost-to-go
            total_cost = stage_cost + future_value                   # shape: (N, M)

            # Find best control
            best_idx = np.argmin(total_cost, axis=1)                 # shape: (N,)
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
            opt_state.append(self.state(opt_state[-1],opt_policy[-1]).reshape(-1))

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
        axes = [np.arange(start, end + d, d, dtype = np.float16) for start, end, d in input]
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
