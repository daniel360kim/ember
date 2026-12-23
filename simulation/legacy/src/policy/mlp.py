import torch.nn as nn
import torch

from vehicle.state import S
from utils.math import quat_mul, quat_inv, normalize_quat

class MLP(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, max_output):
        super().__init__()
        self.max_output = max_output
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        
    def reset(self):
        pass
    def bound_tanh(x, min_val, max_val):
        midpoint = (max_val + min_val) / 2.0
        half_range = (max_val - min_val) / 2.0
        return midpoint + half_range * torch.tanh(x)
        
    def forward(self, X, setpoint):
        q  = normalize_quat(X[..., S.ORI])
        w_b = X[..., S.ANG_VEL]
        setpoint = normalize_quat(setpoint.expand(*q.shape[:-1], 4))
        

        q_error = quat_mul(quat_inv(q), setpoint)                       # body-frame error  (#2)
        q_error = q_error * torch.where(q_error[..., 3:4] < 0, -1., 1.) # shortest path     (#1)
        error   = q_error[..., :2]
        
        input = torch.cat([error, X[..., S.ANG_VEL]], dim=-1)
        output = self.network(input)
        return self.max_output * torch.tanh(output) # scale and limit to bounds
        
        