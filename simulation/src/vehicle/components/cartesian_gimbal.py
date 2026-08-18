import torch
import numpy as np

from vehicle.state import S
from vehicle.components.base_component import Component, Wrench
from vehicle.components.motor import Motor
from vehicle.config import LocationConfig, GimbalConfig
from vehicle.domain_randomization import EpisodePerturbation
from utils.math import quat_rotate, quat_inv

class CartesianGimbal(Component):
    def __init__(self, gimbal_config: GimbalConfig, motor: Motor):
        self.tau = gimbal_config.tau
        self.max_deflection = np.deg2rad(gimbal_config.angle_limit_deg)
        gimbal_location = gimbal_config.gimbal_location
        self.motor = motor
        self.gimbal_location = torch.tensor([gimbal_location.x, gimbal_location.y, gimbal_location.z])
        self.clear_perturbation()

    def set_perturbation(self, p: EpisodePerturbation) -> None:
        self.tau_scale = p.gimbal_tau_scale
        self.rate_limit_rad_s = p.gimbal_rate_limit_rad_s
        self.misalign_rad = p.gimbal_misalign_rad
        self.bias_rad = p.gimbal_bias_rad

    def clear_perturbation(self) -> None:
        ident = EpisodePerturbation.identity(1)
        self.tau_scale = ident.gimbal_tau_scale
        self.rate_limit_rad_s = ident.gimbal_rate_limit_rad_s
        self.misalign_rad = ident.gimbal_misalign_rad
        self.bias_rad = ident.gimbal_bias_rad
        
    def get_wrench(self, X: torch.tensor, t: torch.tensor) -> Wrench:
        orientation_quat = X[..., S.ORI]
        gimbal_state = X[..., S.GIMBAL_ANGLE]
        thrust_body = self.get_thrust_body(gimbal_state, t)
        thrust_world = quat_rotate(orientation_quat, thrust_body) 
        
        return Wrench(
            force_world=thrust_world,
            application_point_body=self.gimbal_location.expand(*t.shape[:-1], 3), # (B, 3)
            moment_body=None,
        )
        
    def dynamics(self, gimbal_state, torque_cmd, cg, t):
        moment_arm = torch.abs(self.gimbal_location[2] - cg[..., 2:3])  # L, (B,1)
        inv = 1.0 / (self.motor.get_thrust(t) * moment_arm + 1e-8)      # guard burnout T→0
        gimbal_cmd = torch.stack([
            -torque_cmd[..., 1] * inv[..., 0],   # x_angle (δx) from -τy
            torque_cmd[..., 0] * inv[..., 0],   # y_angle (δy) from  τx
        ], dim=-1)
        gimbal_cmd = torch.clamp(gimbal_cmd, -self.max_deflection, self.max_deflection)
        tau = self.tau * self.tau_scale
        d_delta = (gimbal_cmd - gimbal_state) / tau
        return torch.clamp(d_delta, -self.rate_limit_rad_s, self.rate_limit_rad_s)

    def get_thrust_body(self, gimbal_state: torch.tensor, t: torch.tensor, ):
        thrust_magnitude = self.motor.get_thrust(t) # (B, 1)
        # True nozzle angles: servo state + mount misalignment + null bias
        x_angle = gimbal_state[..., 0] + self.misalign_rad[..., 0] + self.bias_rad[..., 0]
        y_angle = gimbal_state[..., 1] + self.misalign_rad[..., 1] + self.bias_rad[..., 1]
        
        thrust_body = torch.stack([
            torch.sin(x_angle),
            torch.sin(y_angle),
            torch.cos(x_angle) * torch.cos(y_angle),
        ], dim=-1)
        thrust_body = thrust_body / torch.norm(thrust_body, dim=-1, keepdim=True) # (B, 3)
        
        thrust_body = thrust_magnitude * thrust_body
        
        return thrust_body
