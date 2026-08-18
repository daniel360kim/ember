import torch
import numpy as np

from vehicle.state import S
from vehicle.components.base_component import Component, Wrench
from vehicle.config import NoseConeConfig, BodyTubeConfig, AeroConfig, LocationConfig
from vehicle.domain_randomization import EpisodePerturbation
from utils.math import quat_rotate


class Aero(Component):
    def __init__(self, 
                 aero: AeroConfig,
                 nose_cone_config: NoseConeConfig, body_tube_config: BodyTubeConfig,
                 cp: LocationConfig,
                 ):
        self.aero_config = aero
        self.nose_cone_config = nose_cone_config
        self.body_tube_config = body_tube_config
        
        self.cp = torch.tensor([cp.x, cp.y, cp.z])
        self.ref_area = np.pi * nose_cone_config.radius ** 2 # for normal force calculation
        
        self.aoa_warned = False # printed a warning if aoa is greater than approximation threshold
        self.clear_perturbation()

    def set_perturbation(self, p: EpisodePerturbation) -> None:
        self.wind_world = p.wind_world
        self.density_scale = p.aero_density_scale
        self.drag_scale = p.aero_drag_scale
        self.normal_scale = p.aero_normal_scale
        self.damping_scale = p.aero_damping_scale

    def clear_perturbation(self) -> None:
        ident = EpisodePerturbation.identity(1)
        self.wind_world = ident.wind_world
        self.density_scale = ident.aero_density_scale
        self.drag_scale = ident.aero_drag_scale
        self.normal_scale = ident.aero_normal_scale
        self.damping_scale = ident.aero_damping_scale

    def _air_density(self) -> torch.Tensor:
        return self.aero_config.air_density * self.density_scale
        
    def get_wrench(self, X: torch.tensor, t: torch.tensor) -> Wrench:
        orientation_quat = X[..., S.ORI]
        # Air-relative velocity (inertial velocity minus wind)
        velocity = X[..., S.VEL] - self.wind_world
        angular_vel = X[..., S.ANG_VEL]
        
        # Get unit body axis vector
        up = torch.tensor([0., 0, 1.]).expand(*orientation_quat.shape[:-1], 3)
        b_hat = quat_rotate(orientation_quat, up)
        
        # Get speed and unit velocity vector
        speed = torch.norm(velocity, dim=-1, keepdim=True)
        v_hat = velocity / (speed + 1e-8)
        
        # Get net force in world frame
        drag_force = self._get_drag_force(b_hat, v_hat, speed, t)
        normal_force = self._get_normal_force(b_hat, v_hat, speed, t)
        net_force = drag_force + normal_force
        
        # Damping from aero forces
        damping_moment = self._get_damping_torque(angular_vel=angular_vel, speed=speed)
        
        return Wrench(
            force_world=net_force,
            application_point_body=self.cp.expand(*t.shape[:-1], 3), # Aero forces applied to CP
            moment_body=damping_moment,
        )
        
    def _get_drag_force(self, b_hat: torch.tensor, v_hat: torch.tensor, speed: torch.tensor, t: torch.tensor) -> torch.tensor:
        area = self._get_cross_sectional_area(b_hat, v_hat)
        cd = self.aero_config.drag_coeff * self.drag_scale
        return -0.5 * self._air_density() * cd * speed**2 * area * v_hat
    
    def _get_normal_force(self, b_hat: torch.tensor, v_hat: torch.tensor, speed: torch.tensor, t: torch.tensor) -> torch.tensor:
        normal = b_hat - torch.sum(b_hat * v_hat, dim=-1, keepdim=True) * v_hat
        angle_of_attack = self._get_angle_of_attack(b_hat, v_hat)
        
        # When vel = 0, angle of attack is 90 deg, so we also gate on speed.
        # Both terms are per-sample (B, 1); reduce with torch.any so the guard is
        # a scalar and stays valid for batched rollouts.
        out_of_range = (angle_of_attack > np.deg2rad(15.0)) & (speed > 5)
        if not self.aoa_warned and torch.any(out_of_range):
            print("Warning: angle of attack greater than 15 violates Barrowman approximation")
            self.aoa_warned = True

        cn = self.aero_config.normal_force_coeff * self.normal_scale
        return 0.5 * self._air_density() * speed**2 * self.ref_area * cn * normal
        
    
    def _get_damping_torque(self, angular_vel: torch.tensor, speed: torch.tensor):
        ang_vel_perp = angular_vel * torch.tensor([1., 1., 0.], device=angular_vel.device)
        ref_length = (2 * self.body_tube_config.radius)**2 # diameter^2
        c_damp = self.aero_config.pitch_damping_coeff * self.damping_scale
        return -0.25 * self._air_density() * speed * self.ref_area * ref_length * c_damp * ang_vel_perp
        
    def _get_angle_of_attack(self, b_hat: torch.tensor, v_hat: torch.tensor) -> torch.tensor:
        # Prevent gradient explosion at end points of arccos 
        return torch.arccos(torch.clamp(torch.sum(b_hat * v_hat, dim=-1, keepdim=True), min=-1.0 + 1e-6, max=1.0 - 1e-6))
    
    def _get_cross_sectional_area(self, b_hat: torch.tensor, v_hat: torch.tensor) -> torch.tensor:
        # Prevent gradient explosion at end points of arccos 
        angle_of_attack = self._get_angle_of_attack(b_hat, v_hat)
        
        body_tube_projection = 2.0 * self.body_tube_config.radius * self.body_tube_config.length * torch.sin(angle_of_attack)
        
        end_cap_projection_low = np.pi * self.nose_cone_config.radius**2 * torch.cos(angle_of_attack)
        end_cap_projection_high = self.nose_cone_config.radius * self.nose_cone_config.length * torch.sin(angle_of_attack)
        
        threshold = np.atan(np.pi * self.nose_cone_config.radius / self.nose_cone_config.length)
        
        end_cap_projection = torch.where(angle_of_attack <= threshold, end_cap_projection_low, end_cap_projection_high)
        
        return body_tube_projection + end_cap_projection
