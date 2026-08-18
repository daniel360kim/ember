import torch
import numpy as np

from vehicle.rigid_body import Derivative, RigidBody
from vehicle.base_vehicle import BaseVehicle
from vehicle.components.cartesian_gimbal import CartesianGimbal
from vehicle.components.motor import Motor
from vehicle.components.aero import Aero
from vehicle.config import VehicleConfig
from vehicle.domain_randomization import EpisodePerturbation
from vehicle.state import S
from vehicle.mass_properties import MassProperties
from utils.math import quat_deriv, quat_rotate, quat_inv



class Atlas(BaseVehicle):
    def __init__(self, mass_properties: MassProperties, gimbal: CartesianGimbal, aero: Aero):
        super().__init__()
        
        self.gimbal = gimbal
        self.aero = aero
        
        self.mass_properties = mass_properties

    def set_perturbation(self, p: EpisodePerturbation) -> None:
        """Apply an episode-level domain-randomization sample to all subsystems."""
        self.gimbal.set_perturbation(p)
        self.gimbal.motor.set_perturbation(p)
        self.aero.set_perturbation(p)
        self.mass_properties.set_perturbation(p)

    def clear_perturbation(self) -> None:
        """Restore nominal (identity) plant parameters."""
        self.gimbal.clear_perturbation()
        self.gimbal.motor.clear_perturbation()
        self.aero.clear_perturbation()
        self.mass_properties.clear_perturbation()
        
    def dynamics(self, X: torch.tensor, U: torch.tensor, t: torch.tensor):
        position = X[..., S.POS]
        velocity = X[..., S.VEL]
        orientation_quat = X[..., S.ORI]
        angular_velocity = X[..., S.ANG_VEL]
        gimbal_angle = X[..., S.GIMBAL_ANGLE]
        
        aero_wrench = self.aero.get_wrench(X, t)
        gimbal_wrench = self.gimbal.get_wrench(X, t)
        
        wrenches = [aero_wrench, gimbal_wrench]
        force_gravity, mass, cg, mmoi = self.mass_properties.get_dynamics(t)
        # Net force
        force_world = force_gravity + sum(wrench.force_world for wrench in wrenches)
        
        # Net torque
        torque = sum(
            torch.cross(wrench.application_point_body - cg,
                        quat_rotate(quat_inv(orientation_quat), wrench.force_world),
                        dim=-1)
            for wrench in wrenches if wrench.application_point_body is not None
        ) + sum(w.moment_body for w in wrenches if w.moment_body is not None)

        deriv = RigidBody().derivative(
            orientation_quat=orientation_quat,
            velocity=velocity,
            angular_velocity=angular_velocity,
            force_world=force_world,
            torque_body=torque,
            mass=mass,
            mmoi=mmoi,
        )
        # If rocket is sitting on the ground
        accel_clamped = torch.clamp(deriv.acceleration[..., 2], min=0.0)
        on_ground = (position[..., 2] <= 0) & (velocity[..., 2] <= 0)
        accel_z_clamped = torch.where(on_ground, accel_clamped, deriv.acceleration[..., 2])
        
        accel = torch.cat([deriv.acceleration[..., :2], accel_z_clamped[..., None]], dim=-1)

        # Gimbal dynamics
        gimbal_delta = self.gimbal.dynamics(gimbal_state=gimbal_angle, torque_cmd=U, cg=cg, t=t)
        
        return torch.cat((deriv.velocity, deriv.quat_deriv, accel, deriv.angular_acceleration, gimbal_delta), dim=-1)
    

    def get_extras(self, t):
        thrust = self.gimbal.motor.get_thrust(t)
        _, mass, cg, mmoi = self.mass_properties.get_dynamics(t)
        return {
            "total_mass": mass,
            "thrust": thrust,
            "cg": cg,
            "mmoi": mmoi,
        }
        
def build_vehicle(config: VehicleConfig) -> Atlas:
    motor = Motor(config.motor)
    gimbal = CartesianGimbal(gimbal_config=config.gimbal_config, motor=motor)
    aero = Aero(aero=config.aero,
                nose_cone_config=config.nose_cone, body_tube_config=config.body_tube, 
                cp=config.cp)
    mass_properties = MassProperties(mass_airframe=config.vehicle_mass, motor=motor, cg_airframe=config.cg_airframe, mmoi_airframe=config.mmoi_airframe)
    return Atlas(mass_properties=mass_properties, gimbal=gimbal, aero=aero)
