import math
import random

import pybullet as p
import pybullet_data


class BallEnv:
    def __init__(
        self,
        render=True,
        friction=0.5,
        mass=1.0,
        radius=0.2,
        max_force=10.0,
        max_steps=500,
        action_repeat=20,
    ):
        self.render = render
        self.friction = friction
        self.mass = mass
        self.radius = radius
        self.max_force = max_force
        self.max_steps = max_steps
        self.action_repeat = action_repeat

        connection_mode = p.GUI if self.render else p.DIRECT
        self.physics_client = p.connect(connection_mode)

        if self.physics_client < 0:
            raise RuntimeError("Failed to connect to PyBullet.")

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(),
            physicsClientId=self.physics_client,
        )

        self.gravity = -9.8
        self.time_step = 1 / 240

        self.area_limit = 5.0
        self.success_distance = 0.3
        self.minimum_start_target_distance = 2.0

        self.target_x = 0.0
        self.target_y = 0.0

        self.current_step = 0
        self.previous_distance = None

        self.plane_id = None
        self.ball_id = None
        self.target_id = None

    def reset(self):
        p.resetSimulation(
            physicsClientId=self.physics_client,
        )

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(),
            physicsClientId=self.physics_client,
        )

        p.setGravity(
            0,
            0,
            self.gravity,
            physicsClientId=self.physics_client,
        )

        p.setTimeStep(
            self.time_step,
            physicsClientId=self.physics_client,
        )

        self.plane_id = p.loadURDF(
            "plane.urdf",
            physicsClientId=self.physics_client,
        )

        p.changeDynamics(
            self.plane_id,
            -1,
            lateralFriction=self.friction,
            physicsClientId=self.physics_client,
        )

        start_x, start_y = self._generate_start_position()
        self.target_x, self.target_y = self._generate_target_position(
            start_x,
            start_y,
        )

        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.radius,
            physicsClientId=self.physics_client,
        )

        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.radius,
            rgbaColor=[0.2, 0.4, 1.0, 1.0],
            physicsClientId=self.physics_client,
        )

        self.ball_id = p.createMultiBody(
            baseMass=self.mass,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[
                start_x,
                start_y,
                self.radius,
            ],
            physicsClientId=self.physics_client,
        )

        p.changeDynamics(
            self.ball_id,
            -1,
            lateralFriction=self.friction,
            physicsClientId=self.physics_client,
        )

        target_visual = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=self.success_distance,
            length=0.03,
            rgbaColor=[1.0, 0.0, 0.0, 1.0],
            physicsClientId=self.physics_client,
        )

        self.target_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=target_visual,
            basePosition=[
                self.target_x,
                self.target_y,
                0.015,
            ],
            physicsClientId=self.physics_client,
        )

        self.current_step = 0
        self.previous_distance = self._get_distance_to_target()

        if self.render:
            self._set_camera(
                start_x,
                start_y,
            )

        return self.get_state()

    def step(self, action):
        if len(action) != 2:
            raise ValueError(
                "Action must contain exactly two values: "
                "[force_x, force_y]."
            )

        force_x = self._clip_force(
            float(action[0])
        )

        force_y = self._clip_force(
            float(action[1])
        )

        position, _ = p.getBasePositionAndOrientation(
            self.ball_id,
            physicsClientId=self.physics_client,
        )

        p.applyExternalForce(
            objectUniqueId=self.ball_id,
            linkIndex=-1,
            forceObj=[
                force_x,
                force_y,
                0.0,
            ],
            posObj=position,
            flags=p.WORLD_FRAME,
            physicsClientId=self.physics_client,
        )

        for _ in range(self.action_repeat):
            p.stepSimulation(
                physicsClientId=self.physics_client,
            )

        self.current_step += 1

        state = self.get_state()
        reward = self.calculate_reward()
        done = self.is_done()

        return state, reward, done

    def get_state(self):
        if self.ball_id is None:
            raise RuntimeError(
                "Environment must be reset before requesting the state."
            )

        position, _ = p.getBasePositionAndOrientation(
            self.ball_id,
            physicsClientId=self.physics_client,
        )

        linear_velocity, _ = p.getBaseVelocity(
            self.ball_id,
            physicsClientId=self.physics_client,
        )

        return [
            position[0],
            position[1],
            linear_velocity[0],
            linear_velocity[1],
            self.target_x,
            self.target_y,
        ]

    def calculate_reward(self):
        current_distance = self._get_distance_to_target()

        if self.previous_distance is None:
            self.previous_distance = current_distance

        reward = (
            self.previous_distance
            - current_distance
        )

        if current_distance < self.success_distance:
            reward += 100.0

        if self._is_out_of_area():
            reward -= 100.0

        self.previous_distance = current_distance

        return reward

    def is_done(self):
        if (
            self._get_distance_to_target()
            < self.success_distance
        ):
            return True

        if self.current_step >= self.max_steps:
            return True

        if self._is_out_of_area():
            return True

        return False

    def _generate_start_position(self):
        spawn_limit = (
            self.area_limit
            - self.radius
            - 0.3
        )

        start_x = random.uniform(
            -spawn_limit,
            spawn_limit,
        )

        start_y = random.uniform(
            -spawn_limit,
            spawn_limit,
        )

        return start_x, start_y

    def _generate_target_position(
        self,
        start_x,
        start_y,
    ):
        spawn_limit = (
            self.area_limit
            - self.radius
            - 0.3
        )

        while True:
            target_x = random.uniform(
                -spawn_limit,
                spawn_limit,
            )

            target_y = random.uniform(
                -spawn_limit,
                spawn_limit,
            )

            distance = math.sqrt(
                (target_x - start_x) ** 2
                + (target_y - start_y) ** 2
            )

            if (
                distance
                >= self.minimum_start_target_distance
            ):
                return target_x, target_y

    def _clip_force(self, force):
        return max(
            -self.max_force,
            min(
                self.max_force,
                force,
            ),
        )

    def _get_distance_to_target(self):
        if self.ball_id is None:
            raise RuntimeError(
                "Environment must be reset before calculating distance."
            )

        position, _ = p.getBasePositionAndOrientation(
            self.ball_id,
            physicsClientId=self.physics_client,
        )

        return math.sqrt(
            (self.target_x - position[0]) ** 2
            + (self.target_y - position[1]) ** 2
        )

    def _is_out_of_area(self):
        if self.ball_id is None:
            return False

        position, _ = p.getBasePositionAndOrientation(
            self.ball_id,
            physicsClientId=self.physics_client,
        )

        return (
            abs(position[0]) > self.area_limit
            or abs(position[1]) > self.area_limit
        )

    def _set_camera(
        self,
        start_x,
        start_y,
    ):
        camera_x = (
            start_x + self.target_x
        ) / 2

        camera_y = (
            start_y + self.target_y
        ) / 2

        p.resetDebugVisualizerCamera(
            cameraDistance=10,
            cameraYaw=45,
            cameraPitch=-55,
            cameraTargetPosition=[
                camera_x,
                camera_y,
                0,
            ],
            physicsClientId=self.physics_client,
        )

    def close(self): p.disconnect()
