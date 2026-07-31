import pybullet as p
import pybullet_data
import math
import random


class BallEnv:
    def __init__(self, render=True):
        self.render = render

        if self.render:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)

        # создается подключения для контроля симуляции

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(1 / 240)

        self.mass = 1.0
        self.radius = 0.2
        self.max_force = 10.0
        self.friction = 0.5

        self.target_x = 5.0
        self.target_y = 0.0

        self.max_steps = 300
        self.current_step = 0

        self.plane_id = None
        self.ball_id = None
        self.target_id = None
        self.area_limit = 5.0
        self.success_distance = 0.3
        self.previous_distance = None

    def reset(self):
        p.resetSimulation()

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath()
        )
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(1 / 240)

        self.plane_id = p.loadURDF(
            "plane.urdf"
        )

        # Оставляем запас от границы,
        # чтобы шар и цель не появлялись прямо у края.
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

        self.target_x = random.uniform(
            -spawn_limit,
            spawn_limit,
        )
        self.target_y = random.uniform(
            -spawn_limit,
            spawn_limit,
        )

        # Старт и цель должны находиться
        # минимум на расстоянии 2.0 друг от друга.
        while math.sqrt(
            (self.target_x - start_x) ** 2
            + (self.target_y - start_y) ** 2
        ) < 2.0:
            self.target_x = random.uniform(
                -spawn_limit,
                spawn_limit,
            )
            self.target_y = random.uniform(
                -spawn_limit,
                spawn_limit,
            )

        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.radius,
        )

        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.radius,
            rgbaColor=[0.2, 0.4, 1.0, 1.0],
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
        )

        p.changeDynamics(
            self.ball_id,
            -1,
            lateralFriction=self.friction,
        )

        self.current_step = 0

        target_visual = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=0.3,
            length=0.03,
            rgbaColor=[1, 0, 0, 1],
        )

        self.target_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=target_visual,
            basePosition=[
                self.target_x,
                self.target_y,
                0.015,
            ],
        )

        if self.render:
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
            )

        self.previous_distance = (
            self._get_distance_to_target()
        )

        return self.get_state()

    def step(self, action):
        force_x = action[0]
        force_y = action[1]

        force_x = max(-self.max_force, min(self.max_force, force_x))
        force_y = max(-self.max_force, min(self.max_force, force_y))

        position, _ = p.getBasePositionAndOrientation(self.ball_id)

        p.applyExternalForce(
            objectUniqueId=self.ball_id,
            linkIndex=-1,
            forceObj=[force_x, force_y, 0],
            posObj=position,
            flags=p.WORLD_FRAME
        )

        for _ in range(20):
            p.stepSimulation()

        self.current_step += 1

        state = self.get_state()
        reward = self.calculate_reward()
        done = self.is_done()
        return state, reward, done

    def get_state(self):
        position, _ = p.getBasePositionAndOrientation(self.ball_id)
        velocity, _ = p.getBaseVelocity(self.ball_id)

        x = position[0]
        y = position[1]

        vx = velocity[0]
        vy = velocity[1]

        return [x, y, vx, vy, self.target_x, self.target_y]

    def calculate_reward(self):
        current_distance = self._get_distance_to_target()

        reward = self.previous_distance - current_distance

        if current_distance < self.success_distance:
            reward += 100

        if self._is_out_of_area():
            reward -= 100

        self.previous_distance = current_distance

        return reward

    def is_done(self):
        distance = self._get_distance_to_target()

        if distance < self.success_distance:
            return True

        if self.current_step >= self.max_steps:
            return True

        if self._is_out_of_area():
            return True

        return False

    def _get_distance_to_target(self):
        position, _ = p.getBasePositionAndOrientation(self.ball_id)

        x = position[0]
        y = position[1]

        distance = math.sqrt(
            (self.target_x - x) ** 2 +
            (self.target_y - y) ** 2
        )

        return distance

    def _is_out_of_area(self):
        position, _ = p.getBasePositionAndOrientation(self.ball_id)

        x = position[0]
        y = position[1]

        return (
            abs(x) > self.area_limit or
            abs(y) > self.area_limit
        )

    def close(self):
        p.disconnect()
