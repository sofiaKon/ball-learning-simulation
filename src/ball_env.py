import pybullet as p
import pybullet_data
import math


class BallEnv:
    def __init__(self):
        self.client = p.connect(p.GUI)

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

    def reset(self):
        p.resetSimulation()

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(1 / 240)

        self.plane_id = p.loadURDF("plane.urdf")

        collision_shape = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=self.radius
        )

        visual_shape = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.radius
        )

        self.ball_id = p.createMultiBody(
            baseMass=self.mass,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[0, 0, self.radius]
        )

        p.changeDynamics(
            self.ball_id,
            -1,
            lateralFriction=self.friction
        )

        self.current_step = 0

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
        position, _ = p.getBasePositionAndOrientation(self.ball_id)

        x = position[0]
        y = position[1]

        distance = math.sqrt(
            (self.target_x - x) ** 2 +
            (self.target_y - y) ** 2
        )

        reward = -distance

        if distance < 0.3:
            reward += 100

        return reward

    def is_done(self):
        position, _ = p.getBasePositionAndOrientation(self.ball_id)

        x = position[0]
        y = position[1]

        distance = math.sqrt(
            (self.target_x - x) ** 2 +
            (self.target_y - y) ** 2
        )

        if distance < 0.3:
            return True

        if self.current_step >= self.max_steps:
            return True

        if abs(y) > 3:
            return True

        return False

    def close(self):
        p.disconnect()
