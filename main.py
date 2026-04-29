from src.ball_env import BallEnv
import time


env = BallEnv()

state = env.reset()
print("Initial state:", state)

for step in range(1000):
    action = [10, 0]

    new_state, reward, done = env.step(action)

    time.sleep(1/60)
    print("Step:", step)
    print("State:", new_state)
    print("Reward:", reward)
    print("Done:", done)
    print("------")

    if done:
        break

env.close()
