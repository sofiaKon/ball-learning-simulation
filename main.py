from src.ball_env import BallEnv
import time


env = BallEnv()

state = env.reset()
print("Initial state:", state)

for step in range(1000):
    ball_x, ball_y, vx, vy, target_x, target_y = state
    dx = target_x - ball_x
    dy = target_y - ball_y

    action_x = dx * 10 - vx * 20
    action_y = dy * 10 - vy * 20

    action = [action_x, action_y]

    state, reward, done = env.step(action)

    time.sleep(1/60)
    print("Step:", step)
    print("State:", state)
    print("Reward:", reward)
    print("Done:", done)
    print("------")

    if done:
        break

print("Simulation finished. Press Enter to close...")
input()

env.close()
