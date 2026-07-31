import time
from pathlib import Path

import torch

from ball_env import BallEnv
from imitation_model import ImitationModel


MODEL_PATH = Path("models/imitation_model.pt")
MAX_STEPS = 1000


# Создаём модель
model = ImitationModel()

# Загружаем обученные веса
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
    )
)

# Режим проверки
model.eval()


# Создаём среду с окном
env = BallEnv(render=True)

state = env.reset()

print("Initial state:", state)


for step in range(MAX_STEPS):

    # state имеет 6 чисел
    # превращаем его в тензор формы [1, 6]
    state_tensor = torch.tensor(
        [state],
        dtype=torch.float32,
    )

    # Модель вычисляет action_x и action_y
    with torch.no_grad():
        predicted_action = model(state_tensor)

    # Было [[action_x, action_y]]
    # становится [action_x, action_y]
    action = predicted_action[0].numpy()

    # Передаём действие в PyBullet
    state, reward, done = env.step(action)

    print("Step:", step)
    print("State:", state)
    print("Action:", action)
    print("Reward:", reward)

    time.sleep(1 / 60)

    if done:
        print("Episode finished")
        print("Final reward:", reward)
        break


input("Press Enter to close...")
env.close()
