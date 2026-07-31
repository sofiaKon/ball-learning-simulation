import csv
import os

from ball_env import BallEnv
from expert_controller import expert_controller


EPISODES = 1000
# Для второго датасета:
# EPISODES = 1000

MAX_STEPS = 500

OUTPUT_PATH = (
    f"data/raw/"
    f"expert_demonstrations_random_start_{EPISODES}.csv"
)


def collect_demonstrations():
    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True,
    )

    env = BallEnv(render=False)

    columns = [
        "ball_x",
        "ball_y",
        "velocity_x",
        "velocity_y",
        "target_x",
        "target_y",
        "action_x",
        "action_y",
    ]

    total_rows = 0
    successful_episodes = 0
    failed_episodes = 0

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(columns)

        for episode in range(EPISODES):
            state = env.reset()
            episode_success = False

            for step in range(MAX_STEPS):
                action = expert_controller(state)

                writer.writerow([
                    *state,
                    action[0],
                    action[1],
                ])

                next_state, reward, done = env.step(action)

                state = next_state
                total_rows += 1

                if done:
                    distance = env._get_distance_to_target()

                    if distance < env.success_distance:
                        episode_success = True
                        successful_episodes += 1
                    else:
                        failed_episodes += 1

                    break

            # Если MAX_STEPS закончились,
            # но среда не вернула done.
            if not episode_success and not done:
                failed_episodes += 1

            if (
                (episode + 1) % 50 == 0
                or episode == 0
                or episode == EPISODES - 1
            ):
                print(
                    f"Episode {episode + 1}/{EPISODES} | "
                    f"Steps: {step + 1} | "
                    f"Success: {episode_success}"
                )

    env.close()

    success_rate = (
        successful_episodes / EPISODES * 100
    )

    average_steps = (
        total_rows / EPISODES
    )

    print()
    print("Collection completed")
    print("Episodes:", EPISODES)
    print(
        "Successful episodes:",
        successful_episodes,
    )
    print(
        "Failed episodes:",
        failed_episodes,
    )
    print(
        f"Success rate: "
        f"{success_rate:.2f}%"
    )
    print(
        f"Average steps: "
        f"{average_steps:.2f}"
    )
    print(
        "Collected rows:",
        total_rows,
    )
    print(
        "Saved to:",
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    collect_demonstrations()
