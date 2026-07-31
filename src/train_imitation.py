from imitation_model import ImitationModel
from expert_controller import expert_controller
from ball_env import BallEnv
import torch
import pandas as pd
import matplotlib.pyplot as plt
import os
import random
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ---------------------------------
# Paths and settings
# ---------------------------------

MODEL_10_PATH = Path(
    "models/imitation_model_10.csv"
)

MODEL_1000_PATH = Path(
    "models/imitation_model_1000.csv"
)

SUMMARY_PATH = Path(
    "results/model_comparison.csv"
)

EPISODE_RESULTS_PATH = Path(
    "results/model_comparison_episodes.csv"
)

SUCCESS_PLOT_PATH = Path(
    "results/success_rate_comparison.png"
)

REWARD_PLOT_PATH = Path(
    "results/average_reward_comparison.png"
)

STEPS_PLOT_PATH = Path(
    "results/average_steps_comparison.png"
)

TEST_EPISODES = 100
MAX_STEPS = 500
TEST_SEED = 42


# ---------------------------------
# Load neural network model
# ---------------------------------

def load_model(model_path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file was not found: {model_path}"
        )

    model = ImitationModel()

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
        )
    )

    model.eval()

    return model


# ---------------------------------
# Get action from imitation model
# ---------------------------------

def get_model_action(model, state):
    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
    ).unsqueeze(0)

    with torch.no_grad():
        predicted_action = model(
            state_tensor
        )

    action = (
        predicted_action
        .squeeze(0)
        .cpu()
        .numpy()
    )

    return action


# ---------------------------------
# Check whether goal was reached
# ---------------------------------

def check_success(env):
    final_distance = (
        env._get_distance_to_target()
    )

    return (
        final_distance
        < env.success_distance
    )


# ---------------------------------
# Evaluate one controller
# ---------------------------------

def evaluate_controller(
    controller_name,
    controller,
    controller_type,
    episodes,
):
    # Каждый контроллер получает одинаковые
    # стартовые точки и одинаковые цели.
    random.seed(TEST_SEED)

    successful_episodes = 0
    total_reward_all_episodes = 0.0
    total_steps_all_episodes = 0

    episode_results = []

    env = BallEnv(
        render=False
    )

    for episode in range(episodes):
        state = env.reset()

        episode_reward = 0.0
        steps = 0
        done = False

        while (
            not done
            and steps < MAX_STEPS
        ):
            if controller_type == "expert":
                action = controller(
                    state
                )

            elif controller_type == "model":
                action = get_model_action(
                    controller,
                    state,
                )

            else:
                raise ValueError(
                    "Unknown controller type: "
                    f"{controller_type}"
                )

            state, reward, done = env.step(
                action
            )

            episode_reward += reward
            steps += 1

        success = check_success(
            env
        )

        if success:
            successful_episodes += 1

        total_reward_all_episodes += (
            episode_reward
        )

        total_steps_all_episodes += (
            steps
        )

        episode_results.append({
            "controller": controller_name,
            "episode": episode + 1,
            "success": int(success),
            "reward": episode_reward,
            "steps": steps,
        })

        if (
            episode == 0
            or (episode + 1) % 10 == 0
        ):
            print(
                f"{controller_name}: "
                f"episode {episode + 1}/{episodes}"
            )

    env.close()

    success_rate = (
        successful_episodes
        / episodes
        * 100
    )

    average_reward = (
        total_reward_all_episodes
        / episodes
    )

    average_steps = (
        total_steps_all_episodes
        / episodes
    )

    summary = {
        "controller": controller_name,
        "success_rate": success_rate,
        "average_reward": average_reward,
        "average_steps": average_steps,
    }

    return summary, episode_results


# ---------------------------------
# Create bar plot
# ---------------------------------

def create_bar_plot(
    summary_data,
    column,
    ylabel,
    title,
    save_path,
):
    plt.figure(
        figsize=(9, 6)
    )

    bars = plt.bar(
        summary_data["controller"],
        summary_data[column],
    )

    plt.xlabel(
        "Controller"
    )

    plt.ylabel(
        ylabel
    )

    plt.title(
        title
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.xticks(
        rotation=15
    )

    for bar in bars:
        value = bar.get_height()

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:.2f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        save_path,
        dpi=300,
    )

    plt.close()


# ---------------------------------
# Main
# ---------------------------------

def main():
    print("Loading models...")

    model_10 = load_model(
        MODEL_10_PATH
    )

    model_1000 = load_model(
        MODEL_1000_PATH
    )

    controllers = [
        {
            "name": "PD Expert",
            "controller": expert_controller,
            "type": "expert",
        },
        {
            "name": "Imitation 10 Episodes",
            "controller": model_10,
            "type": "model",
        },
        {
            "name": "Imitation 1000 Episodes",
            "controller": model_1000,
            "type": "model",
        },
    ]

    summaries = []
    all_episode_results = []

    for controller_info in controllers:
        print()
        print(
            "Evaluating:",
            controller_info["name"],
        )

        summary, episode_results = (
            evaluate_controller(
                controller_name=controller_info["name"],
                controller=controller_info["controller"],
                controller_type=controller_info["type"],
                episodes=TEST_EPISODES,
            )
        )

        summaries.append(
            summary
        )

        all_episode_results.extend(
            episode_results
        )

    summary_data = pd.DataFrame(
        summaries
    )

    episode_data = pd.DataFrame(
        all_episode_results
    )

    SUMMARY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_data.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    episode_data.to_csv(
        EPISODE_RESULTS_PATH,
        index=False,
    )

    print()
    print("Comparison results:")
    print(summary_data)

    create_bar_plot(
        summary_data=summary_data,
        column="success_rate",
        ylabel="Success Rate (%)",
        title="Controller Success Rate",
        save_path=SUCCESS_PLOT_PATH,
    )

    create_bar_plot(
        summary_data=summary_data,
        column="average_reward",
        ylabel="Average Reward",
        title="Average Episode Reward",
        save_path=REWARD_PLOT_PATH,
    )

    create_bar_plot(
        summary_data=summary_data,
        column="average_steps",
        ylabel="Average Steps",
        title="Average Steps per Episode",
        save_path=STEPS_PLOT_PATH,
    )

    print()
    print(
        "Summary saved to:",
        SUMMARY_PATH,
    )

    print(
        "Episode results saved to:",
        EPISODE_RESULTS_PATH,
    )

    print(
        "Success plot saved to:",
        SUCCESS_PLOT_PATH,
    )

    print(
        "Reward plot saved to:",
        REWARD_PLOT_PATH,
    )

    print(
        "Steps plot saved to:",
        STEPS_PLOT_PATH,
    )


if __name__ == "__main__":
    main()
