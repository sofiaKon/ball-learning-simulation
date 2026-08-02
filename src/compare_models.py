from imitation_model import ImitationModel
from expert_controller import expert_controller
from ball_env import BallEnv
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# =========================================================
# Paths and settings
# =========================================================

MODEL_10_PATH = Path(
    "models/imitation_model_10.pt"
)

MODEL_1000_PATH = Path(
    "models/imitation_model_1000.pt"
)
HISTORY_10_PATH = Path(
    "results/1_supervised_learning/training_history_10.csv"
)
HISTORY_1000_PATH = Path(
    "results/1_supervised_learning/training_history_1000.csv"
)
SUMMARY_PATH = Path(
    "results/1_supervised_learning/model_comparison.csv"
)

EPISODE_RESULTS_PATH = Path(
    "results/1_supervised_learning/model_comparison_episodes.csv"
)
SUCCESS_PLOT_PATH = Path(
    "results/1_supervised_learning/success_rate_comparison.png"
)

METRICS_PLOT_PATH = Path(
    "results/1_supervised_learning/reward_steps_comparison.png"
)

TRAIN_LOSS_PLOT_PATH = Path(
    "results/1_supervised_learning/train_loss_comparison.png"
)

VALIDATION_LOSS_PLOT_PATH = Path(
    "results/1_supervised_learning/validation_loss_comparison.png"
)

ACTION_X_PLOT_PATH = Path(
    "results/1_supervised_learning/action_x_comparison.png"
)

ACTION_Y_PLOT_PATH = Path(
    "results/1_supervised_learning/action_y_comparison.png"
)


MAX_STEPS = 500

TEST_EPISODES = 100
TEST_SEED = 42
TEST_FRICTION = 0.5
TEST_MASS = 1.0
TEST_RADIUS = 0.2
TEST_MAX_FORCE = 10.0
TEST_ACTION_REPEAT = 20

OBSERVATION_NOISE_STD = 0.0
# Maximum number of points shown in action plots.
ACTION_PLOT_STEPS = 120


# =========================================================
# Common plot style
# =========================================================

FONT_FAMILY = "DejaVu Sans"

COLOR_EXPERT = "#2F5597"
COLOR_MODEL_10 = "#E67E22"
COLOR_MODEL_1000 = "#2E8B57"

COLOR_REWARD = "#4C78A8"
COLOR_STEPS = "#F28E2B"

GRID_COLOR = "#A6A6A6"
GRID_ALPHA = 0.28


def apply_plot_style():
    """Set one readable font and consistent plot parameters."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def prepare_output_directory(path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


# =========================================================
# Load model
# =========================================================

def load_model(model_path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file was not found: {model_path}"
        )

    model = ImitationModel()

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model


# =========================================================
# Model prediction
# =========================================================

def get_model_action(model, state):
    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
    ).unsqueeze(0)

    with torch.no_grad():
        predicted_action = model(
            state_tensor
        )

    return (
        predicted_action
        .squeeze(0)
        .cpu()
        .numpy()
    )


# =========================================================
# Success check
# =========================================================

def check_success(env):
    final_distance = (
        env._get_distance_to_target()
    )

    return (final_distance < env.success_distance)

# =========================================================
# Noise addition to observations
# =========================================================


def add_observation_noise(state):
    state_array = np.asarray(
        state,
        dtype=np.float32,
    )

    noise = np.random.normal(
        loc=0.0,
        scale=OBSERVATION_NOISE_STD,
        size=state_array.shape,
    )

    return state_array + noise

# =========================================================
# Evaluate one controller
# =========================================================


def evaluate_controller(
    controller_name,
    controller,
    controller_type,
    episodes,
):
    # Each controller receives the same sequence
    # of starting positions and target positions.
    random.seed(TEST_SEED)
    np.random.seed(TEST_SEED)

    successful_episodes = 0
    total_reward_all_episodes = 0.0
    total_steps_all_episodes = 0

    episode_results = []

    env = BallEnv(
        render=False,
        friction=TEST_FRICTION,
        mass=TEST_MASS,
        radius=TEST_RADIUS,
        max_force=TEST_MAX_FORCE,
        max_steps=MAX_STEPS,
        action_repeat=TEST_ACTION_REPEAT,
    )

    try:
        for episode in range(episodes):
            state = env.reset()

            episode_reward = 0.0
            steps = 0
            done = False

            while (
                not done
                and steps < MAX_STEPS
            ):
                noisy_state = add_observation_noise(
                    state
                )

                if controller_type == "expert":
                    action = controller(
                        noisy_state
                    )

                elif controller_type == "model":
                    action = get_model_action(
                        controller,
                        noisy_state,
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

    finally:
        env.close()

    summary = {
        "controller": controller_name,
        "success_rate": (
            successful_episodes
            / episodes
            * 100
        ),
        "average_reward": (
            total_reward_all_episodes
            / episodes
        ),
        "average_steps": (
            total_steps_all_episodes
            / episodes
        ),
    }

    return summary, episode_results


# =========================================================
# Success-rate bar chart
# =========================================================

def create_success_rate_plot(
    summary_data,
    save_path,
):
    prepare_output_directory(
        save_path
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    colors = [
        COLOR_EXPERT,
        COLOR_MODEL_10,
        COLOR_MODEL_1000,
    ]

    bars = ax.bar(
        summary_data["controller"],
        summary_data["success_rate"],
        color=colors,
        width=0.62,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Controller"
    )

    ax.set_ylabel(
        "Success rate (%)"
    )

    ax.set_title(
        "Controller success rate",
        loc="left",
        fontweight="bold",
        pad=14,
    )

    ax.set_ylim(
        0,
        110,
    )

    ax.grid(
        axis="y",
        color=GRID_COLOR,
        alpha=GRID_ALPHA,
        linewidth=0.8,
    )

    ax.set_axisbelow(
        True
    )

    ax.tick_params(
        axis="x",
        rotation=10,
    )

    for bar in bars:
        value = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 1.5,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()

    fig.savefig(
        save_path,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# =========================================================
# Combined Average Reward + Average Steps chart
# =========================================================

def create_reward_steps_plot(
    summary_data,
    save_path,
):
    prepare_output_directory(
        save_path
    )

    controllers = (
        summary_data["controller"]
        .tolist()
    )

    rewards = (
        summary_data["average_reward"]
        .to_numpy()
    )

    steps = (
        summary_data["average_steps"]
        .to_numpy()
    )

    x = np.arange(
        len(controllers)
    )

    width = 0.34

    fig, reward_axis = plt.subplots(
        figsize=(11, 6.5)
    )

    steps_axis = reward_axis.twinx()

    reward_bars = reward_axis.bar(
        x - width / 2,
        rewards,
        width,
        label="Average reward",
        color=COLOR_REWARD,
        edgecolor="white",
        linewidth=0.8,
    )

    steps_bars = steps_axis.bar(
        x + width / 2,
        steps,
        width,
        label="Average steps",
        color=COLOR_STEPS,
        edgecolor="white",
        linewidth=0.8,
    )

    reward_axis.set_xlabel(
        "Controller"
    )

    reward_axis.set_ylabel(
        "Average reward"
    )

    steps_axis.set_ylabel(
        "Average steps"
    )

    reward_axis.set_title(
        "Average reward and steps by controller",
        loc="left",
        fontweight="bold",
        pad=14,
    )

    reward_axis.set_xticks(
        x
    )

    reward_axis.set_xticklabels(
        controllers,
        rotation=10,
        ha="center",
    )

    reward_axis.grid(
        axis="y",
        color=GRID_COLOR,
        alpha=GRID_ALPHA,
        linewidth=0.8,
    )

    reward_axis.set_axisbelow(
        True
    )

    reward_axis.set_ylim(
        0,
        max(rewards) * 1.22,
    )

    steps_axis.set_ylim(
        0,
        max(steps) * 1.22,
    )

    for bar in reward_bars:
        value = bar.get_height()

        reward_axis.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + max(rewards) * 0.025,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            color=COLOR_REWARD,
        )

    for bar in steps_bars:
        value = bar.get_height()

        steps_axis.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + max(steps) * 0.025,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            color=COLOR_STEPS,
        )

    handles_1, labels_1 = (
        reward_axis.get_legend_handles_labels()
    )

    handles_2, labels_2 = (
        steps_axis.get_legend_handles_labels()
    )

    reward_axis.legend(
        handles_1 + handles_2,
        labels_1 + labels_2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
    )

    # Hide the upper spine added by the second y-axis.
    steps_axis.spines["top"].set_visible(
        False
    )

    fig.tight_layout()

    fig.savefig(
        save_path,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# =========================================================
# Loss plots
# =========================================================

def load_training_history(
    history_path,
):
    if not history_path.exists():
        raise FileNotFoundError(
            "Training-history file was not found: "
            f"{history_path}"
        )

    history = pd.read_csv(
        history_path
    )

    required_columns = {
        "epoch",
        "train_loss",
        "validation_loss",
    }

    missing_columns = (
        required_columns
        - set(history.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{history_path} is missing columns: "
            f"{sorted(missing_columns)}"
        )

    return history


def create_loss_comparison_plot(
    history_10,
    history_1000,
    loss_column,
    ylabel,
    title,
    save_path,
):
    prepare_output_directory(
        save_path
    )

    fig, ax = plt.subplots(
        figsize=(11, 6.5)
    )

    ax.plot(
        history_10["epoch"],
        history_10[loss_column],
        label="Imitation model — 10 episodes",
        color=COLOR_MODEL_10,
        linewidth=2.2,
    )

    ax.plot(
        history_1000["epoch"],
        history_1000[loss_column],
        label="Imitation model — 1000 episodes",
        color=COLOR_MODEL_1000,
        linewidth=2.2,
    )

    ax.set_xlabel(
        "Epoch"
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_title(
        title,
        loc="left",
        fontweight="bold",
        pad=14,
    )

    ax.grid(
        True,
        color=GRID_COLOR,
        alpha=GRID_ALPHA,
        linewidth=0.8,
    )

    ax.set_axisbelow(
        True
    )

    ax.legend(
        loc="upper right",
        frameon=False,
    )

    # The two models have very different loss scales.
    # A logarithmic axis keeps both lines visible.
    positive_values = pd.concat([
        history_10[loss_column],
        history_1000[loss_column],
    ])

    if (
        positive_values > 0
    ).all():
        ax.set_yscale(
            "log"
        )

    fig.tight_layout()

    fig.savefig(
        save_path,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# =========================================================
# Expert actions vs model predictions
# =========================================================

def collect_action_comparison(
    model_10,
    model_1000,
):
    data_path = Path(
        "data/raw/expert_demonstrations_1000.csv"
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset was not found: {data_path}"
        )

    data = pd.read_csv(
        data_path
    )

    state_columns = [
        "ball_x",
        "ball_y",
        "velocity_x",
        "velocity_y",
        "target_x",
        "target_y",
    ]

    required_columns = (
        state_columns
        + [
            "action_x",
            "action_y",
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    sample_size = min(
        ACTION_PLOT_STEPS,
        len(data),
    )

    sample = (
        data.sample(
            n=sample_size,
            random_state=TEST_SEED,
        )
        .reset_index(drop=True)
    )

    records = []

    for _, row in sample.iterrows():

        state = row[
            state_columns
        ].to_numpy(
            dtype=np.float32
        )

        prediction_10 = get_model_action(
            model_10,
            state,
        )

        prediction_1000 = get_model_action(
            model_1000,
            state,
        )

        records.append({
            "ground_truth_x": row["action_x"],
            "prediction_10_x": prediction_10[0],
            "prediction_1000_x": prediction_1000[0],

            "ground_truth_y": row["action_y"],
            "prediction_10_y": prediction_10[1],
            "prediction_1000_y": prediction_1000[1],
        })

    return pd.DataFrame(
        records
    )


def create_action_plot(
    action_data,
    component,
    save_path,
):
    prepare_output_directory(
        save_path
    )

    plot_data = (
        action_data
        .sort_values(
            by=f"ground_truth_{component}"
        )
        .reset_index(drop=True)
    )

    plot_data["sample"] = (
        np.arange(
            len(plot_data)
        )
        + 1
    )

    fig, ax = plt.subplots(
        figsize=(12, 6.5)
    )

    ax.plot(
        plot_data["sample"],
        plot_data[f"ground_truth_{component}"],
        label="Ground truth",
        color=COLOR_EXPERT,
        linewidth=3.0,
    )

    ax.plot(
        plot_data["sample"],
        plot_data[f"prediction_10_{component}"],
        label="Prediction — 10 episodes",
        color=COLOR_MODEL_10,
        linewidth=2.0,
        alpha=0.9,
    )

    ax.plot(
        plot_data["sample"],
        plot_data[f"prediction_1000_{component}"],
        label="Prediction — 1000 episodes",
        color=COLOR_MODEL_1000,
        linewidth=2.0,
        alpha=0.35,
    )

    ax.set_xlabel(
        "Sample"
    )

    ax.set_ylabel(
        f"Action {component.upper()}"
    )

    ax.set_title(
        f"Ground truth and predicted actions — "
        f"{component.upper()} axis",
        loc="left",
        fontweight="bold",
        pad=14,
    )

    ax.grid(
        True,
        color=GRID_COLOR,
        alpha=GRID_ALPHA,
        linewidth=0.8,
    )

    ax.set_axisbelow(
        True
    )

    ax.legend(
        loc="best",
        frameon=False,
    )

    fig.tight_layout()

    fig.savefig(
        save_path,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# =========================================================
# Main
# =========================================================

def main():
    apply_plot_style()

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

    prepare_output_directory(
        SUMMARY_PATH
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

    # 1. Success rate
    create_success_rate_plot(
        summary_data=summary_data,
        save_path=SUCCESS_PLOT_PATH,
    )

    # 2. Average reward + average steps in one chart
    create_reward_steps_plot(
        summary_data=summary_data,
        save_path=METRICS_PLOT_PATH,
    )

    # 3. Two loss charts
    history_10 = load_training_history(
        HISTORY_10_PATH
    )

    history_1000 = load_training_history(
        HISTORY_1000_PATH
    )

    create_loss_comparison_plot(
        history_10=history_10,
        history_1000=history_1000,
        loss_column="train_loss",
        ylabel="Mean squared error",
        title="Training loss comparison",
        save_path=TRAIN_LOSS_PLOT_PATH,
    )

    create_loss_comparison_plot(
        history_10=history_10,
        history_1000=history_1000,
        loss_column="validation_loss",
        ylabel="Mean squared error",
        title="Validation loss comparison",
        save_path=VALIDATION_LOSS_PLOT_PATH,
    )

    # 4. Expert actions and predictions: three lines per chart
    action_data = collect_action_comparison(
        model_10=model_10,
        model_1000=model_1000,
    )

    create_action_plot(
        action_data=action_data,
        component="x",
        save_path=ACTION_X_PLOT_PATH,
    )

    create_action_plot(
        action_data=action_data,
        component="y",
        save_path=ACTION_Y_PLOT_PATH,
    )

    print()
    print("Saved files:")
    print("Summary:", SUMMARY_PATH)
    print("Episode results:", EPISODE_RESULTS_PATH)
    print("Success-rate chart:", SUCCESS_PLOT_PATH)
    print("Reward + steps chart:", METRICS_PLOT_PATH)
    print("Action X chart:", ACTION_X_PLOT_PATH)
    print("Action Y chart:", ACTION_Y_PLOT_PATH)

    print("Experiment settings:")
    print(f"Friction: {TEST_FRICTION}")
    print(f"Mass: {TEST_MASS}")
    print(f"Radius: {TEST_RADIUS}")
    print(f"Max force: {TEST_MAX_FORCE}")
    print(f"Action repeat: {TEST_ACTION_REPEAT}")
    print(f"Observation noise std: {OBSERVATION_NOISE_STD}")
    print(f"Test episodes: {TEST_EPISODES}")
    print()


if __name__ == "__main__":
    main()
