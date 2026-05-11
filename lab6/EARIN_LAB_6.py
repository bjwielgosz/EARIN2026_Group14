"""
How to run:
    python EARIN_LAB_6.py

Run with hyperparameter experiments:
    python EARIN_LAB_6.py --experiments

Run and show one trained episode:
    python EARIN_LAB_6.py --render
"""

import argparse
import csv
import os
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class QLearningConfig:
    """
    Configuration class for Q-Learning hyperparameters.
    """
    env_name: str = "Taxi-v3"
    episodes: int = 8000
    max_steps_per_episode: int = 200

    learning_rate: float = 0.1       # alpha
    discount_factor: float = 0.95    # gamma

    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995

    seed: int = 42
    eval_episodes: int = 100

    output_dir: str = "results"
    experiment_name: str = "baseline"


def create_environment(env_name: str, seed: int):
    """
    Create and initialize the Gymnasium environment.

    Taxi-v3 has:
    - 500 discrete states
    - 6 discrete actions
    """
    env = gym.make(env_name)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def initialize_q_table(env):
    """
    Initialize the Q-table.

    For Taxi-v3:
    observation_space.n = 500
    action_space.n = 6

    So the Q-table shape is:
    500 states x 6 actions
    """
    number_of_states = env.observation_space.n
    number_of_actions = env.action_space.n

    q_table = np.zeros((number_of_states, number_of_actions))
    return q_table


def choose_action(q_table, state, epsilon, env, rng):
    """
    Choose an action using epsilon-greedy strategy.

    With probability epsilon:
        choose a random action, i.e. exploration.

    With probability 1 - epsilon:
        choose the action with the highest Q-value, i.e. exploitation.
    """
    if rng.random() < epsilon:
        return env.action_space.sample()

    return int(np.argmax(q_table[state]))


def update_q_table(q_table, state, action, reward, next_state, done,
                   learning_rate, discount_factor):
    """
    Update Q-table using the Q-Learning update rule:

    Q(s, a) = Q(s, a) + alpha * [r + gamma * max Q(s', a') - Q(s, a)]

    If the episode is done, there is no future reward, so the target is only reward.
    """
    current_q_value = q_table[state, action]

    if done:
        target = reward
    else:
        best_next_q_value = np.max(q_table[next_state])
        target = reward + discount_factor * best_next_q_value#r + gamma * max Q(s', a')

    temporal_difference = target - current_q_value
    q_table[state, action] += learning_rate * temporal_difference#update


def moving_average(values, window_size=100):
    """
    Compute moving average for smoother plots.
    """
    if len(values) < window_size:
        return values

    weights = np.ones(window_size) / window_size
    return np.convolve(values, weights, mode="valid")


def train_q_learning(config: QLearningConfig):
    """
    Main training loop for Q-Learning.

    Each episode:
    1. Reset environment.
    2. Choose action using epsilon-greedy strategy.
    3. Perform action.
    4. Observe next state and reward.
    5. Update Q-table.
    6. Decay epsilon.
    """
    os.makedirs(config.output_dir, exist_ok=True)

    rng = np.random.default_rng(config.seed)
    env = create_environment(config.env_name, config.seed)
    q_table = initialize_q_table(env)

    #metrics are used to do the report
    episode_rewards = []
    episode_lengths = []
    epsilon_values = []

    epsilon = config.epsilon_start

    for episode in range(config.episodes):
        #To ensure that the initial state of each episode changes while 
        # maintaining the reproducibility of the experiment.
        state, info = env.reset(seed=config.seed + episode)

        total_reward = 0
        steps = 0

        for step in range(config.max_steps_per_episode):
            action = choose_action(q_table, state, epsilon, env, rng)

            next_state, reward, terminated, truncated, info = env.step(action)#step is defined by the lib
            done = terminated or truncated

            update_q_table(
                q_table=q_table,
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                learning_rate=config.learning_rate,
                discount_factor=config.discount_factor
            )

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        epsilon_values.append(epsilon)

        epsilon = max(config.epsilon_min, epsilon * config.epsilon_decay)

    env.close()

    metrics = {
        "episode_rewards": np.array(episode_rewards),
        "episode_lengths": np.array(episode_lengths),
        "epsilon_values": np.array(epsilon_values),
    }

    return q_table, metrics


def evaluate_policy(q_table, config: QLearningConfig):
    """
    Evaluate the trained Q-table using greedy policy.

    During evaluation:
    - epsilon is not used.
    - The agent always chooses the best action from the Q-table.
    """
    #Avoid testing only cases seen during training.
    env = create_environment(config.env_name, config.seed + 10000)

    total_rewards = []
    total_lengths = []
    success_count = 0

    for episode in range(config.eval_episodes):
        state, info = env.reset(seed=config.seed + 10000 + episode)

        episode_reward = 0
        episode_length = 0
        success = False

        for step in range(config.max_steps_per_episode):
            action = int(np.argmax(q_table[state]))

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            state = next_state
            episode_reward += reward
            episode_length += 1

            # In Taxi-v3, a successful drop-off gives +20 and terminates the episode.
            if terminated and reward == 20:
                success = True

            if done:
                break

        total_rewards.append(episode_reward)
        total_lengths.append(episode_length)

        if success:
            success_count += 1

    env.close()

    average_reward = float(np.mean(total_rewards))
    average_length = float(np.mean(total_lengths))
    success_rate = success_count / config.eval_episodes

    return {
        "average_reward": average_reward,
        "average_length": average_length,
        "success_rate": success_rate,
    }


def save_training_plots(metrics, config: QLearningConfig):
    """
    Save training plots:
    1. Total reward per episode.
    2. Moving average reward.
    3. Episode length.
    4. Epsilon decay.
    """
    experiment_dir = os.path.join(config.output_dir, config.experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    rewards = metrics["episode_rewards"]
    lengths = metrics["episode_lengths"]
    epsilons = metrics["epsilon_values"]

    # Plot 1: Reward per episode
    plt.figure(figsize=(10, 5))
    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title(f"Total Reward per Episode - {config.experiment_name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(experiment_dir, "reward_per_episode.png"))
    plt.close()

    # Plot 2: Moving average reward
    reward_ma = moving_average(rewards, window_size=100)

    plt.figure(figsize=(10, 5))
    plt.plot(reward_ma)
    plt.xlabel("Episode")
    plt.ylabel("Average Total Reward")
    plt.title(f"Moving Average Reward - {config.experiment_name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(experiment_dir, "moving_average_reward.png"))
    plt.close()

    # Plot 3: Episode length
    length_ma = moving_average(lengths, window_size=100)

    plt.figure(figsize=(10, 5))
    plt.plot(length_ma)
    plt.xlabel("Episode")
    plt.ylabel("Average Episode Length")
    plt.title(f"Moving Average Episode Length - {config.experiment_name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(experiment_dir, "episode_length.png"))
    plt.close()

    # Plot 4: Epsilon decay
    plt.figure(figsize=(10, 5))
    plt.plot(epsilons)
    plt.xlabel("Episode")
    plt.ylabel("Epsilon")
    plt.title(f"Epsilon Decay - {config.experiment_name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(experiment_dir, "epsilon_decay.png"))
    plt.close()


def save_q_table(q_table, config: QLearningConfig):
    """
    Save the trained Q-table as a .npy file.
    """
    experiment_dir = os.path.join(config.output_dir, config.experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    path = os.path.join(experiment_dir, "q_table.npy")
    np.save(path, q_table)


def save_summary_csv(summary_rows, output_dir):
    """
    Save experiment comparison results into a CSV file.
    """
    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(output_dir, "experiment_summary.csv")

    fieldnames = [
        "experiment_name",
        "learning_rate",
        "discount_factor",
        "epsilon_decay",
        "average_reward",
        "average_length",
        "success_rate",
    ]

    with open(path, mode="w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in summary_rows:
            writer.writerow(row)


def plot_experiment_comparison(summary_rows, output_dir):
    """
    Plot comparison of average reward and success rate for all experiments.
    """
    os.makedirs(output_dir, exist_ok=True)

    names = [row["experiment_name"] for row in summary_rows]
    rewards = [row["average_reward"] for row in summary_rows]
    success_rates = [row["success_rate"] for row in summary_rows]

    # Average reward comparison
    plt.figure(figsize=(10, 5))
    plt.bar(names, rewards)
    plt.xlabel("Experiment")
    plt.ylabel("Average Evaluation Reward")
    plt.title("Comparison of Evaluation Reward")
    plt.xticks(rotation=90)
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_average_reward.png"))
    plt.close()

    # Success rate comparison
    plt.figure(figsize=(10, 5))
    plt.bar(names, success_rates)
    plt.xlabel("Experiment")
    plt.ylabel("Success Rate")
    plt.title("Comparison of Success Rate")
    plt.xticks(rotation=90)
    plt.ylim(0, 1.05)
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_success_rate.png"))
    plt.close()


def run_single_experiment(config: QLearningConfig):
    """
    Train, evaluate, save plots, and save Q-table for one experiment.
    """
    print("=" * 60)
    print(f"Running experiment: {config.experiment_name}")
    print(f"Environment: {config.env_name}")
    print(f"Episodes: {config.episodes}")
    print(f"Learning rate alpha: {config.learning_rate}")
    print(f"Discount factor gamma: {config.discount_factor}")
    print(f"Epsilon decay: {config.epsilon_decay}")
    print("=" * 60)

    q_table, metrics = train_q_learning(config)
    evaluation = evaluate_policy(q_table, config)

    save_training_plots(metrics, config)
    save_q_table(q_table, config)

    print("Evaluation results:")
    print(f"Average reward: {evaluation['average_reward']:.2f}")
    print(f"Average episode length: {evaluation['average_length']:.2f}")
    print(f"Success rate: {evaluation['success_rate']:.2%}")
    print()

    summary_row = {
        "experiment_name": config.experiment_name,
        "learning_rate": config.learning_rate,
        "discount_factor": config.discount_factor,
        "epsilon_decay": config.epsilon_decay,
        "average_reward": evaluation["average_reward"],
        "average_length": evaluation["average_length"],
        "success_rate": evaluation["success_rate"],
    }

    return q_table, metrics, summary_row


def run_hyperparameter_experiments():
    """
    Run several hyperparameter experiments.
    """
    base_output_dir = "results"

    #need to test: learning rate (alpha), discount factor (gamma), exploration rate, epsilon/exploration decay rate

    experiment_configs = [
        # baseline
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0.995",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        # varying learning rate
        QLearningConfig(
            experiment_name="alpha_0.3_gamma_0.95_decay_0.995",
            learning_rate=0.3,
            discount_factor=0.95,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.5_gamma_0.95_decay_0.995",
            learning_rate=0.5,
            discount_factor=0.95,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.9_gamma_0.95_decay_0.995",
            learning_rate=0.9,
            discount_factor=0.95,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_1_gamma_0.95_decay_0.995",
            learning_rate=1,
            discount_factor=0.95,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0_gamma_0.95_decay_0.995",
            learning_rate=0,
            discount_factor=0.95,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        # varying discount factor
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.99_decay_0.995",
            learning_rate=0.1,
            discount_factor=0.99,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0.995",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.9_decay_0.995",
            learning_rate=0.1,
            discount_factor=0.9,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.75_decay_0.995",
            learning_rate=0.1,
            discount_factor=0.75,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.5_decay_0.995",
            learning_rate=0.1,  
            discount_factor=0.5,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.1_decay_0.995",
            learning_rate=0.1,
            discount_factor=0.1,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
         QLearningConfig(
            experiment_name="alpha_0.1_gamma_0_decay_0.995",
            learning_rate=0.1,
            discount_factor=0,
            epsilon_decay=0.995,
            output_dir=base_output_dir,
        ),
        # varying epsilon decay
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0.999",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=0.999,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0.99",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=0.99,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0.9",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=0.9,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0.8",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=0.8,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0.5",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=0.5,
            output_dir=base_output_dir,
        ),
        # zero decay, epsilon stays at 1, only exploration
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_1",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=1,
            output_dir=base_output_dir,
        ),
        # zero decay, epsilon starts at 0, only exploitation
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_0_eps_start_0",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_start=0,
            epsilon_decay=0,
            epsilon_min=0,
            output_dir=base_output_dir,
        ),
        # zero decay, epsilon starts at 0.5, half exploration half exploitation
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_1_eps_start_0.5",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_start=0.5,
            epsilon_decay=1,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_1_4000episodes",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=1,
            episodes=4000,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_1_2000episodes",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=1,
            episodes=2000,
            output_dir=base_output_dir,
        ),
        QLearningConfig(
            experiment_name="alpha_0.1_gamma_0.95_decay_1_1000episodes",
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon_decay=1,    
            episodes=1000,
            output_dir=base_output_dir,
        ),
    ]

    summary_rows = []

    for config in experiment_configs:
        _, _, summary_row = run_single_experiment(config)
        summary_rows.append(summary_row)

    save_summary_csv(summary_rows, base_output_dir)
    plot_experiment_comparison(summary_rows, base_output_dir)

    print("All experiments finished.")
    print(f"Results saved in: {base_output_dir}")


def render_trained_agent(q_table, config: QLearningConfig):
    """
    Render one episode using the trained Q-table.

    This is only for demonstration.
    It is not necessary for training.
    """
    env = gym.make(config.env_name, render_mode="human")
    state, info = env.reset(seed=config.seed + 50000)

    total_reward = 0

    for step in range(config.max_steps_per_episode):
        action = int(np.argmax(q_table[state]))

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        state = next_state
        total_reward += reward

        if done:
            break

    env.close()

    print(f"Rendered episode total reward: {total_reward}")


def parse_arguments():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Q-Learning implementation for Taxi-v3."
    )

    parser.add_argument(
        "--experiments",
        action="store_true",
        help="Run multiple hyperparameter experiments."
    )

    parser.add_argument(
        "--render",
        action="store_true",
        help="Render one episode after training the baseline model."
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    if args.experiments:
        run_hyperparameter_experiments()
    else:
        config = QLearningConfig(
            experiment_name="baseline_alpha_0.1_gamma_0.95_decay_0.995"
        )

        q_table, metrics, summary_row = run_single_experiment(config)

        if args.render:
            render_trained_agent(q_table, config)


if __name__ == "__main__":
    main()