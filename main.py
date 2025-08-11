import torch
import torch.nn as nn
import torch.optim as optim

import gymnasium as gym
import random
import os
import numpy as np

from utils.DQN_model import DQN, ReplayBuffer


def train():
    env = gym.make('CartPole-v1', render_mode='human')
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n

    device = torch.device("mps" if torch.backends.mps.is_available(
    ) else "cuda" if torch.cuda.is_available() else "cpu")

    model = DQN(input_dim, output_dim).to(device)
    target_model = DQN(input_dim, output_dim).to(device)

    if os.path.exists("dqn_cartpole.pth"):
        target_model.load_state_dict(torch.load(
            "dqn_cartpole.pth", map_location=device))
    else:
        target_model.load_state_dict(model.state_dict())
    target_model.eval()

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    replay_buffer = ReplayBuffer()

    batch_size = 128
    gamma = 0.99
    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01
    target_update_freq = 10
    max_episodes = 500

    for episode in range(max_episodes):
        state, _ = env.reset()
        state = np.array(state, dtype=np.float32)
        done = False
        total_reward = 0

        while not done:
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.tensor(state).unsqueeze(0).to(device)
                    q_values = model(state_tensor)
                    action = q_values.argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = np.array(next_state, dtype=np.float32)

            replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            # Training step
            if len(replay_buffer) >= batch_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(
                    batch_size)

                states = torch.tensor(states).to(device)
                actions = torch.tensor(actions).unsqueeze(1).to(device)
                rewards = torch.tensor(rewards).to(device)
                next_states = torch.tensor(next_states).to(device)
                dones = torch.tensor(dones).to(device)

                current_q = model(states).gather(1, actions)
                with torch.no_grad():
                    max_next_q = target_model(next_states).max(1)[0]
                    target_q = rewards + gamma * max_next_q * (~dones)

                target_q = target_q.unsqueeze(1)
                loss = criterion(current_q, target_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Update epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Update target network
        if episode % target_update_freq == 0:
            target_model.load_state_dict(model.state_dict())

        print(
            f"Episode {episode+1} - Total reward: {total_reward:.2f} - Epsilon: {epsilon:.3f}")

    env.close()

    return model


if __name__ == "__main__":
    model = train()

    # Save the trained model
    torch.save(model.state_dict(), "dqn_cartpole.pth")
