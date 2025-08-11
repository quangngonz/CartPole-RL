import torch
import gymnasium as gym
import numpy as np
from utils.DQN_model import DQN


def run_until_fall(model_path):
    env = gym.make('CartPole-v1', render_mode='human')
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n

    device = torch.device("mps" if torch.backends.mps.is_available(
    ) else "cuda" if torch.cuda.is_available() else "cpu")

    model = DQN(input_dim, output_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    state, _ = env.reset()
    state = np.array(state, dtype=np.float32)
    import time
    done = False
    start_time = time.time()

    while not done:
        elapsed = time.time() - start_time
        print(f"Elapsed time: {elapsed:.2f} seconds", end='\r')
        with torch.no_grad():
            state_tensor = torch.tensor(state).unsqueeze(0).to(device)
            q_values = model(state_tensor)
            action = q_values.argmax().item()

        next_state, reward, done, _, _ = env.step(action)
        state = np.array(next_state, dtype=np.float32)

    env.close()
    print(
        f"\nPole fell. Total time: {elapsed:.2f} seconds. Stopping inference.")


if __name__ == "__main__":
    run_until_fall("dqn_cartpole.pth")
