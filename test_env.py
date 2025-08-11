import gymnasium as gym
import random

env = gym.make('CartPole-v1', render_mode='human')

episodes = 10
for episode in range(episodes):
    state = env.reset()
    done = False
    score = 0

    while not done:
        action = random.choice([0, 1])
        observation, reward, done, info, _ = env.step(action)

        score += reward

    print(f"Episode {episode + 1}: {score}")

env.close()
