import torch
import gymnasium as gym
from dqn import DQN

env = gym.make("CartPole-v1", render_mode="human")
policy_net = DQN(4, 128, 2)
policy_net.load_state_dict(torch.load("cartpole_solved.pth"))
policy_net.eval()

for episode in range(10):
    state, _ = env.reset()
    total_reward = 0
    done = False

    while not done:
        with torch.no_grad():
            q_values = policy_net(torch.FloatTensor(state))
            action = q_values.argmax().item()

        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward

    print(f"Episode {episode + 1} | Reward: {total_reward}")

env.close()