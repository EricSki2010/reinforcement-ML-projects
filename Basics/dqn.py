import torch
import torch.nn as nn
import random
from collections import deque
class DQN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def size(self):
        return len(self.buffer)
    
GAMMA = 0.99
LEARNING_RATE = 0.0005
BATCH_SIZE = 64
BUFFER_CAPACITY = 10000
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995    

def train_step(policy_net, target_net, buffer, optimizer):
    if buffer.size() < BATCH_SIZE:
        return

    batch = buffer.sample(BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)

    states      = torch.FloatTensor(states)
    actions     = torch.LongTensor(actions)
    rewards     = torch.FloatTensor(rewards)
    next_states = torch.FloatTensor(next_states)
    dones       = torch.FloatTensor(dones)

    # predicted Q values for actions we actually took
    predicted_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    # Bellman target
    with torch.no_grad():
        max_next_q = target_net(next_states).max(1).values
        target_q = rewards + GAMMA * max_next_q * (1 - dones)

    loss = nn.MSELoss()(predicted_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()



import gymnasium as gym

def main():
    env = gym.make("CartPole-v1")
    
    policy_net = DQN(4, 128, 2)
    target_net = DQN(4, 128, 2)
    target_net.load_state_dict(policy_net.state_dict())
    
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
    buffer = ReplayBuffer(BUFFER_CAPACITY)
    
    epsilon = EPSILON_START
    update_target_every = 10
    episode = 0

    while True:
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            # epsilon greedy action selection
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q_values = policy_net(torch.FloatTensor(state))
                    action = q_values.argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.push(state, action, reward, next_state, float(done))
            train_step(policy_net, target_net, buffer, optimizer)

            state = next_state
            total_reward += reward

        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        scheduler.step()
        episode += 1

        if episode % update_target_every == 0:
            target_net.load_state_dict(policy_net.state_dict())
        print(f"Episode {episode} | Reward: {total_reward:.0f} | Epsilon: {epsilon:.3f}")
        if episode > 100 and total_reward >= 475:
            torch.save(policy_net.state_dict(), "cartpole_solved.pth")
            print("Weights saved!")
            break
    
if __name__ == "__main__":
    main()