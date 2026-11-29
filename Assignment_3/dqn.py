"""DQN and DDQN agent: the Q-network, the replay memory and the learning step."""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Takes a state and outputs one Q-value per action."""

    def __init__(self, n_states, n_actions, hidden_size=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_states, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(self, state):
        return self.layers(state)


class ReplayMemory:
    """Stores past transitions; the oldest ones are dropped when it is full."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated):
        self.buffer.append((state, action, reward, next_state, terminated))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminated = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(terminated, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN agent. With double=True it becomes a DDQN agent (only the target changes)."""

    def __init__(self, n_states, n_actions, double, gamma, lr, memory_size,
                 batch_size, target_update):
        self.n_actions = n_actions
        self.double = double
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update  # copy policy -> target every N learning steps

        self.policy_net = QNetwork(n_states, n_actions)
        self.target_net = QNetwork(n_states, n_actions)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayMemory(memory_size)
        self.learn_steps = 0

    def select_action(self, state, epsilon):
        """Epsilon-greedy: a random action with probability epsilon, else the best one."""
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            q_values = self.policy_net(torch.tensor(state, dtype=torch.float32))
        return int(q_values.argmax())

    def learn(self):
        """One gradient step on a random batch from the replay memory."""
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, terminated = self.memory.sample(self.batch_size)

        # Q(s, a) for the actions that were actually taken
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double:
                # DDQN: the policy net picks the next action, the target net scores it
                best_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, best_actions).squeeze(1)
            else:
                # DQN: the target net both picks and scores the next action
                next_q = self.target_net(next_states).max(1).values
            # no future reward after a terminal state
            targets = rewards + self.gamma * next_q * (1 - terminated)

        loss = nn.functional.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
