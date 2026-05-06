import numpy as np
from collections import deque
import random

class ReplayBuffer:
    """ Кольцевой буфер для хранения переходов. """
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, next_state, reward, done):
        self.buffer.append((state, action, next_state, reward, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, next_states, rewards, dones = zip(*batch)
        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'next_states': np.array(next_states),
            'rewards': np.array(rewards).reshape(-1, 1),
            'dones': np.array(dones)
        }

    def __len__(self):
        return len(self.buffer)
