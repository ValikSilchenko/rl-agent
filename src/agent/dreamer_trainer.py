import torch
import torch.optim as optim
import numpy as np
from .world_model import WorldModel
from .replay_buffer import ReplayBuffer
from .agent import Agent
from .safety_monitor import SafetyMonitor
from ..environment.env import NavigationEnv

class DreamerTrainer:
    """
    Организует процесс обучения по методологии DreamerV3:
    сбор опыта, обновление модели мира, обучение актора-критика (пока упрощённо).
    """
    def __init__(self, env: NavigationEnv, config: dict):
        self.env = env
        self.config = config
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.n
        self.horizon = config['agent']['horizon']
        self.discount = config['agent']['discount']
        self.batch_size = config['training']['batch_size']
        self.collect_steps = config['training']['collect_steps_per_update']

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.world_model = WorldModel(self.state_dim, self.action_dim, config['agent']).to(device)
        self.optimizer = optim.Adam(self.world_model.parameters(), lr=config['agent']['model']['learning_rate'])
        self.replay_buffer = ReplayBuffer(config['training']['buffer_capacity'])
        self.agent = Agent(self.world_model, self.horizon, self.discount, self.action_dim)
        self.safety_monitor = SafetyMonitor(config['agent']['safety_threshold'])

        self.total_steps = 0
        self.episode = 0

    def train(self, num_steps: int):
        """ Основной цикл обучения. """
        state = self.env.reset()
        episode_reward = 0.0
        for step in range(num_steps):
            # Выбор действия (с epsilon-greedy для исследования)
            epsilon = max(0.0, 1.0 - step / 10000)  # убывающее
            action = self.agent.select_action(state, epsilon)
            next_state, reward, done, info = self.env.step(action)
            episode_reward += reward

            # Запись в буфер
            self.replay_buffer.push(state, action, next_state, reward, done)

            # Проверка безопасности (если доступен монитор)
            if self.safety_monitor is not None:
                # Прогноз состояния для ошибки
                pred_next, _, _ = self.world_model.predict(state, action)
                self.safety_monitor.update(pred_next, next_state)
                if self.safety_monitor.is_unsafe():
                    # В реальной системе здесь можно включить аварийный DWA,
                    # но для обучения просто логируем
                    pass

            state = next_state
            if done:
                print(f"Episode {self.episode}: reward={episode_reward:.2f}, steps={step}")
                state = self.env.reset()
                episode_reward = 0.0
                self.episode += 1

            # Обновление модели мира после накопления достаточного опыта
            if len(self.replay_buffer) >= self.batch_size:
                batch = self.replay_buffer.sample(self.batch_size)
                # Преобразование в тензоры
                states_t = torch.FloatTensor(batch['states']).to(self.world_model.device)
                actions_t = torch.LongTensor(batch['actions']).to(self.world_model.device)
                actions_onehot = torch.zeros(actions_t.size(0), self.action_dim, device=states_t.device)
                actions_onehot.scatter_(1, actions_t.unsqueeze(1), 1.0)
                next_states_t = torch.FloatTensor(batch['next_states']).to(self.world_model.device)
                rewards_t = torch.FloatTensor(batch['rewards']).to(self.world_model.device)

                world_loss = self.world_model.loss({
                    'states': states_t,
                    'actions': actions_onehot,
                    'next_states': next_states_t,
                    'rewards': rewards_t
                })
                self.optimizer.zero_grad()
                world_loss.backward()
                self.optimizer.step()

            self.total_steps += 1

        # Здесь должно быть обучение актора-критика на воображаемых траекториях,
        # но для демонстрации структуры опущено.
        print("Training finished.")
