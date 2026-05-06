import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class WorldModel(nn.Module):
    """
    Реккурентная модель мира (RSSM) для предсказания следующего состояния и награды.
    Принимает объединённый вектор состояния и one-hot действия, возвращает прогноз.
    """
    def __init__(self, state_dim: int, action_dim: int, config: dict):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        hidden = config['model']['rssm_hidden']
        self.hidden_size = hidden
        stoch_size = config['model']['stochastic_size']
        disc = config['model']['discrete_categories']
        self.stoch_shape = (stoch_size, disc)  # 32 категории по 32 класса

        # Encoder: state -> deterministic hidden
        self.encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden)
        )
        # GRU для детерминированного состояния
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        # Выходные головки
        self.state_head = nn.Linear(hidden, state_dim)
        self.reward_head = nn.Linear(hidden, 1)
        # Параметры для априорного и апостериорного распределений (не используются в полной мере для упрощения)
        # В полноценной реализации здесь будут распределения категориальных переменных.

    def forward(self, state: torch.Tensor, action: torch.Tensor, hidden: torch.Tensor = None):
        """
        state: (batch, state_dim)
        action: (batch, action_dim) one-hot
        hidden: (1, batch, hidden) – начальное детерминированное состояние GRU.
        Возвращает (next_state_pred, reward_pred, new_hidden)
        """
        x = torch.cat([state, action], dim=-1)  # (batch, state_dim+action_dim)
        x = self.encoder(x).unsqueeze(1)        # (batch, 1, hidden)
        if hidden is None:
            hidden = torch.zeros(1, x.size(0), self.hidden_size, device=x.device)
        out, new_hidden = self.rnn(x, hidden)   # out: (batch, 1, hidden)
        out = out.squeeze(1)                    # (batch, hidden)
        next_state = self.state_head(out)
        reward = self.reward_head(out)
        return next_state, reward, new_hidden

    def predict(self, state: np.ndarray, action: int, hidden=None):
        """
        Интерфейс для вызова из Python. Принимает numpy-вектор и индекс действия,
        возвращает следующий state и reward как numpy. Сохраняет скрытое состояние для следующего шага.
        """
        device = next(self.parameters()).device
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        action_t = torch.zeros(1, self.action_dim, device=device)
        action_t[0, action] = 1.0
        with torch.no_grad():
            next_state_t, reward_t, new_hidden = self.forward(state_t, action_t, hidden)
        return next_state_t.cpu().numpy().flatten(), reward_t.item(), new_hidden

    def loss(self, batch: dict) -> torch.Tensor:
        """
        Вычисляет одношаговую ошибку прогноза состояния и награды (формула 8).
        batch содержит: states, actions, next_states, rewards (тензоры).
        """
        states = batch['states']        # (batch, state_dim)
        actions = batch['actions']      # (batch, action_dim) one-hot
        next_states = batch['next_states']
        rewards = batch['rewards']
        # Прогноз
        pred_next, pred_reward, _ = self.forward(states, actions)
        loss_state = F.mse_loss(pred_next, next_states)
        loss_reward = F.mse_loss(pred_reward, rewards)
        return loss_state + loss_reward
