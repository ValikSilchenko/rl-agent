import numpy as np
from src.agent.world_model import WorldModel

class Agent:
    """
    Выбирает планировщик, максимизируя ожидаемое дисконтированное вознаграждение
    через прогнозирование моделью мира на горизонте H.
    """
    def __init__(self, world_model: WorldModel, horizon: int, discount: float, action_dim: int):
        self.world_model = world_model
        self.horizon = horizon
        self.discount = discount
        self.action_dim = action_dim

    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        Возвращает индекс лучшего планировщика.
        Если epsilon > 0, то с вероятностью epsilon выбирается случайное действие.
        """
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)

        best_action = 0
        best_value = -np.inf
        for a in range(self.action_dim):
            value = self._evaluate_action(state, a)
            if value > best_value:
                best_value = value
                best_action = a
        return best_action

    def _evaluate_action(self, state: np.ndarray, action: int) -> float:
        """
        Прогоняет модель на H шагов, используя одно и то же действие,
        и вычисляет накопленное дисконтированное вознаграждение.
        """
        total_reward = 0.0
        current_state = state.copy()
        hidden = None
        for k in range(self.horizon):
            next_state, reward, hidden = self.world_model.predict(current_state, action, hidden)
            total_reward += (self.discount ** k) * reward
            current_state = next_state
        return total_reward
