import numpy as np

class SafetyMonitor:
    """
    Контролирует ошибку прогнозирования модели мира и при превышении порога
    рекомендует включение безопасного режима.
    """
    def __init__(self, threshold: float, window_size: int = 10):
        self.threshold = threshold
        self.window_size = window_size
        self.errors = []  # храним последние ошибки

    def update(self, predicted_state: np.ndarray, actual_state: np.ndarray):
        """ Обновляет скользящее среднее ошибки. """
        error = np.mean((predicted_state - actual_state) ** 2)
        self.errors.append(error)
        if len(self.errors) > self.window_size:
            self.errors.pop(0)

    def is_unsafe(self) -> bool:
        """ Возвращает True, если средняя ошибка превысила порог. """
        if len(self.errors) < self.window_size:
            return False
        avg_error = np.mean(self.errors)
        return avg_error > self.threshold
