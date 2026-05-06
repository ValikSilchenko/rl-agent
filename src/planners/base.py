from abc import ABC, abstractmethod
from typing import Tuple

class BasePlanner(ABC):
    """
    Абстрактный интерфейс планировщика.
    Каждый планировщик должен реализовать методы plan и reset.
    """
    @abstractmethod
    def plan(self, state: dict) -> Tuple[float, float]:
        """
        Принимает полное состояние среды (словарь) и возвращает
        кортеж (линейная скорость, угловая скорость).
        Если путь невозможен, возвращает (0.0, 0.0) и флаг ошибки.
        """
        pass

    @abstractmethod
    def reset(self, goal: tuple, static_map=None):
        """
        Сброс планировщика при переключении на него.
        """
        pass
