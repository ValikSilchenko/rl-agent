import numpy as np
from src.planners.base import BasePlanner

class AStarPlanner(BasePlanner):
    """ Глобальный планировщик A* на сетке занятости. (Упрощённая заглушка) """
    def plan(self, state: dict) -> tuple:
        # Возвращает небольшую скорость в направлении цели
        robot_pos = state['robot_pos']
        goal = state['goal']
        direction = goal - robot_pos
        dist = np.linalg.norm(direction)
        if dist < 0.5:
            return 0.0, 0.0
        v = 0.5  # фиксированная скорость
        omega = 0.0
        return v, omega

    def reset(self, goal, static_map=None):
        pass
