import numpy as np
from src.planners.base import BasePlanner

class DStarLitePlanner(BasePlanner):
    def plan(self, state):
        # Заглушка: реактивное движение к цели с небольшим случайным шумом
        robot_pos = state['robot_pos']
        goal = state['goal']
        to_goal = goal - robot_pos
        angle = np.arctan2(to_goal[1], to_goal[0])
        robot_theta = state['robot_theta']
        omega = np.clip(angle - robot_theta, -0.5, 0.5)
        v = 0.5
        return v, omega

    def reset(self, goal, static_map=None):
        pass
