import numpy as np
from src.planners.base import BasePlanner

class RRTStarPlanner(BasePlanner):
    def plan(self, state):
        # Заглушка
        return 0.4, 0.0

    def reset(self, goal, static_map=None):
        pass
