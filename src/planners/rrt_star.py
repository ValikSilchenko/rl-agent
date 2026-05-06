from .base import BasePlanner
import numpy as np

class RRTStarPlanner(BasePlanner):
    def plan(self, state):
        # Заглушка
        return 0.4, 0.0

    def reset(self, goal, static_map=None):
        pass
