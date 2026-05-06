from .base import BasePlanner
import numpy as np

class TEBPlanner(BasePlanner):
    def plan(self, state):
        # Заглушка
        return 0.5, 0.0

    def reset(self, goal, static_map=None):
        pass
