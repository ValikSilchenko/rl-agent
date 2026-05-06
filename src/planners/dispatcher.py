from typing import Tuple, Dict, Any
from .base import BasePlanner
from .astar import AStarPlanner
from .dstarlite import DStarLitePlanner
from .rrt_star import RRTStarPlanner
from .dwa import DWAPlanner
from .teb import TEBPlanner

class PlannerDispatcher:
    """
    Управляет набором планировщиков, обеспечивает переключение и аварийный режим.
    """
    def __init__(self, config: Dict[str, Any], static_map, goal):
        self.config = config
        self.static_map = static_map
        self.goal = goal
        self.current_planner_index = None
        # Инициализация конкретных планировщиков
        self.planners = [
            AStarPlanner(),
            DStarLitePlanner(),
            RRTStarPlanner(),
            DWAPlanner(),
            TEBPlanner()
        ]
        # Планировщик безопасности
        self.safety_planner = DWAPlanner()

    def select_and_execute(self, action: int, state: Dict[str, Any]) -> Tuple[float, float, bool]:
        """
        Выбирает планировщик по индексу action, при необходимости сбрасывает его,
        вызывает plan и возвращает скорости. Если план невозможен или сработал
        аварийный режим, использует safety_planner. Возвращает флаг used_fallback.
        """
        used_fallback = False
        # Если сменился планировщик, сбрасываем новый
        if action != self.current_planner_index:
            self.planners[action].reset(self.goal, self.static_map)
            self.current_planner_index = action

        planner = self.planners[action]
        try:
            v, omega = planner.plan(state)
        except Exception:
            v, omega = 0.0, 0.0
            used_fallback = True

        # Если планировщик вернул нулевые скорости (сигнал ошибки), включаем DWA
        if v == 0.0 and omega == 0.0:
            v, omega = self.safety_planner.plan(state)
            used_fallback = True

        return v, omega, used_fallback
