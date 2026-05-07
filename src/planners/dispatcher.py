from typing import Tuple, Dict, Any

from src.config import Config
from src.planners.base import BasePlanner
from src.planners.astar import AStarPlanner
from src.planners.dstar_lite import DStarLitePlanner
from src.planners.rrt_star import RRTStarPlanner
from src.planners.dwa import DWAPlanner
from src.planners.teb import TEBPlanner

class PlannerDispatcher:
    def __init__(self, config: Config, static_map, goal):
        """
        Управляет набором планировщиков, обеспечивает переключение и аварийный режим.
        """
        self.config = config
        self.static_map = static_map
        self.goal = goal
        self.current_planner_index = None

        # Инициализация всех планировщиков (жёстко, как в оригинале)
        self.planners: list[BasePlanner] = [
            AStarPlanner(),
            DStarLitePlanner(),
            RRTStarPlanner(),
            DWAPlanner(),
            TEBPlanner()
        ]
        # Определяем резервный планировщик по имени из конфига
        fallback_name = config.planners.safety_fallback
        if fallback_name == "DWA":
            self.safety_planner = DWAPlanner()
        else:
            # на случай других вариантов – пока только DWA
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
