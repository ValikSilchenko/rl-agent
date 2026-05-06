import math
import numpy as np
from typing import Tuple
from src.planners.base import BasePlanner


class DWAPlanner(BasePlanner):
    """
    Локальный планировщик Dynamic Window Approach (DWA).
    Полная реализация алгоритма для навигации и избегания препятствий.
    """

    def __init__(self, config: dict = None):
        # Параметры робота и алгоритма
        self.max_speed = 2.0  # м/с
        self.min_speed = 0.0  # м/с
        self.max_yawrate = np.deg2rad(40.0)  # рад/с
        self.max_accel = 1.0  # м/с^2
        self.max_dyawrate = np.deg2rad(40.0)  # рад/с^2
        self.v_resolution = 0.05  # м/с
        self.yawrate_resolution = np.deg2rad(2.0)  # рад/с
        self.dt = 0.1  # с
        self.predict_time = 2.0  # с
        self.robot_radius = 0.3  # м

        # Веса для оценочной функции
        self.heading_weight = 0.1
        self.clearance_weight = 1.0
        self.velocity_weight = 0.2

        self.goal = None
        if config:
            self._update_config(config)

    def _update_config(self, config: dict):
        # Обновление параметров из словаря конфигурации
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def plan(self, state: dict) -> Tuple[float, float]:
        """
        Рассчитывает оптимальные скорости (v, omega) на один шаг.
        Требует: 'robot_pos' (x, y), 'robot_theta' (yaw), 'robot_vel' (v, omega),
                 'goal' (x, y) и 'obstacles' (np.array Nx2).
        """
        # Извлечение данных о текущем состоянии
        x, y = state['robot_pos']
        theta = state['robot_theta']
        v, omega = state['robot_vel']
        goal = state['goal']
        obstacles = state.get('obstacles', np.empty((0, 2)))

        # 1. Создание динамического окна (пространства возможных скоростей)
        dw = self._calc_dynamic_window(v, omega)

        # 2. Поиск оптимальной команды в динамическом окне
        best_v, best_omega = self._find_best_velocity(dw, x, y, theta, goal, obstacles)

        return best_v, best_omega

    def _calc_dynamic_window(self, v, omega):
        """Вычисляет диапазоны допустимых скоростей."""
        # Диапазон скоростей, достижимых с учётом ускорения за время dt
        vs = [self.min_speed, self.max_speed, -self.max_yawrate, self.max_yawrate]
        vd = [v - self.max_accel * self.dt, v + self.max_accel * self.dt,
              omega - self.max_dyawrate * self.dt, omega + self.max_dyawrate * self.dt]

        # Итоговое окно — пересечение абсолютных ограничений и достижимых скоростей
        dw = [max(vs[0], vd[0]), min(vs[1], vd[1]),
              max(vs[2], vd[2]), min(vs[3], vd[3])]
        return dw

    def _find_best_velocity(self, dw, x, y, theta, goal, obstacles):
        """Перебирает скорости в динамическом окне и выбирает лучшую."""
        best_score = -float('inf')
        best_v, best_omega = 0.0, 0.0

        # Перебор всех возможных скоростей с заданным разрешением
        for v in np.arange(dw[0], dw[1] + self.v_resolution, self.v_resolution):
            for omega in np.arange(dw[2], dw[3] + self.yawrate_resolution, self.yawrate_resolution):

                # Моделирование траектории для пары (v, omega)
                traj = self._predict_trajectory(x, y, theta, v, omega)

                # Оценка траектории
                score = self._evaluate_trajectory(traj, goal, obstacles)

                if score > best_score:
                    best_score = score
                    best_v, best_omega = v, omega

        return best_v, best_omega

    def _predict_trajectory(self, x, y, theta, v, omega):
        """Моделирует траекторию движения на время predict_time."""
        traj = []
        time = 0.0
        while time <= self.predict_time:
            x += v * math.cos(theta) * self.dt
            y += v * math.sin(theta) * self.dt
            theta += omega * self.dt
            traj.append([x, y, theta])
            time += self.dt
        return np.array(traj)

    def _evaluate_trajectory(self, traj, goal, obstacles):
        """Оценивает траекторию по трём критериям."""
        # Критерий 1: Направление к цели (минимальный угол к цели)
        dx = goal[0] - traj[-1, 0]
        dy = goal[1] - traj[-1, 1]
        target_angle = math.atan2(dy, dx)
        heading_error = abs(target_angle - traj[-1, 2])
        heading_score = math.pi - heading_error

        # Критерий 2: Безопасное расстояние до препятствий
        min_dist = self._calc_min_distance_to_obstacles(traj, obstacles)
        clearance_score = min_dist if min_dist < 2 * self.robot_radius else 2 * self.robot_radius

        # Критерий 3: Скорость (поощрение более быстрых траекторий)
        v = (traj[-1, 0] - traj[0, 0]) / self.predict_time
        velocity_score = abs(v)

        # Итоговая взвешенная оценка
        return (self.heading_weight * heading_score +
                self.clearance_weight * clearance_score +
                self.velocity_weight * velocity_score)

    def _calc_min_distance_to_obstacles(self, traj, obstacles):
        """Вычисляет минимальное расстояние от траектории до препятствий."""
        if obstacles.size == 0:
            return float('inf')
        min_dist = float('inf')
        for point in traj:
            for obs in obstacles:
                dist = np.hypot(point[0] - obs[0], point[1] - obs[1])
                if dist < min_dist:
                    min_dist = dist
        return min_dist

    def reset(self, goal: tuple, static_map=None):
        """Сбрасывает целевую точку."""
        self.goal = goal
