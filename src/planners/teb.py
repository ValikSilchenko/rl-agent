import math
import numpy as np
from typing import List, Tuple, Optional
from scipy.optimize import minimize, Bounds, LinearConstraint, NonlinearConstraint
from src.planners.base import BasePlanner


class TEBPlanner(BasePlanner):
    """
    Timed Elastic Band (TEB) local planner.

    Реализует локальную оптимизацию траектории с учётом времени,
    кинематических ограничений и препятствий.
    """

    def __init__(self):
        # Параметры алгоритма
        self.n_points = 50  # Количество точек траектории
        self.dt_ref = 0.1  # Референсное время между точками (с)
        self.max_vel = 1.0  # Максимальная линейная скорость (м/с)
        self.max_omega = 1.0  # Максимальная угловая скорость (рад/с)
        self.max_accel = 0.5  # Максимальное линейное ускорение (м/с^2)
        self.max_domega = 0.5  # Максимальное угловое ускорение (рад/с^2)
        self.robot_radius = 0.3  # Радиус робота (м)
        self.min_obstacle_dist = 0.5  # Минимальное безопасное расстояние до препятствий (м)

        # Веса для целевой функции
        self.w_time = 10.0  # Вес минимизации общего времени
        self.w_path_length = 1.0  # Вес минимизации длины пути
        self.w_obstacle = 200.0  # Вес избегания препятствий
        self.w_velocity = 10.0  # Вес ограничения скорости
        self.w_acceleration = 10.0  # Вес ограничения ускорения
        self.w_smoothness = 5.0  # Вес гладкости траектории

        # Внутренние переменные
        self.static_map = None
        self.goal = None
        self.path = []
        self.path_index = 0

    # ==================================================================
    #   BasePlanner interface
    # ==================================================================
    def plan(self, state: dict) -> Tuple[float, float]:
        """
        Вычисляет скорости для движения по оптимизированной траектории.
        """
        robot_pos = state['robot_pos']
        robot_theta = state['robot_theta']
        goal_world = state['goal']
        obstacles = state.get('obstacles', np.empty((0, 2)))
        dynamic_obstacles = state.get('dynamic_objects', [])

        # Объединяем статические и динамические препятствия
        all_obstacles = self._gather_obstacles(obstacles, dynamic_obstacles)

        # Проверяем необходимость перепланирования
        if (self.goal != goal_world or
                not self.path or
                self.path_index >= len(self.path)):
            self.goal = goal_world
            self.path = self._optimize_trajectory(robot_pos, robot_theta, goal_world, all_obstacles)
            self.path_index = 0

        if not self.path:
            return 0.0, 0.0

        # Следуем по траектории с помощью pure-pursuit
        target = self._get_target_point(robot_pos, robot_theta)
        v, omega = self._compute_velocity(robot_pos, robot_theta, target)
        return v, omega

    def reset(self, goal: Optional[Tuple[float, float]] = None,
              static_map=None):
        """Сброс планировщика при переключении."""
        if goal is not None:
            self.goal = goal
        if static_map is not None:
            self.static_map = static_map
        self.path = []
        self.path_index = 0

    # ==================================================================
    #   Вспомогательные функции
    # ==================================================================
    def _gather_obstacles(self, static_obstacles: np.ndarray,
                          dynamic_objects: list) -> np.ndarray:
        """Объединяет статические и динамические препятствия в один массив."""
        if dynamic_objects:
            dyn_pos = np.array([[obj['rel_x'], obj['rel_y']] for obj in dynamic_objects])
            if static_obstacles.size > 0:
                return np.vstack([static_obstacles, dyn_pos])
            return dyn_pos
        return static_obstacles

    def _get_target_point(self, robot_pos: np.ndarray,
                          robot_theta: float) -> np.ndarray:
        """Pure-pursuit: ближайшая точка траектории в пределах lookahead."""
        look_ahead = 2.0
        target = np.array(self.path[-1])
        for i in range(self.path_index, len(self.path)):
            wp = np.array(self.path[i])
            if np.linalg.norm(wp - robot_pos) <= look_ahead:
                target = wp
                self.path_index = i
        return target

    def _compute_velocity(self, robot_pos: np.ndarray,
                          robot_theta: float,
                          target: np.ndarray) -> Tuple[float, float]:
        """Pure-pursuit контроллер."""
        max_v = 1.0
        max_omega = 1.0
        delta = target - robot_pos
        dist = np.linalg.norm(delta)
        desired_angle = math.atan2(delta[1], delta[0])
        angle_diff = desired_angle - robot_theta
        angle_diff = math.atan2(math.sin(angle_diff), math.cos(angle_diff))
        v = min(max_v, 0.5 * dist)
        omega = max(-max_omega, min(max_omega, 2.0 * angle_diff))
        return v, omega

    # ==================================================================
    #   Оптимизация TEB
    # ==================================================================
    def _optimize_trajectory(self, start: np.ndarray, start_theta: float,
                             goal: np.ndarray, obstacles: np.ndarray) -> List[Tuple[float, float]]:
        """Основная функция оптимизации TEB."""
        # Инициализируем траекторию: прямая линия с равномерным шагом
        init_traj = self._initialize_trajectory(start, start_theta, goal)
        init_dt = np.ones(self.n_points - 1) * self.dt_ref

        # Начальное приближение: [x0, y0, theta0, x1, y1, theta1, ..., dt0, dt1, ...]
        x0 = np.concatenate([init_traj.flatten(), init_dt])

        # Границы переменных
        bounds = self._create_bounds(start, goal)

        # Ограничения (кинематические, препятствия)
        constraints = self._create_constraints(start, goal, obstacles, start_theta)

        # Оптимизация
        result = minimize(
            fun=self._objective_function,
            x0=x0,
            bounds=bounds,
            constraints=constraints,
            method='SLSQP',
            options={'maxiter': 500, 'disp': False}
        )

        if result.success:
            trajectory = result.x[:3 * self.n_points].reshape((self.n_points, 3))
            return [(p[0], p[1]) for p in trajectory]
        else:
            # Возвращаем начальное приближение
            return [(p[0], p[1]) for p in init_traj]

    def _initialize_trajectory(self, start: np.ndarray, start_theta: float,
                               goal: np.ndarray) -> np.ndarray:
        """Генерирует начальное предположение траектории."""
        # Прямая линия
        x = np.linspace(start[0], goal[0], self.n_points)
        y = np.linspace(start[1], goal[1], self.n_points)
        theta = np.linspace(start_theta, start_theta, self.n_points)  # Упрощение
        return np.column_stack([x, y, theta])

    def _create_bounds(self, start: np.ndarray, goal: np.ndarray) -> Bounds:
        """Границы переменных оптимизации."""
        # Позиции: +/- 10 метров от центра
        pos_bound = Bounds(-10, 10)
        # Углы: -pi до pi
        theta_bound = Bounds(-math.pi, math.pi)
        # Временные интервалы: >= 0.01
        dt_bound = Bounds(0.01, 1.0)

        # Для каждой точки траектории
        bounds_list = [pos_bound, pos_bound, theta_bound] * self.n_points
        # Для каждого временного интервала
        bounds_list += [dt_bound] * (self.n_points - 1)

        return Bounds(
            [b.lb for b in bounds_list],
            [b.ub for b in bounds_list]
        )

    def _create_constraints(self, start: np.ndarray, goal: np.ndarray,
                            obstacles: np.ndarray, start_theta: float) -> list:
        """Ограничения оптимизации."""
        constraints = []

        # 1. Фиксированные начальная и конечная точки
        A_start = np.zeros((3, 3 * self.n_points + (self.n_points - 1)))
        A_start[0, 0] = 1;
        A_start[1, 1] = 1;
        A_start[2, 2] = 1
        constraints.append(LinearConstraint(A_start, start[0], start[0]))
        constraints.append(LinearConstraint(A_start, start[1], start[1]))
        constraints.append(LinearConstraint(A_start, start_theta, start_theta))

        A_goal = np.zeros((2, 3 * self.n_points + (self.n_points - 1)))
        A_goal[0, 3 * (self.n_points - 1)] = 1;
        A_goal[1, 3 * (self.n_points - 1) + 1] = 1
        constraints.append(LinearConstraint(A_goal, goal[0], goal[0]))
        constraints.append(LinearConstraint(A_goal, goal[1], goal[1]))

        # 2. Нелинейные ограничения: расстояние до препятствий
        if len(obstacles) > 0:
            for i in range(1, self.n_points - 1):  # кроме start и goal
                constraints.append(NonlinearConstraint(
                    self._make_obstacle_constraint(i, obstacles),
                    self.min_obstacle_dist, np.inf
                ))

        return constraints

    def _make_obstacle_constraint(self, idx: int, obstacles: np.ndarray):
        """Создает функцию ограничения для заданной точки траектории."""

        def constraint_func(x):
            # Извлекаем координаты (xi, yi)
            xi = x[3 * idx]
            yi = x[3 * idx + 1]
            # Минимальное расстояние до всех препятствий
            min_dist = np.inf
            for obs in obstacles:
                dist = math.sqrt((xi - obs[0]) ** 2 + (yi - obs[1]) ** 2)
                if dist < min_dist:
                    min_dist = dist
            return min_dist

        return constraint_func

    def _objective_function(self, x: np.ndarray) -> float:
        """Целевая функция TEB."""
        trajectory = x[:3 * self.n_points].reshape((self.n_points, 3))
        dt = x[3 * self.n_points:]

        # 1. Минимизация общего времени
        time_cost = self.w_time * np.sum(dt)

        # 2. Минимизация длины пути
        path_length = 0.0
        for i in range(self.n_points - 1):
            path_length += math.sqrt(
                (trajectory[i + 1, 0] - trajectory[i, 0]) ** 2 +
                (trajectory[i + 1, 1] - trajectory[i, 1]) ** 2
            )
        path_cost = self.w_path_length * path_length

        # 3. Ограничение скорости
        vel_cost = 0.0
        for i in range(self.n_points - 1):
            v = math.sqrt(
                (trajectory[i + 1, 0] - trajectory[i, 0]) ** 2 +
                (trajectory[i + 1, 1] - trajectory[i, 1]) ** 2
            ) / dt[i]
            if v > self.max_vel:
                vel_cost += (v - self.max_vel) ** 2
        vel_cost *= self.w_velocity

        # 4. Ограничение ускорения
        accel_cost = 0.0
        for i in range(self.n_points - 2):
            v1 = math.sqrt(
                (trajectory[i + 1, 0] - trajectory[i, 0]) ** 2 +
                (trajectory[i + 1, 1] - trajectory[i, 1]) ** 2
            ) / dt[i]
            v2 = math.sqrt(
                (trajectory[i + 2, 0] - trajectory[i + 1, 0]) ** 2 +
                (trajectory[i + 2, 1] - trajectory[i + 1, 1]) ** 2
            ) / dt[i + 1]
            a = (v2 - v1) / dt[i]
            if a > self.max_accel:
                accel_cost += (a - self.max_accel) ** 2
        accel_cost *= self.w_acceleration

        # 5. Гладкость (изменение угла)
        smooth_cost = 0.0
        for i in range(self.n_points - 2):
            angle_diff = abs(trajectory[i + 2, 2] - trajectory[i + 1, 2])
            smooth_cost += angle_diff ** 2
        smooth_cost *= self.w_smoothness

        return time_cost + path_cost + vel_cost + accel_cost + smooth_cost
