import gym
import numpy as np
from typing import Tuple, Optional, Dict, Any
from .robot import Robot
from .dynamic_obstacle import DynamicObstacle
from .static_map import StaticMap
from ..planners.dispatcher import PlannerDispatcher
from ..utils.normalizer import normalize_state


class NavigationEnv(gym.Env):
    """
    Основная среда навигации, совместимая с OpenAI Gym.
    Действие – индекс планировщика (0..4).
    Возвращает нормализованный вектор состояния.
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.map_size = config['env']['map_size']
        self.max_obstacles = config['env']['max_obstacles']
        self.max_dynamic_objects = config['env']['max_dynamic_objects']
        self.sensor_range = config['env']['sensor_range']
        self.robot = Robot(config['robot'])
        self.static_map = StaticMap(self.map_size)
        self.dynamic_objects: list[DynamicObstacle] = []
        self.goal = None
        self.dispatcher = None  # будет инициализирован при сбросе
        self.previous_action = None  # для штрафа смены планировщика
        self.step_count = 0
        self.max_steps = 500  # максимальная длина эпизода

        # Пространства действий и наблюдений (настраиваются после расчёта размера состояния)
        self.action_space = gym.spaces.Discrete(5)
        obs_dim = self._compute_state_dim()
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

    def _compute_state_dim(self):
        """ Вычисляет размерность вектора состояния на основе конфигурации. """
        # Положение (3) + скорости (2) + относительная цель (3) + локальная сетка (sensor_grid_size^2) + динамические объекты (4*m)
        grid_res = 0.5  # разрешение сетки в метрах на ячейку
        self.grid_cells = int(self.sensor_range / grid_res)  # n
        self.grid_size = self.grid_cells ** 2
        self.m = self.max_dynamic_objects
        return 3 + 2 + 3 + self.grid_size + 4 * self.m

    def reset(self) -> np.ndarray:
        """ Сброс среды: случайная генерация карты, целей, препятствий. """
        self.static_map.random_obstacles(self.max_obstacles)
        self.robot.reset_to_random()
        self.goal = self._random_free_cell()
        self.dynamic_objects = [DynamicObstacle.random(self.map_size) for _ in
                                range(np.random.randint(0, self.max_dynamic_objects + 1))]
        self.previous_action = None
        self.step_count = 0
        self.dispatcher = PlannerDispatcher(self.config, self.static_map, self.goal)
        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Выполняет шаг симуляции.
        action: индекс планировщика (0..4).
        Возвращает (наблюдение, награда, done, info).
        """
        self.step_count += 1

        # Получение скоростей от диспетчера
        v, omega, used_fallback = self.dispatcher.select_and_execute(action, self._get_full_state())
        # Применение к роботу
        dt = 0.1  # шаг времени 100 мс
        self.robot.apply_control(v, omega, dt)
        # Обновление динамических препятствий
        for obj in self.dynamic_objects:
            obj.update(dt)

        # Проверка столкновений
        collision = self._check_collision()
        goal_reached = np.linalg.norm(self.robot.pos - self.goal) < 0.5

        # Вычисление награды по формуле (6)
        reward = self._compute_reward(action, used_fallback, collision, goal_reached)

        done = goal_reached or collision or (self.step_count >= self.max_steps)
        info = {'collision': collision, 'goal_reached': goal_reached, 'fallback': used_fallback}

        self.previous_action = action
        return self._get_obs(), reward, done, info

    def _get_full_state(self) -> Dict[str, Any]:
        """ Возвращает словарь со всеми данными о среде для планировщиков. """
        return {
            'robot_pos': self.robot.pos,
            'robot_theta': self.robot.theta,
            'robot_vel': self.robot.velocity,
            'goal': self.goal,
            'static_map': self.static_map,
            'dynamic_objects': [obj.get_state() for obj in self.dynamic_objects],
            'sensor_range': self.sensor_range
        }

    def _get_obs(self) -> np.ndarray:
        """ Формирует нормализованный вектор наблюдения. """
        raw_state = {
            'robot_x': self.robot.pos[0],
            'robot_y': self.robot.pos[1],
            'robot_theta': self.robot.theta,
            'robot_v': self.robot.velocity[0],
            'robot_omega': self.robot.velocity[1],
            'goal_dx': self.goal[0] - self.robot.pos[0],
            'goal_dy': self.goal[1] - self.robot.pos[1],
            'goal_dist': np.linalg.norm(self.robot.pos - self.goal),
            'local_grid': self.static_map.get_local_grid(self.robot.pos, self.sensor_range, self.grid_cells),
            'dynamic_objects': [obj.get_state() for obj in self.dynamic_objects]
        }
        return normalize_state(raw_state, self.config)

    def _check_collision(self) -> bool:
        """ Проверяет столкновение робота со статическими и динамическими препятствиями. """
        # Упрощённо: проверка по расстоянию до препятствий (радиус робота 0.3 м)
        if self.static_map.is_occupied(self.robot.pos):
            return True
        for obj in self.dynamic_objects:
            if np.linalg.norm(self.robot.pos - obj.pos) < 0.3:
                return True
        return False

    def _compute_reward(self, action, used_fallback, collision, goal_reached):
        """ Вычисляет награду согласно формуле (6). """
        # Коэффициенты из конфига (можно добавить)
        k_goal = 2.0
        k_coll = -1.0
        k_time = -0.01
        k_change = -0.1
        k_path = -0.01  # штраф за длину пути (на метр)

        reward = 0.0
        if goal_reached:
            reward += k_goal
        if collision:
            reward += k_coll
        # Штраф за время (всегда)
        reward += k_time
        # Штраф за смену планировщика
        if self.previous_action is not None and action != self.previous_action:
            reward += k_change
        # Штраф за пройденный путь (линейное перемещение)
        reward += k_path * self.robot.path_increment  # свойство, которое сбрасывается после каждого шага
        if used_fallback:
            reward -= 0.1  # дополнительный штраф за использование аварийного планировщика
        return reward

    def _random_free_cell(self) -> np.ndarray:
        """ Возвращает случайную свободную позицию на карте. """
        while True:
            pos = np.random.uniform(0, self.map_size[0], 2)
            if not self.static_map.is_occupied(pos):
                return pos

    def render(self, mode='human'):
        # Заглушка, можно добавить визуализацию
        pass
