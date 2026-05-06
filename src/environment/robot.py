import numpy as np

from src.config import RobotConfig

class Robot:
    def __init__(self, config: RobotConfig):
        """ Модель мобильного робота с дифференциальным приводом. """
        self.max_linear = config.max_linear_velocity
        self.max_angular = config.max_angular_velocity
        self.max_linear_acc = config.max_linear_accel
        self.max_angular_acc = config.max_angular_accel
        self.pos = np.zeros(2)
        self.theta = 0.0
        self.velocity = np.zeros(2)  # линейная, угловая
        self.path_increment = 0.0

    def apply_control(self, v_cmd: float, omega_cmd: float, dt: float):
        """ Применяет команды скоростей с учётом ограничений ускорений. """
        # Ограничение ускорений
        v_curr, omega_curr = self.velocity
        v_new = v_curr + np.clip(v_cmd - v_curr, -self.max_linear_acc * dt, self.max_linear_acc * dt)
        omega_new = omega_curr + np.clip(omega_cmd - omega_curr, -self.max_angular_acc * dt, self.max_angular_acc * dt)
        # Ограничение скоростей
        v_new = np.clip(v_new, -self.max_linear, self.max_linear)
        omega_new = np.clip(omega_new, -self.max_angular, self.max_angular)
        self.velocity = np.array([v_new, omega_new])
        # Обновление положения
        self.theta += omega_new * dt
        self.pos += v_new * np.array([np.cos(self.theta), np.sin(self.theta)]) * dt
        # Пройденный путь за шаг
        self.path_increment = np.abs(v_new) * dt

    def reset_to_random(self):
        """ Сброс робота в случайное положение и ориентацию. """
        self.pos = np.random.uniform(1, 9, 2)  # пример, будет переопределено окружением
        self.theta = np.random.uniform(-np.pi, np.pi)
        self.velocity = np.zeros(2)
        self.path_increment = 0.0
