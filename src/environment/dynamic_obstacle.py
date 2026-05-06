import numpy as np

class DynamicObstacle:
    """ Динамическое препятствие с постоянной скоростью. """
    def __init__(self, pos: np.ndarray, vel: np.ndarray):
        self.pos = pos
        self.vel = vel

    @classmethod
    def random(cls, map_size: tuple):
        pos = np.random.uniform(0, map_size[0], 2)
        speed = np.random.uniform(0.1, 0.5)
        angle = np.random.uniform(-np.pi, np.pi)
        vel = speed * np.array([np.cos(angle), np.sin(angle)])
        return cls(pos, vel)

    def update(self, dt: float):
        self.pos += self.vel * dt
        # Простое отражение от границ (можно усложнить)
        # Здесь оставим как есть, для простоты – препятствия могут выходить за пределы,
        # но это допустимо для демонстрации
        pass

    def get_state(self) -> dict:
        """ Возвращает относительные координаты и скорость (будут нормализованы позже). """
        return {'rel_x': self.pos[0], 'rel_y': self.pos[1], 'vx': self.vel[0], 'vy': self.vel[1]}
