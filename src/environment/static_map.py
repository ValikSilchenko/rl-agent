import numpy as np

class StaticMap:
    """ Представление статической карты занятости. """
    def __init__(self, map_size: tuple, resolution: float = 0.5):
        self.map_size = map_size
        self.resolution = resolution
        self.grid_width = int(map_size[0] / resolution)
        self.grid_height = int(map_size[1] / resolution)
        self.grid = np.zeros((self.grid_width, self.grid_height), dtype=np.uint8)  # 0 - свободно, 1 - занято

    def random_obstacles(self, num_obstacles: int):
        """ Случайно расставляет занятые ячейки. """
        self.grid[:] = 0
        for _ in range(num_obstacles):
            x = np.random.randint(0, self.grid_width)
            y = np.random.randint(0, self.grid_height)
            self.grid[x, y] = 1

    def is_occupied(self, pos: np.ndarray) -> bool:
        """ Проверяет, занята ли точка на карте (с точностью до разрешения). """
        gx = int(pos[0] / self.resolution)
        gy = int(pos[1] / self.resolution)
        if 0 <= gx < self.grid_width and 0 <= gy < self.grid_height:
            return self.grid[gx, gy] == 1
        return True  # за пределами карты считаем занято

    def get_local_grid(self, robot_pos: np.ndarray, sensor_range: float, grid_cells: int) -> np.ndarray:
        """
        Возвращает локальную квадратную сетку размером grid_cells x grid_cells, где каждая ячейка равна 1, если соответствующий участок занят, иначе 0.
        Сторона квадрата соответствует 2*sensor_range.
        """
        half = sensor_range
        local_grid = np.zeros((grid_cells, grid_cells), dtype=np.float32)
        # Перебираем ячейки локальной сетки
        for i in range(grid_cells):
            for j in range(grid_cells):
                # Координаты центра ячейки в глобальной системе
                x = robot_pos[0] - half + (i + 0.5) * (2*half / grid_cells)
                y = robot_pos[1] - half + (j + 0.5) * (2*half / grid_cells)
                local_grid[i, j] = 1.0 if self.is_occupied(np.array([x, y])) else 0.0
        return local_grid
