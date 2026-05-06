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

    def is_occupied(self, pos: np.ndarray, radius: float = 0.0) -> bool:
        """
        Проверяет, занята ли область вокруг точки с учётом радиуса робота.
        Если радиус == 0, проверяется только точная ячейка.
        Иначе проверяются все ячейки, пересекающиеся с кругом радиуса radius.
        """
        if radius <= 0.0:
            # Проверка одиночной ячейки (старая логика)
            gx = int(pos[0] / self.resolution)
            gy = int(pos[1] / self.resolution)
            if 0 <= gx < self.grid_width and 0 <= gy < self.grid_height:
                return self.grid[gx, gy] == 1
            return True  # за пределами карты считаем занято

        # Проверяем все ячейки, которые могут быть затронуты кругом радиуса radius
        min_x = pos[0] - radius
        max_x = pos[0] + radius
        min_y = pos[1] - radius
        max_y = pos[1] + radius

        # Преобразуем в индексы сетки с отсечением по границам
        gx_min = max(0, int(min_x / self.resolution))
        gx_max = min(self.grid_width - 1, int(max_x / self.resolution))
        gy_min = max(0, int(min_y / self.resolution))
        gy_max = min(self.grid_height - 1, int(max_y / self.resolution))

        for gx in range(gx_min, gx_max + 1):
            for gy in range(gy_min, gy_max + 1):
                if self.grid[gx, gy] == 1:
                    # Нашли занятую ячейку, теперь проверим расстояние до центра круга
                    cell_center_x = (gx + 0.5) * self.resolution
                    cell_center_y = (gy + 0.5) * self.resolution
                    # Если хотя бы угол ячейки ближе радиуса, считаем занятой (упрощённо)
                    if (cell_center_x - pos[0])**2 + (cell_center_y - pos[1])**2 <= (radius + self.resolution * 0.5)**2:
                        return True
        return False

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
