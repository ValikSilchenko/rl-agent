import numpy as np

def normalize_state(raw_state: dict, config: dict) -> np.ndarray:
    """
    Преобразует словарь с сырыми данными в нормализованный вектор от -1 до 1.
    """
    # Извлекаем максимальные значения из конфига
    dmax = config['env']['sensor_range']  # максимальная дальность восприятия
    vmax = config['robot']['max_linear_velocity']
    omegamax = config['robot']['max_angular_velocity']

    # Непрерывные параметры
    rx = raw_state['robot_x'] / dmax
    ry = raw_state['robot_y'] / dmax
    rtheta = raw_state['robot_theta'] / np.pi
    rv = raw_state['robot_v'] / vmax
    romega = raw_state['robot_omega'] / omegamax
    gdx = raw_state['goal_dx'] / dmax
    gdy = raw_state['goal_dy'] / dmax
    gdist = raw_state['goal_dist'] / dmax

    # Локальная сетка занятости: 0 -> -1, 1 -> 1
    grid = raw_state['local_grid'] * 2.0 - 1.0  # исходно значения 0 или 1
    grid_flat = grid.flatten()

    # Динамические объекты (до m штук, m задано в config)
    m = config['env']['max_dynamic_objects']
    dyn_objects = raw_state['dynamic_objects']
    dyn_vec = np.zeros(4 * m, dtype=np.float32)
    for i, obj in enumerate(dyn_objects):
        if i >= m:
            break
        # rel_x, rel_y, vx, vy (предполагаем, что они уже в относительных координатах)
        dyn_vec[4*i]   = obj['rel_x'] / dmax
        dyn_vec[4*i+1] = obj['rel_y'] / dmax
        dyn_vec[4*i+2] = obj['vx'] / vmax
        dyn_vec[4*i+3] = obj['vy'] / vmax

    return np.concatenate([[rx, ry, rtheta, rv, romega, gdx, gdy, gdist], grid_flat, dyn_vec])
