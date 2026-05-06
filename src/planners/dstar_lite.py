"""
D* Lite incremental heuristic search planner.

Adapted from the PythonRobotics implementation by Atsushi Sakai et al.
(https://github.com/AtsushiSakai/PythonRobotics)
Original license: MIT
Paper: Koenig & Likhachev, "Improved Fast Replanning for Robot
Navigation in Unknown Terrain" (ICRA 2002)
"""

import math
from typing import List, Tuple, Optional
import numpy as np

from src.planners.base import BasePlanner
from src.environment.static_map import StaticMap


class DStarLitePlanner(BasePlanner):
    """
    Incremental path planner that efficiently replans when unknown
    obstacles are discovered in a partially known environment.
    """

    # 8-connected motion model used by the planner
    motions = [
        (1, 0, 1.0),
        (0, 1, 1.0),
        (-1, 0, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)),
        (-1, -1, math.sqrt(2)),
    ]

    def __init__(self, resolution: float = 1.0, robot_radius: float = 0.3):
        """
        :param resolution: grid cell size [m]
        :param robot_radius: robot radius for obstacle inflation [m]
        """
        self.resolution = resolution
        self.robot_radius = robot_radius

        # Environment data – set in reset()
        self.static_map: Optional[StaticMap] = None
        self.goal: Optional[Tuple[float, float]] = None

        # Grid dimensions (world coordinates → index space)
        self.min_x = 0.0
        self.min_y = 0.0
        self.x_max = 0        # number of cells in x
        self.y_max = 0        # number of cells in y

        # D* Lite state
        self.g: np.ndarray = np.array([])           # current cost-to-goal estimates
        self.rhs: np.ndarray = np.array([])          # one-step lookahead values
        self.U: List[Tuple[Tuple[int, int], Tuple[float, float]]] = []  # priority queue (vertex, key)
        self.km = 0.0
        self.start: Tuple[int, int] = (0, 0)        # current robot position (grid indices)
        self.last: Tuple[int, int] = (0, 0)
        self.initialized = False

        # Obstacle sets
        self.known_obstacles: set = set()            # tuples of (ix, iy)
        self.detected_obstacles: set = set()

        # Path cache
        self.current_path: List[Tuple[int, int]] = []
        self.path_index = 0

    # ------------------------------------------------------------------
    #   BasePlanner interface
    # ------------------------------------------------------------------
    def plan(self, state: dict) -> Tuple[float, float]:
        """
        Compute the next velocity command for one time step.
        Replans incrementally if new obstacles have appeared.
        """
        robot_pos = state['robot_pos']
        robot_theta = state['robot_theta']
        goal_world = state['goal']

        # (Re)initialise if the goal changed
        if self.goal != goal_world:
            self._initialise_with_goal(robot_pos, goal_world)

        # Convert robot world position to grid indices
        sx = self._world_to_index(robot_pos[0], self.min_x)
        sy = self._world_to_index(robot_pos[1], self.min_y)
        current = (sx, sy)

        if self.start != current:
            self.start = current

        # Detect any new obstacles revealed by the current sensor data
        self._detect_changes(state)
        if self.detected_obstacles:
            # Update km, then recompute shortest path
            self.km += self._heuristic(self.last, self.start)
            self.last = self.start
            for obs in self.detected_obstacles:
                self.rhs[obs] = self.g[obs] = math.inf
                self._update_vertex(obs)
            self._compute_shortest_path()
            self.detected_obstacles.clear()

        # Recompute shortest path if not already cached
        if not self.current_path or self.path_index >= len(self.current_path):
            self._compute_shortest_path()
            self.current_path = self._extract_path()
            self.path_index = 0

        # No path found → signal fallback
        if not self.current_path:
            return 0.0, 0.0

        # Advance along the path using pure-pursuit
        target = self._get_target_point(robot_pos, robot_theta)
        return self._compute_velocity(robot_pos, robot_theta, target)

    def reset(self, goal: Optional[Tuple[float, float]] = None,
              static_map: Optional[StaticMap] = None):
        """Called by the dispatcher when this planner is activated."""
        if goal is not None:
            self.goal = goal
        if static_map is not None:
            self.static_map = static_map
        self.initialized = False
        self.current_path = []
        self.path_index = 0

    # ------------------------------------------------------------------
    #   D* Lite core
    # ------------------------------------------------------------------
    def _initialise_with_goal(self, robot_pos_world: np.ndarray,
                              goal_world: Tuple[float, float]):
        """One-time setup when the planner is first used or the goal changes."""
        if self.static_map is None:
            raise RuntimeError("DStarLitePlanner: static_map not set. Call reset() first.")

        self.goal = goal_world
        self.min_x = 0.0
        self.min_y = 0.0
        max_wx, max_wy = self.static_map.map_size
        self.x_max = int((max_wx - self.min_x) / self.resolution) + 1
        self.y_max = int((max_wy - self.min_y) / self.resolution) + 1

        # Reset arrays
        self.g = np.full((self.x_max, self.y_max), math.inf)
        self.rhs = np.full((self.x_max, self.y_max), math.inf)
        self.U.clear()
        self.km = 0.0
        self.known_obstacles.clear()
        self.detected_obstacles.clear()

        # Populate known obstacles from the static map
        for ix in range(self.x_max):
            wx = self._index_to_world(ix, self.min_x)
            for iy in range(self.y_max):
                wy = self._index_to_world(iy, self.min_y)
                if self.static_map.is_occupied(np.array([wx, wy]), self.robot_radius):
                    self.known_obstacles.add((ix, iy))

        # Set goal and initialise start
        gx = self._world_to_index(goal_world[0], self.min_x)
        gy = self._world_to_index(goal_world[1], self.min_y)
        self.rhs[gx, gy] = 0.0
        goal_node = (gx, gy)
        self.U.append((goal_node, self._calculate_key(goal_node)))
        sx = self._world_to_index(robot_pos_world[0], self.min_x)
        sy = self._world_to_index(robot_pos_world[1], self.min_y)
        self.start = (sx, sy)
        self.last = self.start
        self._compute_shortest_path()
        self.initialized = True

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Diagonal distance heuristic (admissible for 8-connected grid)."""
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        return max(dx, dy)  # equivalent to 1 * max(dx, dy)

    def _calculate_key(self, s: Tuple[int, int]) -> Tuple[float, float]:
        """Key used for priority queue ordering. Returns (k1, k2)."""
        k1 = min(self.g[s], self.rhs[s]) + self._heuristic(self.start, s) + self.km
        k2 = min(self.g[s], self.rhs[s])
        return (k1, k2)

    def _compare_keys(self, k1: Tuple[float, float], k2: Tuple[float, float]) -> bool:
        return k1[0] < k2[0] or (k1[0] == k2[0] and k1[1] < k2[1])

    def _update_vertex(self, u: Tuple[int, int]):
        """Update the rhs value and reorder the priority queue."""
        goal = (self._world_to_index(self.goal[0], self.min_x),
                self._world_to_index(self.goal[1], self.min_y))
        if u != goal:
            best = math.inf
            for dx, dy, cost in self.motions:
                nx, ny = u[0] + dx, u[1] + dy
                if not self._valid(nx, ny):
                    continue
                c = self._edge_cost(u, (nx, ny))
                if c < math.inf:
                    val = c + self.g[nx, ny]
                    if val < best:
                        best = val
            self.rhs[u] = best

        # Remove u from U
        self.U = [(node, key) for (node, key) in self.U if node != u]

        if self.g[u] != self.rhs[u]:
            self.U.append((u, self._calculate_key(u)))

    def _compute_shortest_path(self):
        """Main loop of D* Lite: expand vertices until start is consistent."""
        while True:
            if not self.U:
                break
            self.U.sort(key=lambda item: item[1])
            k_old = self.U[0][1]
            u = self.U[0][0]
            self.U.pop(0)

            start_key = self._calculate_key(self.start)
            if not self._compare_keys(k_old, start_key) and \
               self.g[self.start] == self.rhs[self.start]:
                break

            if self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for dx, dy, _ in self.motions:
                    pred = (u[0] + dx, u[1] + dy)
                    if self._valid(*pred):
                        self._update_vertex(pred)
            else:
                self.g[u] = math.inf
                for dx, dy, _ in self.motions:
                    pred = (u[0] + dx, u[1] + dy)
                    if self._valid(*pred):
                        self._update_vertex(pred)
                self._update_vertex(u)

    def _edge_cost(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Return the cost of moving from a to b, or inf if b is blocked."""
        if b in self.known_obstacles or b in self.detected_obstacles:
            return math.inf
        dx, dy = a[0] - b[0], a[1] - b[1]
        for motion_dx, motion_dy, cost in self.motions:
            if motion_dx == dx and motion_dy == dy:
                return cost
        return math.inf

    # ------------------------------------------------------------------
    #   Obstacle detection
    # ------------------------------------------------------------------
    def _detect_changes(self, state: dict):
        """Identify newly observed obstacles from the current state."""
        if self.static_map is None:
            return

        # Check dynamic obstacles
        for obj in state.get('dynamic_objects', []):
            wx = obj.get('rel_x', 0.0)
            wy = obj.get('rel_y', 0.0)
            ix = self._world_to_index(wx, self.min_x)
            iy = self._world_to_index(wy, self.min_y)
            if self._valid(ix, iy) and (ix, iy) not in self.known_obstacles:
                self.known_obstacles.add((ix, iy))
                self.detected_obstacles.add((ix, iy))

    # ------------------------------------------------------------------
    #   Path extraction and pure pursuit
    # ------------------------------------------------------------------
    def _extract_path(self) -> List[Tuple[int, int]]:
        """Greedily extract the current shortest path from start to goal."""
        goal = (self._world_to_index(self.goal[0], self.min_x),
                self._world_to_index(self.goal[1], self.min_y))
        path = []
        current = self.start
        max_iter = self.x_max * self.y_max
        for _ in range(max_iter):
            path.append(current)
            if current == goal:
                break
            best_val = math.inf
            best_next = current
            for dx, dy, _ in self.motions:
                nx, ny = current[0] + dx, current[1] + dy
                if self._valid(nx, ny):
                    c = self._edge_cost(current, (nx, ny))
                    if c < math.inf:
                        val = c + self.g[nx, ny]
                        if val < best_val:
                            best_val = val
                            best_next = (nx, ny)
            if best_next == current:
                break   # dead end
            current = best_next
        return path

    def _get_target_point(self, robot_pos: np.ndarray,
                          robot_theta: float) -> np.ndarray:
        """Pick a lookahead point on the current path."""
        look_ahead = 2.0  # metres
        goal_world = np.array(self.goal)
        for i in range(self.path_index, len(self.current_path)):
            wx = self._index_to_world(self.current_path[i][0], self.min_x)
            wy = self._index_to_world(self.current_path[i][1], self.min_y)
            wp = np.array([wx, wy])
            if np.linalg.norm(wp - robot_pos) <= look_ahead:
                self.path_index = i
                return wp
        return goal_world

    def _compute_velocity(self, robot_pos: np.ndarray,
                          robot_theta: float,
                          target: np.ndarray) -> Tuple[float, float]:
        """Simple proportional controller."""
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

    # ------------------------------------------------------------------
    #   Coordinate helpers
    # ------------------------------------------------------------------
    def _world_to_index(self, pos: float, min_val: float) -> int:
        return int(round((pos - min_val) / self.resolution))

    def _index_to_world(self, idx: int, min_val: float) -> float:
        return idx * self.resolution + min_val

    def _valid(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.x_max and 0 <= iy < self.y_max
