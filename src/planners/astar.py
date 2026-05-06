"""
A* (A-star) global path planner.

Based on the implementation by Atsushi Sakai (PythonRobotics),
adapted to the project's BasePlanner interface and StaticMap representation.
"""

import math
import numpy as np
from typing import List, Tuple, Optional

from src.planners.base import BasePlanner
from src.environment.static_map import StaticMap


class AStarPlanner(BasePlanner):
    """
    A* grid-based planner that finds an optimal path on a static map
    and returns velocity commands to the dispatcher.
    """

    def __init__(self, resolution: float = 0.5, robot_radius: float = 0.3):
        """
        :param resolution: grid resolution [m]
        :param robot_radius: robot radius for collision checking [m]
        """
        self.resolution = resolution
        self.robot_radius = robot_radius
        self.static_map: Optional[StaticMap] = None
        self.goal: Optional[Tuple[float, float]] = None

        # These will be set when a map is loaded in reset()
        self.min_x = self.min_y = 0.0
        self.max_x = self.max_y = 0.0
        self.x_width = self.y_width = 0
        self.obstacle_grid: Optional[List[List[bool]]] = None
        self.motion = self._get_motion_model()
        self.path: List[Tuple[float, float]] = []  # current planned path
        self.path_index = 0

    # ------------------------------------------------------------------
    #   Public interface (BasePlanner)
    # ------------------------------------------------------------------
    def plan(self, state: dict) -> Tuple[float, float]:
        """
        Plan a path from the robot's current position to the goal and return
        velocity commands that follow the path.

        :param state: dictionary containing at least 'robot_pos', 'robot_theta' and 'goal'
        :return: tuple of (linear_velocity, angular_velocity)
        """
        robot_pos = state['robot_pos']
        robot_theta = state['robot_theta']
        goal = state['goal']

        # Re-plan if goal changed, map changed, or we've finished the current path
        if self.goal != goal or not self.path or self.path_index >= len(self.path):
            self.goal = goal
            self._build_obstacle_grid()
            self.path = self._search_path(robot_pos, goal)
            self.path_index = 0

        if not self.path:  # plan() returned empty list
            return 0.0, 0.0   # signal dispatcher to activate fallback

        # Find the furthest reachable node on the path (pure-pursuit style)
        target = self._get_target_point(robot_pos, robot_theta)
        v, omega = self._compute_velocity(robot_pos, robot_theta, target)
        return v, omega

    def reset(self, goal: Optional[Tuple[float, float]] = None,
              static_map: Optional[StaticMap] = None):
        """
        Called when the dispatcher switches to this planner.
        """
        if goal is not None:
            self.goal = goal
        if static_map is not None:
            self.static_map = static_map
            # Invalidate cached grid so it will be rebuilt on next plan() call
            self.obstacle_grid = None
        self.path = []
        self.path_index = 0

    # ------------------------------------------------------------------
    #   A* algorithm (adapted from PythonRobotics)
    # ------------------------------------------------------------------
    class Node:
        def __init__(self, x: int, y: int, cost: float, parent_index: int):
            self.x = x
            self.y = y
            self.cost = cost
            self.parent_index = parent_index

        def __str__(self):
            return f"{self.x},{self.y},{self.cost},{self.parent_index}"

    def _search_path(self, start: np.ndarray,
                     goal: Tuple[float, float]) -> List[Tuple[float, float]]:
        """Perform A* search and return the path as list of (x, y) coordinates."""
        sx, sy = start[0], start[1]
        gx, gy = goal[0], goal[1]

        start_node = self.Node(self._xy_index(sx, self.min_x),
                               self._xy_index(sy, self.min_y), 0.0, -1)
        goal_node = self.Node(self._xy_index(gx, self.min_x),
                              self._xy_index(gy, self.min_y), 0.0, -1)

        open_set = {}
        closed_set = {}
        open_set[self._grid_index(start_node)] = start_node

        while open_set:
            # Node with smallest f = cost + heuristic
            c_id = min(open_set, key=lambda oid: open_set[oid].cost +
                        self._heuristic(goal_node, open_set[oid]))
            current = open_set.pop(c_id)
            closed_set[c_id] = current

            if current.x == goal_node.x and current.y == goal_node.y:
                goal_node.parent_index = current.parent_index
                goal_node.cost = current.cost
                break

            # Expand neighbours
            for dx, dy, step_cost in self.motion:
                node = self.Node(current.x + dx, current.y + dy,
                                 current.cost + step_cost, c_id)
                n_id = self._grid_index(node)

                if not self._node_is_free(node):
                    continue
                if n_id in closed_set:
                    continue

                if n_id not in open_set:
                    open_set[n_id] = node
                elif open_set[n_id].cost > node.cost:
                    open_set[n_id] = node
        else:
            # open_set exhausted without reaching goal
            return []

        # Reconstruct path from closed_set
        return self._reconstruct_path(goal_node, closed_set)

    def _heuristic(self, n1: Node, n2: Node) -> float:
        """Euclidean distance heuristic (weight=1.0 for optimality on 8-connected grid)."""
        return math.hypot(n1.x - n2.x, n1.y - n2.y)

    def _reconstruct_path(self, goal_node: Node,
                          closed_set: dict) -> List[Tuple[float, float]]:
        path = [(self._grid_position(goal_node.x, self.min_x),
                 self._grid_position(goal_node.y, self.min_y))]
        parent_index = goal_node.parent_index
        while parent_index != -1:
            node = closed_set[parent_index]
            path.append((self._grid_position(node.x, self.min_x),
                         self._grid_position(node.y, self.min_y)))
            parent_index = node.parent_index
        path.reverse()
        return path

    # ------------------------------------------------------------------
    #   Pure-pursuit controller
    # ------------------------------------------------------------------
    def _get_target_point(self, robot_pos: np.ndarray,
                          robot_theta: float) -> np.ndarray:
        """Pick the furthest point on the path that is within the look-ahead distance."""
        look_ahead = 2.0  # metres
        target = np.array(self.path[-1])  # fallback: last waypoint
        for i in range(self.path_index, len(self.path)):
            wp = np.array(self.path[i])
            if np.linalg.norm(wp - robot_pos) <= look_ahead:
                target = wp
                self.path_index = i
        return target

    def _compute_velocity(self, robot_pos: np.ndarray,
                          robot_theta: float,
                          target: np.ndarray) -> Tuple[float, float]:
        """
        Simple proportional controller that returns (linear, angular) velocities.
        """
        max_v = 1.0
        max_omega = 1.0

        delta = target - robot_pos
        distance = np.linalg.norm(delta)
        desired_angle = math.atan2(delta[1], delta[0])
        angle_diff = desired_angle - robot_theta
        # Normalise to [-pi, pi]
        angle_diff = math.atan2(math.sin(angle_diff), math.cos(angle_diff))

        # Slow down when approaching the goal
        v = min(max_v, 0.5 * distance)
        omega = max(-max_omega, min(max_omega, 2.0 * angle_diff))
        return v, omega

    # ------------------------------------------------------------------
    #   Grid / obstacle helpers
    # ------------------------------------------------------------------
    def _build_obstacle_grid(self):
        """Build a 2D boolean grid from the StaticMap."""
        if self.static_map is None:
            self.obstacle_grid = None
            return

        self.min_x = 0.0
        self.min_y = 0.0
        self.max_x, self.max_y = self.static_map.map_size
        self.x_width = int((self.max_x - self.min_x) / self.resolution)
        self.y_width = int((self.max_y - self.min_y) / self.resolution)

        self.obstacle_grid = [[False] * self.y_width for _ in range(self.x_width)]
        for ix in range(self.x_width):
            x = self._grid_position(ix, self.min_x)
            for iy in range(self.y_width):
                y = self._grid_position(iy, self.min_y)
                # Expand obstacle by robot radius
                if self.static_map.is_occupied(np.array([x, y]), self.robot_radius):
                    self.obstacle_grid[ix][iy] = True

    def _node_is_free(self, node: Node) -> bool:
        """Check if a node lies within the map and is free of obstacles."""
        if self.obstacle_grid is None:
            return False
        px = self._grid_position(node.x, self.min_x)
        py = self._grid_position(node.y, self.min_y)
        if not (self.min_x <= px <= self.max_x and self.min_y <= py <= self.max_y):
            return False
        return not self.obstacle_grid[node.x][node.y]

    def _grid_position(self, index: int, min_pos: float) -> float:
        return index * self.resolution + min_pos

    def _xy_index(self, pos: float, min_pos: float, resolution: float = None) -> int:
        if resolution is None:
            resolution = self.resolution
        return int(round((pos - min_pos) / resolution))

    def _grid_index(self, node: Node) -> int:
        return (node.y - self.min_y) * self.x_width + (node.x - self.min_x)

    @staticmethod
    def _get_motion_model():
        """8-connectivity model with Euclidean-distance costs."""
        return [
            [1, 0, 1], [0, 1, 1], [-1, 0, 1], [0, -1, 1],
            [-1, -1, math.sqrt(2)], [-1, 1, math.sqrt(2)],
            [1, -1, math.sqrt(2)], [1, 1, math.sqrt(2)]
        ]
