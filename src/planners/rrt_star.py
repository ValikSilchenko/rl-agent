"""
RRT* (Rapidly-exploring Random Tree Star) path planner.

Adapted from the PythonRobotics implementation by Atsushi Sakai.
(https://github.com/AtsushiSakai/PythonRobotics)
Original license: MIT

Reference:
  Karaman, S., & Frazzoli, E. (2011).
  Sampling-based algorithms for optimal motion planning.
  The International Journal of Robotics Research, 30(7), 846-894.
"""

import math
import random
from typing import List, Tuple, Optional
import numpy as np

from src.planners.base import BasePlanner
from src.environment.static_map import StaticMap


class RRTStarPlanner(BasePlanner):
    """
    RRT* global path planner for continuous spaces.
    Asymptotically optimal, supports dynamic obstacle updates and
    returns velocity commands via a pure-pursuit controller.
    """

    class Node:
        """Node of the RRT* tree."""
        __slots__ = ('x', 'y', 'cost', 'parent', 'path_x', 'path_y')

        def __init__(self, x: float, y: float):
            self.x = x
            self.y = y
            self.cost = 0.0
            self.parent: Optional['RRTStarPlanner.Node'] = None
            self.path_x: List[float] = []
            self.path_y: List[float] = []

    def __init__(self,
                 expand_dis: float = 3.0,
                 path_resolution: float = 0.5,
                 goal_sample_rate: int = 10,
                 max_iter: int = 500,
                 connect_circle_dist: float = 5.0,
                 robot_radius: float = 0.3,
                 search_until_max_iter: bool = False):
        """
        :param expand_dis: maximum distance to extend the tree at each iteration [m]
        :param path_resolution: spacing between intermediate path points [m]
        :param goal_sample_rate: percentage of iterations where the goal is sampled
        :param max_iter: maximum number of iterations per planning call
        :param connect_circle_dist: radius for neighbouring node search [m]
        :param robot_radius: radius of the robot for collision checking [m]
        :param search_until_max_iter: if True, continue searching until max_iter is reached
        """
        self.expand_dis = expand_dis
        self.path_resolution = path_resolution
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.connect_circle_dist = connect_circle_dist
        self.robot_radius = robot_radius
        self.search_until_max_iter = search_until_max_iter

        # Set during reset()
        self.static_map: Optional[StaticMap] = None
        self.goal: Optional[Tuple[float, float]] = None
        self.start_node: Optional[RRTStarPlanner.Node] = None
        self.goal_node: Optional[RRTStarPlanner.Node] = None
        self.node_list: List[RRTStarPlanner.Node] = []
        self.min_rand: float = 0.0
        self.max_rand: float = 10.0

        # Path cache for pure-pursuit
        self.current_path: List[Tuple[float, float]] = []
        self.path_index: int = 0

    # ==================================================================
    #   BasePlanner interface
    # ==================================================================
    def plan(self, state: dict) -> Tuple[float, float]:
        """
        Compute velocity commands to follow the planned path.
        Replans if the goal has changed or the current path is exhausted.
        """
        robot_pos = state['robot_pos']
        robot_theta = state['robot_theta']
        goal_world = state['goal']

        # Replan if needed
        if (self.goal != goal_world or
                not self.current_path or
                self.path_index >= len(self.current_path)):
            self.goal = goal_world
            self.start_node = self.Node(robot_pos[0], robot_pos[1])
            self.goal_node = self.Node(goal_world[0], goal_world[1])
            self._update_obstacles(state)
            path_world = self._search_path()
            self.current_path = path_world
            self.path_index = 0

        if not self.current_path:
            # No path found → signal fallback
            return 0.0, 0.0

        target = self._get_target_point(robot_pos, robot_theta)
        v, omega = self._compute_velocity(robot_pos, robot_theta, target)
        return v, omega

    def reset(self, goal: Optional[Tuple[float, float]] = None,
              static_map: Optional[StaticMap] = None):
        """Called by the dispatcher when this planner is activated."""
        if goal is not None:
            self.goal = goal
        if static_map is not None:
            self.static_map = static_map
        self.current_path = []
        self.path_index = 0
        self.node_list = []

    # ==================================================================
    #   RRT* core algorithm
    # ==================================================================
    def _search_path(self) -> List[Tuple[float, float]]:
        """Main RRT* planning loop. Returns the best path found."""
        if self.static_map is None:
            return []

        self.node_list = [self.start_node]
        best_goal_index: Optional[int] = None

        for i in range(self.max_iter):
            rnd = self._get_random_node()
            nearest_ind = self._get_nearest_node_index(rnd)
            nearest_node = self.node_list[nearest_ind]

            new_node = self._steer(nearest_node, rnd, self.expand_dis)
            new_node.cost = nearest_node.cost + math.hypot(
                new_node.x - nearest_node.x, new_node.y - nearest_node.y)

            if self._check_collision(new_node):
                near_inds = self._find_near_nodes(new_node)
                new_node = self._choose_parent(new_node, near_inds)
                self.node_list.append(new_node)
                self._rewire(new_node, near_inds)

                # Check if we can connect to the goal
                if self._can_reach_goal(new_node):
                    goal_index = self._search_best_goal_node()
                    if goal_index is not None and not self.search_until_max_iter:
                        best_goal_index = goal_index
                        break

        if best_goal_index is None:
            best_goal_index = self._search_best_goal_node()
        if best_goal_index is None:
            return []

        return self._generate_final_path(best_goal_index)

    def _steer(self, from_node: Node, to_node: Node,
               extend_length: float = float("inf")) -> Node:
        """Create a new node by moving from `from_node` towards `to_node`."""
        new_node = self.Node(from_node.x, from_node.y)
        d, theta = self._calc_distance_and_angle(new_node, to_node)

        new_node.path_x = [new_node.x]
        new_node.path_y = [new_node.y]

        if extend_length > d:
            extend_length = d

        n_expand = math.floor(extend_length / self.path_resolution)
        for _ in range(n_expand):
            new_node.x += self.path_resolution * math.cos(theta)
            new_node.y += self.path_resolution * math.sin(theta)
            new_node.path_x.append(new_node.x)
            new_node.path_y.append(new_node.y)

        d, _ = self._calc_distance_and_angle(new_node, to_node)
        if d <= self.path_resolution:
            new_node.path_x.append(to_node.x)
            new_node.path_y.append(to_node.y)
            new_node.x = to_node.x
            new_node.y = to_node.y

        new_node.parent = from_node
        return new_node

    def _get_random_node(self) -> Node:
        """Sample a random node; with `goal_sample_rate`% chance, return goal."""
        if random.randint(0, 100) > self.goal_sample_rate:
            return self.Node(random.uniform(self.min_rand, self.max_rand),
                             random.uniform(self.min_rand, self.max_rand))
        # Goal sampling
        return self.Node(self.goal_node.x, self.goal_node.y)

    def _get_nearest_node_index(self, rnd: Node) -> int:
        """Return index of the node in `self.node_list` nearest to `rnd`."""
        distances = [(node.x - rnd.x)**2 + (node.y - rnd.y)**2
                     for node in self.node_list]
        return distances.index(min(distances))

    def _check_collision(self, node: Node) -> bool:
        """Check if the path represented by `node` is free of obstacles."""
        if node is None:
            return False
        for x, y in zip(node.path_x, node.path_y):
            if self.static_map.is_occupied(np.array([x, y]), self.robot_radius):
                return False
        return True

    def _find_near_nodes(self, new_node: Node) -> List[int]:
        """Find indices of nodes within the shrinking ball radius."""
        n_node = len(self.node_list) + 1
        r = self.connect_circle_dist * math.sqrt(math.log(n_node) / n_node)
        r = min(r, self.expand_dis)

        dist_list = [(node.x - new_node.x)**2 + (node.y - new_node.y)**2
                     for node in self.node_list]
        return [i for i, d in enumerate(dist_list) if d <= r**2]

    def _choose_parent(self, new_node: Node, near_inds: List[int]) -> Node:
        """Choose the best parent for `new_node` among `near_inds`."""
        if not near_inds:
            return new_node

        costs = []
        for i in near_inds:
            near_node = self.node_list[i]
            t_node = self._steer(near_node, new_node)
            if t_node and self._check_collision(t_node):
                costs.append(self._calc_new_cost(near_node, new_node))
            else:
                costs.append(float("inf"))

        min_cost = min(costs)
        if min_cost == float("inf"):
            return new_node

        min_ind = near_inds[costs.index(min_cost)]
        best_node = self._steer(self.node_list[min_ind], new_node)
        best_node.cost = min_cost
        return best_node

    def _rewire(self, new_node: Node, near_inds: List[int]):
        """Reconnect nearby nodes through `new_node` if it yields a lower cost."""
        for i in near_inds:
            near_node = self.node_list[i]
            edge_node = self._steer(new_node, near_node)
            if not edge_node:
                continue
            edge_node.cost = self._calc_new_cost(new_node, near_node)

            if (self._check_collision(edge_node) and
                    near_node.cost > edge_node.cost):
                near_node.parent = new_node
                near_node.cost = edge_node.cost
                near_node.path_x = list(reversed(edge_node.path_x))
                near_node.path_y = list(reversed(edge_node.path_y))
                self._propagate_cost_to_leaves(near_node)

    def _propagate_cost_to_leaves(self, parent_node: Node):
        """Recursively update the cost of all descendants of `parent_node`."""
        for node in self.node_list:
            if node.parent is parent_node:
                node.cost = self._calc_new_cost(parent_node, node)
                self._propagate_cost_to_leaves(node)

    def _can_reach_goal(self, node: Node) -> bool:
        """Check if the goal is directly reachable from `node`."""
        dist = math.hypot(node.x - self.goal_node.x, node.y - self.goal_node.y)
        if dist > self.expand_dis:
            return False
        goal_connection = self._steer(node, self.goal_node)
        return self._check_collision(goal_connection)

    def _search_best_goal_node(self) -> Optional[int]:
        """Return index of the node that leads to the cheapest path to goal."""
        indices = []
        costs = []
        for i, node in enumerate(self.node_list):
            to_goal = math.hypot(node.x - self.goal_node.x,
                                 node.y - self.goal_node.y)
            if to_goal <= self.expand_dis:
                t_node = self._steer(node, self.goal_node)
                if self._check_collision(t_node):
                    indices.append(i)
                    costs.append(node.cost + to_goal)
        if not indices:
            return None
        min_idx = costs.index(min(costs))
        return indices[min_idx]

    def _generate_final_path(self, goal_index: int) -> List[Tuple[float, float]]:
        """Reconstruct the path from start to goal via the given node index."""
        path = [[self.goal_node.x, self.goal_node.y]]
        node = self.node_list[goal_index]
        while node.parent is not None:
            path.append([node.x, node.y])
            node = node.parent
        path.append([node.x, node.y])
        path.reverse()
        return [(p[0], p[1]) for p in path]

    # ==================================================================
    #   Obstacle update
    # ==================================================================
    def _update_obstacles(self, state: dict):
        """Set the sampling area based on static map dimensions."""
        if self.static_map is not None:
            self.min_rand = 0.0
            self.max_rand = max(self.static_map.map_size)

    # ==================================================================
    #   Pure-pursuit controller
    # ==================================================================
    def _get_target_point(self, robot_pos: np.ndarray,
                          robot_theta: float) -> np.ndarray:
        """Pick the furthest point on the path within the look-ahead distance."""
        look_ahead = 2.0
        target = np.array(self.current_path[-1])  # fallback: goal
        for i in range(self.path_index, len(self.current_path)):
            wp = np.array(self.current_path[i])
            if np.linalg.norm(wp - robot_pos) <= look_ahead:
                target = wp
                self.path_index = i
        return target

    def _compute_velocity(self, robot_pos: np.ndarray,
                          robot_theta: float,
                          target: np.ndarray) -> Tuple[float, float]:
        """Simple proportional controller returning (v, omega)."""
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
    #   Static helpers
    # ==================================================================
    @staticmethod
    def _calc_distance_and_angle(from_node: Node, to_node: Node) -> Tuple[float, float]:
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        d = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        return d, theta

    @staticmethod
    def _calc_new_cost(from_node: Node, to_node: Node) -> float:
        d, _ = RRTStarPlanner._calc_distance_and_angle(from_node, to_node)
        return from_node.cost + d
