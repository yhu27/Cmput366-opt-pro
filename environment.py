from __future__ import annotations
import random
from typing import List, Tuple, Set
Position = Tuple[int, int]
class GridEnvironment:
    ACTIONS = {
        "UP": (-1, 0),
        "DOWN": (1, 0),
        "LEFT": (0, -1),
        "RIGHT": (0, 1),}
    def __init__(
        self,
        size: int,
        obstacle_density: float,
        seed: int | None = None,
        start: Position = (0, 0),
        goal: Position | None = None,) -> None:
        if size <= 1:
            raise ValueError("Grid size must be > 1.")
        if not (0.0 <= obstacle_density < 1.0):
            raise ValueError("Obstacle density must be in [0, 1).")
        self.size = size
        self.obstacle_density = obstacle_density
        self.seed = seed
        self.random = random.Random(seed)
        self.start = start
        self.goal = goal if goal is not None else (size - 1, size - 1)
        if not self.in_bounds(self.start) or not self.in_bounds(self.goal):
            raise ValueError("Start and goal must be inside the grid.")
        self.grid = self._generate_grid()
    def _generate_grid(self) -> List[List[int]]:
        grid = [[0 for _ in range(self.size)] for _ in range(self.size)]
        for r in range(self.size):
            for c in range(self.size):
                pos = (r, c)
                if pos == self.start or pos == self.goal:
                    continue
                if self.random.random() < self.obstacle_density:
                    grid[r][c] = 1
        return grid
    def copy(self) -> "GridEnvironment":
        env = GridEnvironment(
            size=self.size,
            obstacle_density=self.obstacle_density,
            seed=self.seed,
            start=self.start,
            goal=self.goal,)
        env.grid = [row[:] for row in self.grid]
        return env
    def in_bounds(self, pos: Position) -> bool:
        r, c = pos
        return 0 <= r < self.size and 0 <= c < self.size
    def is_obstacle(self, pos: Position) -> bool:
        r, c = pos
        return self.grid[r][c] == 1
    def is_free(self, pos: Position) -> bool:
        return self.in_bounds(pos) and not self.is_obstacle(pos)
    def get_valid_actions(self, pos: Position) -> List[str]:
        actions: List[str] = []
        for action, (dr, dc) in self.ACTIONS.items():
            nxt = (pos[0] + dr, pos[1] + dc)
            if self.is_free(nxt):
                actions.append(action)
        return actions
    def next_position(self, pos: Position, action: str) -> Position:
        if action not in self.ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        dr, dc = self.ACTIONS[action]
        nxt = (pos[0] + dr, pos[1] + dc)
        if not self.is_free(nxt):
            raise ValueError(f"Invalid move from {pos} using action {action}")
        return nxt
    def obstacle_count_around(self, pos: Position) -> int:
        count = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = pos[0] + dr, pos[1] + dc
                if self.in_bounds((nr, nc)) and self.is_obstacle((nr, nc)):
                    count += 1
        return count
    def render(
        self,
        path: List[Position] | None = None,
        visited: Set[Position] | None = None,  ) -> str:
        path_set = set(path) if path else set()
        visited_set = visited if visited else set()
        rows: List[str] = []
        for r in range(self.size):
            row_chars: List[str] = []
            for c in range(self.size):
                pos = (r, c)
                if pos == self.start:
                    row_chars.append("S")
                elif pos == self.goal:
                    row_chars.append("G")
                elif pos in path_set:
                    row_chars.append("*")
                elif self.is_obstacle(pos):
                    row_chars.append("#")
                elif pos in visited_set:
                    row_chars.append(".")
                else:
                    row_chars.append(" ")
            rows.append("".join(row_chars))
        return "\n".join(rows)