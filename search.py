from __future__ import annotations
import math
import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from environment import GridEnvironment
from utils import manhattan_distance


Position = Tuple[int, int]
@dataclass(order=True)
class PriorityNode:
    priority: float
    tie_breaker: int
    position: Position = field(compare=False)
    cost: int = field(compare=False)
    parent: Optional["PriorityNode"] = field(compare=False, default=None)
@dataclass
class SearchResult:
    method_name: str
    success: bool
    path: List[Position]
    nodes_expanded: int
    runtime_ms: float
    visited: Set[Position]
def reconstruct_path(node: Optional[PriorityNode]) -> List[Position]:
    path: List[Position] = []
    while node is not None:
        path.append(node.position)
        node = node.parent
    path.reverse()
    return path
def normalize(scores: Dict[str, float]) -> Dict[str, float]:
    total = sum(scores.values())
    if total <= 0:
        n = len(scores)
        return {a: 1.0 / n for a in scores}
    return {a: v / total for a, v in scores.items()}
def uniform_action_probs(env: GridEnvironment, pos: Position) -> Dict[str, float]:
    actions = env.get_valid_actions(pos)
    if not actions:
        return {}
    p = 1.0 / len(actions)
    return {a: p for a in actions}
def distance_model_probs(env: GridEnvironment, pos: Position) -> Dict[str, float]:
    actions = env.get_valid_actions(pos)
    if not actions:
        return {}
    raw: Dict[str, float] = {}
    for action in actions:
        nxt = env.next_position(pos, action)
        dist = manhattan_distance(nxt, env.goal)
        raw[action] = 1.0 / (1.0 + dist)
    return normalize(raw)
def combined_model_probs(env: GridEnvironment, pos: Position) -> Dict[str, float]:
    actions = env.get_valid_actions(pos)
    if not actions:
        return {}
    p1: Dict[str, float] = {}
    p2: Dict[str, float] = {}
    for action in actions:
        nxt = env.next_position(pos, action)
        dist = manhattan_distance(nxt, env.goal)
        p1[action] = 1.0 / (1.0 + dist)
        nearby_obstacles = env.obstacle_count_around(nxt)
        p2[action] = 1.0 / (1.0 + nearby_obstacles)
    p1 = normalize(p1)
    p2 = normalize(p2)
    combined_raw = {a: p1[a] * p2[a] for a in actions}
    return normalize(combined_raw)
def weighted_best_first_search(
    env: GridEnvironment,
    method_name: str,
    prob_fn,
    max_expansions: int = 100000,
) -> SearchResult:
    start_time = time.perf_counter()
    counter = 0
    start_node = PriorityNode(
        priority=0.0,
        tie_breaker=counter,
        position=env.start,
        cost=0,
        parent=None,
    )
    frontier: List[PriorityNode] = [start_node]
    heapq.heapify(frontier)
    visited: Set[Position] = set()
    nodes_expanded = 0
    while frontier and nodes_expanded < max_expansions:
        current = heapq.heappop(frontier)
        if current.position in visited:
            continue
        visited.add(current.position)
        nodes_expanded += 1
        if current.position == env.goal:
            runtime_ms = (time.perf_counter() - start_time) * 1000.0
            return SearchResult(
                method_name=method_name,
                success=True,
                path=reconstruct_path(current),
                nodes_expanded=nodes_expanded,
                runtime_ms=runtime_ms,
                visited=visited,
            )
        action_probs = prob_fn(env, current.position)
        ordered_actions = sorted(
            action_probs.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        for action, prob in ordered_actions:
            nxt = env.next_position(current.position, action)
            new_cost = current.cost + 1
            if nxt in visited:
                continue
            priority = -math.log(prob + 1e-12)
            counter += 1
            heapq.heappush(
                frontier,
                PriorityNode(
                    priority=priority,
                    tie_breaker=counter,
                    position=nxt,
                    cost=new_cost,
                    parent=current,
                ),
            )

    runtime_ms = (time.perf_counter() - start_time) * 1000.0
    return SearchResult(
        method_name=method_name,
        success=False,
        path=[],
        nodes_expanded=nodes_expanded,
        runtime_ms=runtime_ms,
        visited=visited,
    )
def run_uniform_search(env: GridEnvironment, max_expansions: int = 100000) -> SearchResult:
    return weighted_best_first_search(
        env=env,
        method_name="Uniform Search",
        prob_fn=uniform_action_probs,
        max_expansions=max_expansions,
    )
def run_single_model_search(env: GridEnvironment, max_expansions: int = 100000) -> SearchResult:
    return weighted_best_first_search(
        env=env,
        method_name="Single Model (Distance)",
        prob_fn=distance_model_probs,
        max_expansions=max_expansions,
    )
def run_combined_model_search(env: GridEnvironment, max_expansions: int = 100000) -> SearchResult:
    return weighted_best_first_search(
        env=env,
        method_name="Combined Models",
        prob_fn=combined_model_probs,
        max_expansions=max_expansions,
    )