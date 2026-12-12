"""
Extension 3: Dynamic Evacuation Pathfinding via A* Algorithm
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Architectural Role:
- Models a building floorplan as a weighted spatial graph G = (V, E) of rooms,
  corridors, camera locations, and emergency exits.
- When an optical camera node triggers an ALARM (fire / toxic smoke hazard),
  the edge weights intersecting that hazard zone are set to infinity (blocked).
- The A* algorithm (astar_evacuation_path) dynamically recalculates the optimal,
  safest evacuation route from affected rooms to the nearest open fire exit.
- Renders an architectural floorplan map in OpenCV with color-coded safety waypoints.
"""

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


@dataclass
class FloorplanNode:
    """A spatial node representing a room, corridor checkpoint, camera, or emergency exit."""

    node_id: str
    name: str
    x: int
    y: int
    is_exit: bool = False
    is_camera_node: bool = False


@dataclass
class EvacuationRoute:
    """Computed path from a starting location to the safest open exit."""

    start_node_id: str
    target_exit_id: Optional[str]
    path: List[str]
    total_distance_m: float
    is_safe: bool
    blocked_hazards: List[str] = field(default_factory=list)


class DynamicEvacuationEngine:
    """Dynamic A* graph pathfinder rerouting building occupants away from fire/smoke zones."""

    def __init__(self) -> None:
        self.nodes: Dict[str, FloorplanNode] = {}
        self.edges: Dict[str, Dict[str, float]] = {}  # Adjacency list: u -> {v: weight}
        self.active_hazards: Set[str] = set()

        self._build_default_building_floorplan()

    def _build_default_building_floorplan(self) -> None:
        """Construct standard residential / workshop corridor layout."""
        # Nodes
        self.add_node("R101", "Room 101", 120, 100)
        self.add_node("R102", "Room 102", 280, 100)
        self.add_node("R103", "Room 103", 440, 100)
        self.add_node("R104", "Room 104", 600, 100)

        # Main Corridor Checkpoints (Camera monitored)
        self.add_node("C1", "Corridor West (CAM-1)", 120, 240, is_camera_node=True)
        self.add_node("C2", "Corridor Central (CAM-2)", 360, 240, is_camera_node=True)
        self.add_node("C3", "Corridor East (CAM-3)", 600, 240, is_camera_node=True)

        # Southern Workshop / Storage
        self.add_node("W201", "Workshop South", 280, 380)
        self.add_node("W202", "Battery Storage", 440, 380)

        # Emergency Fire Exits
        self.add_node("EXIT_WEST", "Emergency Exit A (West Stairwell)", 30, 240, is_exit=True)
        self.add_node("EXIT_EAST", "Emergency Exit B (East Stairwell)", 720, 240, is_exit=True)

        # Edges (bidirectional)
        self.add_bidirectional_edge("R101", "C1")
        self.add_bidirectional_edge("R102", "C2")
        self.add_bidirectional_edge("R103", "C2")
        self.add_bidirectional_edge("R104", "C3")

        self.add_bidirectional_edge("C1", "EXIT_WEST")
        self.add_bidirectional_edge("C1", "C2")
        self.add_bidirectional_edge("C2", "C3")
        self.add_bidirectional_edge("C3", "EXIT_EAST")

        self.add_bidirectional_edge("W201", "C1")
        self.add_bidirectional_edge("W201", "C2")
        self.add_bidirectional_edge("W202", "C2")
        self.add_bidirectional_edge("W202", "C3")

    def add_node(self, node_id: str, name: str, x: int, y: int, is_exit: bool = False, is_camera_node: bool = False) -> None:
        self.nodes[node_id] = FloorplanNode(node_id, name, x, y, is_exit, is_camera_node)
        if node_id not in self.edges:
            self.edges[node_id] = {}

    def add_bidirectional_edge(self, u: str, v: str) -> None:
        if u not in self.nodes or v not in self.nodes:
            return
        n1 = self.nodes[u]
        n2 = self.nodes[v]
        dist = math.hypot(n1.x - n2.x, n1.y - n2.y) / 10.0  # Scale pixels to meters
        self.edges[u][v] = dist
        self.edges[v][u] = dist

    def set_fire_hazard(self, node_id: str, is_active: bool = True) -> None:
        """Mark a specific node / camera zone as engulfed in fire/smoke hazard."""
        if is_active:
            self.active_hazards.add(node_id)
        else:
            self.active_hazards.discard(node_id)

    def heuristic(self, u: str, v: str) -> float:
        """Euclidean distance heuristic for A*."""
        n1 = self.nodes[u]
        n2 = self.nodes[v]
        return math.hypot(n1.x - n2.x, n1.y - n2.y) / 10.0

    def astar_evacuation_path(self, start_id: str) -> EvacuationRoute:
        """
        Compute optimal safest route from start_id to nearest reachable exit using A*.
        Bypasses any nodes marked as active fire/smoke hazards.
        """
        if start_id not in self.nodes:
            return EvacuationRoute(start_id, None, [], 0.0, False)

        exits = [n_id for n_id, node in self.nodes.items() if node.is_exit and (n_id not in self.active_hazards)]
        if not exits:
            return EvacuationRoute(start_id, None, [], 0.0, False, list(self.active_hazards))

        best_route: Optional[List[str]] = None
        best_cost = float("inf")
        best_exit: Optional[str] = None

        for target_exit in exits:
            # Priority queue: (f_score, current_node, path, g_cost)
            pq = [(self.heuristic(start_id, target_exit), start_id, [start_id], 0.0)]
            visited = set()

            while pq:
                f_score, curr, path, g_cost = heapq.heappop(pq)

                if curr == target_exit:
                    if g_cost < best_cost:
                        best_cost = g_cost
                        best_route = path
                        best_exit = target_exit
                    break

                if curr in visited:
                    continue
                visited.add(curr)

                for neighbor, weight in self.edges.get(curr, {}).items():
                    # Block any edge leading into an active fire/smoke hazard node
                    if neighbor in self.active_hazards:
                        continue
                    if neighbor in visited:
                        continue

                    new_g = g_cost + weight
                    new_f = new_g + self.heuristic(neighbor, target_exit)
                    heapq.heappop
                    heapq.heappush(pq, (new_f, neighbor, path + [neighbor], new_g))

        if best_route is not None:
            return EvacuationRoute(
                start_node_id=start_id,
                target_exit_id=best_exit,
                path=best_route,
                total_distance_m=float(best_cost),
                is_safe=True,
                blocked_hazards=list(self.active_hazards),
            )
        else:
            return EvacuationRoute(
                start_node_id=start_id,
                target_exit_id=None,
                path=[],
                total_distance_m=0.0,
                is_safe=False,
                blocked_hazards=list(self.active_hazards),
            )

    def render_evacuation_map(
        self,
        canvas_width: int = 760,
        canvas_height: int = 460,
        primary_start_node: str = "R102",
    ) -> np.ndarray:
        """
        Render architectural floorplan with safe evacuation path and blocked hazards.
        """
        img = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        img[:] = (24, 24, 28)

        # Title bar
        cv2.rectangle(img, (0, 0), (canvas_width, 36), (35, 35, 40), -1)
        cv2.putText(img, "DYNAMIC A* EVACUATION MAP — HAZARD REROUTING", (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

        # Draw all structural corridor/room corridors
        for u, neighbors in self.edges.items():
            n1 = self.nodes[u]
            for v in neighbors:
                n2 = self.nodes[v]
                is_hazard_edge = (u in self.active_hazards) or (v in self.active_hazards)
                edge_color = (40, 40, 100) if is_hazard_edge else (55, 55, 60)
                cv2.line(img, (n1.x, n1.y), (n2.x, n2.y), edge_color, 2)

        # Compute safe route from primary_start_node
        route = self.astar_evacuation_path(primary_start_node)

        # Highlight optimal evacuation route (Green arrows)
        if route.is_safe and len(route.path) > 1:
            for i in range(len(route.path) - 1):
                p1 = self.nodes[route.path[i]]
                p2 = self.nodes[route.path[i + 1]]
                cv2.arrowedLine(img, (p1.x, p1.y), (p2.x, p2.y), (0, 230, 80), 3, tipLength=0.15)

        # Draw Nodes
        for n_id, node in self.nodes.items():
            if n_id in self.active_hazards:
                # Hazard node (Pulsing Red)
                cv2.circle(img, (node.x, node.y), 24, (0, 0, 180), -1)
                cv2.circle(img, (node.x, node.y), 32, (0, 0, 255), 2)
                cv2.putText(img, "FIRE/SMOKE", (node.x - 38, node.y - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 255), 1)
            elif node.is_exit:
                # Safe Emergency Exit (Vibrant Green)
                cv2.circle(img, (node.x, node.y), 18, (0, 180, 50), -1)
                cv2.putText(img, "EXIT", (node.x - 14, node.y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
            elif n_id == primary_start_node:
                # Starting Location (Bright Cyan)
                cv2.circle(img, (node.x, node.y), 14, (255, 200, 0), -1)
            else:
                # Regular Room / Checkpoint
                cv2.circle(img, (node.x, node.y), 10, (120, 120, 130), -1)

            cv2.putText(img, node.name, (node.x - 30, node.y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 190, 190), 1)

        # Footer info
        cv2.rectangle(img, (0, canvas_height - 30), (canvas_width, canvas_height), (20, 20, 22), -1)
        if route.is_safe:
            status_text = f"Safe Exit: {route.target_exit_id} | Path: {' -> '.join(route.path)} ({route.total_distance_m:.1f}m)"
            color = (0, 230, 80)
        else:
            status_text = f"ALL PATHS BLOCKED BY HAZARD! Shelter in place at {primary_start_node}."
            color = (0, 0, 255)
        cv2.putText(img, status_text, (15, canvas_height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1)

        return img
