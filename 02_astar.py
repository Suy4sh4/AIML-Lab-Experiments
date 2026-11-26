"""
AIML Lab - Experiment 2: A* Search

Aim
    Find the cheapest path from a start node to a goal node in a weighted graph
    using f(n) = g(n) + h(n).

Theory
    g(n) is the cost paid so far, h(n) is an estimate of the cost still to go.
    A* expands the node with the smallest f first. If h never overestimates the
    real cost (admissible heuristic) and is consistent, A* returns the optimal
    path. With h = 0 it degrades to Dijkstra's algorithm.

    The graph and heuristics below are the ambulance problem from the lab
    problem-solving sheet: get from A to the City Hospital (H).

Complexity
    Time  O(b^d) in the worst case, much less with a good heuristic
    Space O(b^d) - the frontier keeps generated nodes in memory

Run
    python 02_astar.py
"""

import heapq

# Road distances between locations.
GRAPH = {
    "A": {"B": 3, "C": 5},
    "B": {"A": 3, "D": 4},
    "C": {"A": 5, "D": 2, "E": 6},
    "D": {"B": 4, "C": 2, "F": 5},
    "E": {"C": 6, "F": 3},
    "F": {"D": 5, "E": 3, "H": 4},
    "H": {"F": 4},
}

# Straight-line estimates to H, taken from the assignment sheet.
HEURISTIC = {"A": 12, "B": 10, "C": 8, "D": 6, "E": 5, "F": 2, "H": 0}


def a_star(graph, heuristic, start, goal):
    """Return (path, total_cost, expansion_log)."""
    # heap entries are (f, g, node); g breaks ties towards the cheaper route
    frontier = [(heuristic[start], 0, start)]
    came_from = {}
    g_score = {start: 0}
    closed = set()
    log = []

    while frontier:
        f, g, node = heapq.heappop(frontier)

        # A node can be in the heap more than once; ignore the worse entry.
        if node in closed or g > g_score.get(node, float("inf")):
            continue

        closed.add(node)
        log.append((node, g, heuristic[node], f))

        if node == goal:
            break

        for neighbour, distance in graph[node].items():
            new_g = g + distance
            if new_g < g_score.get(neighbour, float("inf")):
                g_score[neighbour] = new_g
                came_from[neighbour] = node
                new_f = new_g + heuristic[neighbour]
                heapq.heappush(frontier, (new_f, new_g, neighbour))

    path = []
    if goal in came_from or goal == start:
        node = goal
        while node is not None:
            path.append(node)
            node = came_from.get(node)
        path.reverse()

    return path, g_score.get(goal), log


if __name__ == "__main__":
    path, cost, log = a_star(GRAPH, HEURISTIC, "A", "H")

    print(f"{'Node':<6}{'g(n)':<8}{'h(n)':<8}{'f(n)'}")
    print("-" * 30)
    for node, g, h, f in log:
        print(f"{node:<6}{g:<8}{h:<8}{f}")

    print("\nOptimal path:", " -> ".join(path))
    print("Total cost  :", cost)
    print("Nodes expanded:", len(log))
