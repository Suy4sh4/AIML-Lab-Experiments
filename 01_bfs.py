"""
AIML Lab - Experiment 1: Breadth First Search

Aim
    Traverse a graph from a start node level by level and find the shortest
    path to a goal node in an unweighted graph.

Theory
    BFS is an uninformed (blind) search: it uses no heuristic, only the graph
    structure. A FIFO queue holds the frontier. A node is marked visited as
    soon as it is put in the queue, which prevents the same node from being
    expanded twice. Because nodes are expanded in order of their distance from
    the start, the first path found to a goal is the shortest one.

Algorithm
    1. Put the start node in a queue and in the visited set.
    2. Pop the front node and record it in the traversal order.
    3. Stop if it is the goal; otherwise enqueue every unvisited neighbour.
    4. Rebuild the path from the goal using the parent pointers.

Complexity
    Time  O(V + E)   - every vertex and every edge is looked at once
    Space O(V)       - queue and visited set

Run
    python 01_bfs.py
"""

from collections import deque


GRAPH = {
    "A": ["B", "C"],
    "B": ["A", "D", "E"],
    "C": ["A", "F", "G"],
    "D": ["B"],
    "E": ["B"],
    "F": ["C"],
    "G": ["C"],
}


def bfs(graph, start, goal=None):
    """Return (traversal order, path from start to goal)."""
    queue = deque([start])
    visited = {start}
    parent = {start: None}  # also used to walk back from the goal
    order = []

    while queue:
        node = queue.popleft()
        order.append(node)

        if node == goal:
            break

        for neighbour in graph.get(node, []):
            if neighbour not in visited:
                visited.add(neighbour)  # mark on enqueue, not on pop
                parent[neighbour] = node
                queue.append(neighbour)

    path = []
    if goal in parent:
        node = goal
        while node is not None:
            path.append(node)
            node = parent[node]
        path.reverse()

    return order, path


if __name__ == "__main__":
    order, path = bfs(GRAPH, "A", "G")

    print("Graph:", GRAPH)
    print("BFS traversal from A:", " -> ".join(order))
    print("Shortest path A -> G:", " -> ".join(path))
    print("Nodes expanded:", len(order))
