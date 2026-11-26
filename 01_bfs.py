# Program to Implement Breadth First Search (BFS)
# AIML Practical 1

from collections import deque

graph = {
    'A': ['B', 'C'],
    'B': ['A', 'D', 'E'],
    'C': ['A', 'F', 'G'],
    'D': ['B'],
    'E': ['B'],
    'F': ['C'],
    'G': ['C']
}


def bfs(start, goal):
    queue = deque([start])
    visited = {start}
    parent = {start: None}
    order = []

    while queue:
        node = queue.popleft()
        order.append(node)

        if node == goal:
            break

        # add neighbours only if we have not seen them yet
        for neighbour in graph[node]:
            if neighbour not in visited:
                visited.add(neighbour)
                parent[neighbour] = node
                queue.append(neighbour)

    # walk back from the goal using parent pointers
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()

    return order, path


order, path = bfs('A', 'G')

print("Graph:", graph)
print("BFS Traversal:", ' '.join(order))
print("Shortest path A to G:", ' -> '.join(path))
print("Nodes visited:", len(order))
