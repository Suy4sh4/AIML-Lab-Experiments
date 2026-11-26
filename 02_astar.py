# Program to Implement A* Search Algorithm
# AIML Practical 2

import heapq

# ambulance problem: road distances between cities
graph = {
    'A': {'B': 3, 'C': 5},
    'B': {'A': 3, 'D': 4},
    'C': {'A': 5, 'D': 2, 'E': 6},
    'D': {'B': 4, 'C': 2, 'F': 5},
    'E': {'C': 6, 'F': 3},
    'F': {'D': 5, 'E': 3, 'H': 4},
    'H': {'F': 4}
}

# straight line estimate to the hospital H
h = {
    'A': 12, 'B': 10, 'C': 8, 'D': 6, 'E': 5, 'F': 2, 'H': 0
}


def a_star(start, goal):
    # heap stores (f, g, node) so the lowest f comes out first
    open_list = [(h[start], 0, start)]
    came_from = {}
    g = {start: 0}
    closed = set()
    steps = []

    while open_list:
        f, cost, node = heapq.heappop(open_list)

        # skip an old entry if we found a cheaper way to this node
        if node in closed or cost > g.get(node, 999999):
            continue

        closed.add(node)
        steps.append((node, cost, h[node], f))

        if node == goal:
            break

        for nxt, distance in graph[node].items():
            new_cost = cost + distance
            if new_cost < g.get(nxt, 999999):
                g[nxt] = new_cost
                came_from[nxt] = node
                heapq.heappush(open_list, (new_cost + h[nxt], new_cost, nxt))

    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = came_from.get(node)
    path.reverse()

    return path, g.get(goal), steps


path, cost, steps = a_star('A', 'H')

print(f"{'Node':<6}{'g(n)':<8}{'h(n)':<8}{'f(n)'}")
print('-' * 30)
for node, g, hn, f in steps:
    print(f"{node:<6}{g:<8}{hn:<8}{f}")

print("\nOptimal path:", ' -> '.join(path))
print("Total cost:", cost)
