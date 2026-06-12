
import heapq
import time
import random
from collections import deque


# ─────────────────────────────────────────────────────────────
# GRAPH HELPERS
# ─────────────────────────────────────────────────────────────

def build_grid_graph(rows: int, cols: int) -> dict:
    """Build an unweighted adjacency list from a 2-D grid."""
    graph = {}
    for r in range(rows):
        for c in range(cols):
            node = (r, c)
            graph[node] = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    graph[node].append(((nr, nc), 1))   # weight 1
    return graph


def build_weighted_graph(edges: list) -> dict:
    """Build a weighted undirected adjacency list.

    edges: list of (u, v, weight)
    """
    graph = {}
    for u, v, w in edges:
        graph.setdefault(u, []).append((v, w))
        graph.setdefault(v, []).append((u, w))
    return graph


def reconstruct_path(parent: dict, start, goal) -> list:
    """Walk parent pointers back from goal to start."""
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent.get(node)
    path.reverse()
    return path if path[0] == start else []


# ─────────────────────────────────────────────────────────────
# 1. LEFT-HAND SEARCH  (LHS)
# ─────────────────────────────────────────────────────────────

def lhs(grid: list, start: tuple, goal: tuple):
    """
    Left-Hand Search on a 2-D boolean grid.
    The agent always tries to turn left first, then forward, then right,
    then back (wall-following variant).

    grid  : 2-D list; True = passable, False = wall
    Returns: (path, nodes_visited)
    """
    rows, cols = len(grid), len(grid[0])
    # Directions: North, West, South, East  (turning left cycles this order)
    directions = [(-1, 0), (0, -1), (1, 0), (0, 1)]
    facing = 1          # start facing West (index into directions)
    pos    = start
    path   = [pos]
    visited = {pos}
    parent = {pos: None}

    for _ in range(rows * cols * 4):        # safety limit
        if pos == goal:
            return reconstruct_path(parent, start, goal), len(visited)

        moved = False
        for turn in [-1, 0, 1, 2]:          # left, straight, right, back
            d = (facing + turn) % 4
            dr, dc = directions[d]
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc]:
                new_pos = (nr, nc)
                if new_pos not in visited:
                    parent[new_pos] = pos
                    visited.add(new_pos)
                    pos = new_pos
                    facing = d
                    path.append(pos)
                    moved = True
                    break

        if not moved:
            break   # trapped

    return [], len(visited)


# ─────────────────────────────────────────────────────────────
# 2. RIGHT-HAND SEARCH  (RHS)
# ─────────────────────────────────────────────────────────────

def rhs(grid: list, start: tuple, goal: tuple):
    """
    Right-Hand Search on a 2-D boolean grid.
    Mirror of LHS: tries right turn first.

    Returns: (path, nodes_visited)
    """
    rows, cols = len(grid), len(grid[0])
    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # North, East, South, West
    facing = 1          # start facing East
    pos    = start
    path   = [pos]
    visited = {pos}
    parent = {pos: None}

    for _ in range(rows * cols * 4):
        if pos == goal:
            return reconstruct_path(parent, start, goal), len(visited)

        moved = False
        for turn in [1, 0, -1, 2]:          # right, straight, left, back
            d = (facing + turn) % 4
            dr, dc = directions[d]
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc]:
                new_pos = (nr, nc)
                if new_pos not in visited:
                    parent[new_pos] = pos
                    visited.add(new_pos)
                    pos = new_pos
                    facing = d
                    path.append(pos)
                    moved = True
                    break

        if not moved:
            break

    return [], len(visited)


# ─────────────────────────────────────────────────────────────
# 3. DEPTH-FIRST SEARCH  (DFS)
# ─────────────────────────────────────────────────────────────

def dfs(graph: dict, start, goal):
    """
    Iterative DFS on a general graph.
    graph: adjacency list  { node: [(neighbour, weight), ...] }

    Returns: (path, nodes_visited)
    """
    stack  = [start]
    parent = {start: None}
    visited = set()

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)

        if node == goal:
            return reconstruct_path(parent, start, goal), len(visited)

        for neighbour, _ in graph.get(node, []):
            if neighbour not in visited:
                if neighbour not in parent:
                    parent[neighbour] = node
                stack.append(neighbour)

    return [], len(visited)     # no path found


# ─────────────────────────────────────────────────────────────
# 4. BREADTH-FIRST SEARCH  (BFS)
# ─────────────────────────────────────────────────────────────

def bfs(graph: dict, start, goal):
    """
    BFS on a general graph.
    Guarantees shortest path in terms of hop count.

    Returns: (path, nodes_visited)
    """
    queue   = deque([start])
    parent  = {start: None}
    visited = {start}

    while queue:
        node = queue.popleft()

        if node == goal:
            return reconstruct_path(parent, start, goal), len(visited)

        for neighbour, _ in graph.get(node, []):
            if neighbour not in visited:
                visited.add(neighbour)
                parent[neighbour] = node
                queue.append(neighbour)

    return [], len(visited)


# ─────────────────────────────────────────────────────────────
# 5. DIJKSTRA'S ALGORITHM
# ─────────────────────────────────────────────────────────────

def dijkstra(graph: dict, start, goal):
    """
    Classic Dijkstra using a min-heap.
    graph: { node: [(neighbour, weight), ...] }

    Returns: (path, nodes_visited, cost)
    """
    dist    = {start: 0}
    parent  = {start: None}
    visited = set()
    heap    = [(0, start)]      # (cost, node)

    while heap:
        cost, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)

        if node == goal:
            return reconstruct_path(parent, start, goal), len(visited), cost

        for neighbour, weight in graph.get(node, []):
            new_cost = cost + weight
            if new_cost < dist.get(neighbour, float('inf')):
                dist[neighbour]   = new_cost
                parent[neighbour] = node
                heapq.heappush(heap, (new_cost, neighbour))

    return [], len(visited), float('inf')


# ─────────────────────────────────────────────────────────────
# 6. BIDIRECTIONAL DIJKSTRA
# ─────────────────────────────────────────────────────────────

def bidirectional_dijkstra(graph: dict, start, goal):
    """
    Bidirectional Dijkstra: simultaneous forward & backward search.

    Returns: (path, nodes_visited, cost)
    """
    # Forward search state
    fwd_dist   = {start: 0}
    fwd_parent = {start: None}
    fwd_vis    = set()
    fwd_heap   = [(0, start)]

    # Backward search state (reverse graph needed)
    rev_graph = {}
    for u, neighbours in graph.items():
        for v, w in neighbours:
            rev_graph.setdefault(v, []).append((u, w))

    bwd_dist   = {goal: 0}
    bwd_parent = {goal: None}
    bwd_vis    = set()
    bwd_heap   = [(0, goal)]

    best_cost    = float('inf')
    meeting_node = None
    nodes_visited = 0

    def extract_path():
        """Combine forward and backward parent maps into one path."""
        fwd_half = []
        n = meeting_node
        while n is not None:
            fwd_half.append(n)
            n = fwd_parent.get(n)
        fwd_half.reverse()

        bwd_half = []
        n = bwd_parent.get(meeting_node)
        while n is not None:
            bwd_half.append(n)
            n = bwd_parent.get(n)

        return fwd_half + bwd_half

    while fwd_heap or bwd_heap:
        # Advance the frontier with the smaller top cost
        if fwd_heap and (not bwd_heap or fwd_heap[0][0] <= bwd_heap[0][0]):
            cost, node = heapq.heappop(fwd_heap)
            if node in fwd_vis:
                continue
            fwd_vis.add(node)
            nodes_visited += 1

            if cost + bwd_dist.get(node, float('inf')) < best_cost:
                best_cost    = cost + bwd_dist.get(node, float('inf'))
                meeting_node = node

            for nb, w in graph.get(node, []):
                nc = cost + w
                if nc < fwd_dist.get(nb, float('inf')):
                    fwd_dist[nb]   = nc
                    fwd_parent[nb] = node
                    heapq.heappush(fwd_heap, (nc, nb))

        else:
            cost, node = heapq.heappop(bwd_heap)
            if node in bwd_vis:
                continue
            bwd_vis.add(node)
            nodes_visited += 1

            if fwd_dist.get(node, float('inf')) + cost < best_cost:
                best_cost    = fwd_dist.get(node, float('inf')) + cost
                meeting_node = node

            for nb, w in rev_graph.get(node, []):
                nc = cost + w
                if nc < bwd_dist.get(nb, float('inf')):
                    bwd_dist[nb]   = nc
                    bwd_parent[nb] = node
                    heapq.heappush(bwd_heap, (nc, nb))

        # Termination: both fronts have expanded past best_cost
        if (fwd_heap and bwd_heap and
                fwd_heap[0][0] + bwd_heap[0][0] >= best_cost):
            break

    if meeting_node is None:
        return [], nodes_visited, float('inf')

    return extract_path(), nodes_visited, best_cost


# ─────────────────────────────────────────────────────────────
# 7. A* (A-STAR)
# ─────────────────────────────────────────────────────────────

def heuristic_manhattan(a, b):
    """Manhattan distance – admissible for 4-directional grids."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def heuristic_euclidean(a, b):
    """Euclidean distance – admissible for any direction."""
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2) ** 0.5


def astar(graph: dict, start, goal, heuristic=heuristic_manhattan):
    """
    A* search.
    graph   : { node: [(neighbour, weight), ...] }
    heuristic: function(node, goal) -> estimated cost (must be admissible)

    Returns: (path, nodes_visited, cost)
    """
    g_cost  = {start: 0}
    parent  = {start: None}
    visited = set()
    heap    = [(heuristic(start, goal), 0, start)]   # (f, g, node)

    while heap:
        f, g, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)

        if node == goal:
            return reconstruct_path(parent, start, goal), len(visited), g

        for neighbour, weight in graph.get(node, []):
            new_g = g + weight
            if new_g < g_cost.get(neighbour, float('inf')):
                g_cost[neighbour]  = new_g
                parent[neighbour]  = node
                f_score            = new_g + heuristic(neighbour, goal)
                heapq.heappush(heap, (f_score, new_g, neighbour))

    return [], len(visited), float('inf')


# ─────────────────────────────────────────────────────────────
# BENCHMARKING HARNESS
# ─────────────────────────────────────────────────────────────

def benchmark():
    """Run all algorithms on a random grid and collect metrics."""
    random.seed(42)
    ROWS, COLS = 20 , 20
    DENSITY    = 0.25   # fraction of cells that are walls

    # Build passable grid (True = open, False = wall)
    grid = [[random.random() > DENSITY for _ in range(COLS)]
            for _ in range(ROWS)]
    start = (0, 0)
    goal  = (ROWS - 1, COLS - 1)
    # Ensure start and goal are open
    grid[0][0]           = True
    grid[ROWS-1][COLS-1] = True

    # Build adjacency list with weight 1 for all passable neighbours
    graph = {}
    for r in range(ROWS):
        for c in range(COLS):
            if grid[r][c]:
                graph[(r, c)] = []
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc]:
                        graph[(r,c)].append(((nr, nc), 1))

    print(f"Grid: {ROWS}×{COLS}  |  Wall density: {DENSITY*100:.0f}%")
    print(f"Start: {start}  →  Goal: {goal}\n")
    print(f"{'Algorithm':<25} {'Path Len':>9} {'Visited':>9} {'Cost':>8} {'Time (ms)':>10}")
    print("─" * 66)

    results = {}

    def run(name, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000

        if len(out) == 2:
            path, vis = out
            cost = len(path) - 1 if path else "N/A"
        else:
            path, vis, cost = out

        path_len = len(path) if path else "N/A"
        results[name] = {"path_len": path_len, "visited": vis,
                         "cost": cost, "time_ms": round(ms, 3)}
        print(f"{name:<25} {str(path_len):>9} {str(vis):>9} "
              f"{str(cost):>8} {ms:>9.3f}")

    run("LHS",                  lhs,  grid, start, goal)
    run("RHS",                  rhs,  grid, start, goal)
    run("DFS",                  dfs,  graph, start, goal)
    run("BFS",                  bfs,  graph, start, goal)
    run("Dijkstra",             dijkstra, graph, start, goal)
    run("Bidirectional Dijkstra", bidirectional_dijkstra, graph, start, goal)
    run("A* (Manhattan)",       astar, graph, start, goal, heuristic_manhattan)
    run("A* (Euclidean)",       astar, graph, start, goal, heuristic_euclidean)

    return results


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    benchmark()
