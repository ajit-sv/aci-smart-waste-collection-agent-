# Smart Waste Collection Robot Agent - IDA* Implementation
#
# Assignment 1 - PS1 - Waste Collection
# Group ID: G065

# Problem Description
#
# Implement a Smart Waste Collection Robot Agent that finds the optimal route from a
# source location to a destination using the IDA* (Iterative Deepening A*) algorithm on a
# weighted graph representing waste collection centers and roads.

import sys
from collections import deque


# Data Structures
# Graph Class

class Graph:
    """
    Weighted undirected graph representing waste collection network.
    Vertices: Waste collection centers and processing units
    Edges: Roads with travel costs
    """

    def __init__(self):
        """Initialize empty graph with adjacency list."""
        self.adjacency_list = {}
        self.vertices = set()
        self.edges = []
        self.min_edge_weight = float('inf')

    def add_vertex(self, vertex):
        """Add a vertex to the graph."""
        self.vertices.add(vertex)
        if vertex not in self.adjacency_list:
            self.adjacency_list[vertex] = {}

    def add_edge(self, u, v, weight):
        """
        Add an undirected edge with weight between vertices u and v.

        Args:
            u: Source vertex
            v: Destination vertex
            weight: Edge weight (travel cost)
        """
        # Add vertices if they don't exist
        self.add_vertex(u)
        self.add_vertex(v)

        # Add undirected edge
        self.adjacency_list[u][v] = weight
        self.adjacency_list[v][u] = weight

        # Track edge for min weight calculation
        self.edges.append((u, v, weight))
        self.min_edge_weight = min(self.min_edge_weight, weight)

    def get_neighbors(self, vertex):
        """Return neighbors of a vertex with their weights."""
        return self.adjacency_list.get(vertex, {})

    def get_edge_weight(self, u, v):
        """Return weight of edge between u and v."""
        return self.adjacency_list.get(u, {}).get(v, float('inf'))

    def __str__(self):
        """String representation of the graph."""
        result = f"Graph with {len(self.vertices)} vertices:\n"
        for vertex in sorted(self.vertices):
            neighbors = self.get_neighbors(vertex)
            result += f"{vertex}: {neighbors}\n"
        return result


# Heuristic Function

def bfs_shortest_edge_count(graph, start, goal):
    """
    Calculate shortest path in terms of number of edges using BFS.

    Args:
        graph: Graph object
        start: Starting vertex
        goal: Goal vertex

    Returns:
        int: Minimum number of edges from start to goal
    """
    if start == goal:
        return 0

    visited = {start}
    queue = deque([(start, 0)])  # (vertex, distance in edges)

    while queue:
        vertex, distance = queue.popleft()

        for neighbor in graph.get_neighbors(vertex):
            if neighbor == goal:
                return distance + 1
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))

    return float('inf')  # No path exists


def heuristic(graph, node, goal):
    """
    Admissible heuristic for IDA* algorithm.
    h(n) = min_edge_weight x shortest_edge_count(n, goal)

    This heuristic is:
    - Admissible: Never overestimates actual cost
    - Consistent: Satisfies triangle inequality
    - Efficient: Pre-computable using BFS

    Args:
        graph: Graph object
        node: Current node
        goal: Goal node

    Returns:
        float: Heuristic estimate from node to goal
    """
    if node == goal:
        return 0

    edge_count = bfs_shortest_edge_count(graph, node, goal)
    if edge_count == float('inf'):
        return float('inf')

    return graph.min_edge_weight * edge_count


# IDA* Algorithm

def ida_star_search(graph, source, goal):
    """
    IDA* (Iterative Deepening A*) algorithm implementation.

    IDA* combines iterative deepening DFS with A* pruning using f-cost thresholds.
    It uses linear memory O(d) where d is the depth of the solution.

    Args:
        graph: Graph object
        source: Starting vertex
        goal: Goal vertex

    Returns:
        tuple: (path, total_cost, nodes_explored, visited_sequence)
            path: List of vertices from source to goal
            total_cost: Sum of edge weights along the path
            nodes_explored: Number of nodes visited during search
            visited_sequence: Order in which nodes were visited during search
    """
    if source == goal:
        return [source], 0, 1, [source]

    # Initial threshold = heuristic estimate from source to goal
    threshold = heuristic(graph, source, goal)
    nodes_explored = 0
    visited_sequence = []

    while True:
        # Depth-limited search with current threshold
        path = [source]
        result, new_threshold, path_found, nodes_this_iteration = depth_limited_search(
            graph, path, 0, threshold, goal, source, visited_sequence
        )

        nodes_explored += nodes_this_iteration

        if result == "FOUND":
            # Calculate total cost of the path
            total_cost = 0
            for i in range(len(path_found) - 1):
                total_cost += graph.get_edge_weight(path_found[i], path_found[i + 1])
            return path_found, total_cost, nodes_explored, visited_sequence

        if new_threshold == float('inf'):
            return None, float('inf'), nodes_explored, visited_sequence  # No solution exists

        threshold = new_threshold


def depth_limited_search(graph, path, g_cost, threshold, goal, source, visited_sequence):
    """
    Depth-limited search with f-cost pruning for IDA*.

    Args:
        graph: Graph object
        path: Current path from source
        g_cost: Actual cost from source to current node
        threshold: Current f-cost threshold
        goal: Goal node
        source: Source node (for cost calculation)
        visited_sequence: List to record node visit order during search

    Returns:
        tuple: (result, new_threshold, path, nodes_explored)
            result: "FOUND", "NOT_FOUND", or "CONTINUE"
            new_threshold: Minimum f-cost that exceeded threshold
            path: Path found (if result is "FOUND")
            nodes_explored: Number of nodes visited
    """
    nodes_explored = 1
    current_node = path[-1]
    visited_sequence.append(current_node)

    # Calculate f(n) = g(n) + h(n)
    h_cost = heuristic(graph, current_node, goal)
    f_cost = g_cost + h_cost

    # If f-cost exceeds threshold, prune this branch
    if f_cost > threshold:
        return "CONTINUE", f_cost, None, nodes_explored

    # Check if we reached the goal
    if current_node == goal:
        return "FOUND", f_cost, path.copy(), nodes_explored

    # Generate minimum f-cost among children
    min_threshold = float('inf')

    # Explore neighbors
    for neighbor, edge_cost in sorted(graph.get_neighbors(current_node).items()):
        # Avoid cycles (don't revisit nodes in current path)
        if neighbor in path:
            continue

        # Add neighbor to path
        path.append(neighbor)

        # Recursive search
        result, child_threshold, child_path, child_nodes = depth_limited_search(
            graph, path, g_cost + edge_cost, threshold, goal, source, visited_sequence
        )

        nodes_explored += child_nodes

        if result == "FOUND":
            return "FOUND", child_threshold, child_path, nodes_explored

        if child_threshold < min_threshold:
            min_threshold = child_threshold

        # Backtrack
        path.pop()

    return "NOT_FOUND", min_threshold, None, nodes_explored


# Input File Parser

def parse_input_file(filename):
    """
    Parse input file and extract graph information.

    Expected format:
    Number of Locations: N
    Number of Roads: M
    Road Connections:
    location1 location2 weight
    ...
    Source: source_location
    Destination: destination_location

    Args:
        filename: Path to input file

    Returns:
        tuple: (graph, source, destination)
    """
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: Input file '{filename}' not found.")
        return None, None, None
    except Exception as e:
        print(f"Error reading input file: {e}")
        return None, None, None

    graph = Graph()
    source = None
    destination = None
    num_roads = 0

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if not line or line.startswith('#'):
            i += 1
            continue

        # Parse number of locations
        if line.startswith("Number of Locations"):
            num_locations = int(line.split(':')[1].strip())

        # Parse number of roads
        elif line.startswith("Number of Roads"):
            num_roads = int(line.split(':')[1].strip())

        # Parse road connections
        elif line.startswith("Road Connections"):
            i += 1
            # Read exactly num_roads connections
            for _ in range(num_roads):
                if i >= len(lines):
                    break
                road_line = lines[i].strip()
                if not road_line:
                    break
                parts = road_line.split()
                if len(parts) == 3:
                    u, v, weight = parts
                    try:
                        weight = int(weight)
                        graph.add_edge(u, v, weight)
                    except ValueError:
                        print(f"Error: Invalid weight '{weight}' for edge {u}-{v}")
                i += 1
            continue  # Skip the main loop increment since i is already at the correct position

        # Parse source
        elif line.startswith("Source"):
            source = line.split(':')[1].strip()

        # Parse destination
        elif line.startswith("Destination"):
            destination = line.split(':')[1].strip()

        i += 1

    # Validate input
    if source is None:
        print("Error: Source location not specified in input file.")
    if destination is None:
        print("Error: Destination location not specified in input file.")
    if source and source not in graph.vertices:
        print(f"Error: Source '{source}' not found in graph.")
    if destination and destination not in graph.vertices:
        print(f"Error: Destination '{destination}' not found in graph.")

    return graph, source, destination


# Output Generator

def generate_output(path, total_cost, nodes_explored, visited_sequence, output_filename):
    """
    Generate output file with search results.

    Args:
        path: Optimal path found
        total_cost: Total travel cost
        nodes_explored: Number of nodes explored
        visited_sequence: Order in which nodes were visited during search
        output_filename: Path to output file
    """
    try:
        with open(output_filename, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("IDA* SEARCH RESULTS\n")
            f.write("=" * 60 + "\n\n")

            f.write("Optimal Path Found:\n")
            f.write(" -> ".join(path) + "\n\n")

            f.write(f"Total Travel Cost: {total_cost}\n\n")

            f.write(f"Number of Nodes Explored: {nodes_explored}\n\n")

            f.write("Locations Visited During Search:\n")
            for i, location in enumerate(visited_sequence):
                f.write(f"{i+1}. {location}\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("SEARCH COMPLETE\n")
            f.write("=" * 60 + "\n")

        print(f"Output successfully written to '{output_filename}'")
        return True
    except Exception as e:
        print(f"Error writing output file: {e}")
        return False


def print_results(path, total_cost, nodes_explored, visited_sequence):
    """
    Print search results to console.

    Args:
        path: Optimal path found
        total_cost: Total travel cost
        nodes_explored: Number of nodes explored
        visited_sequence: Order in which nodes were visited during search
    """
    print("\n" + "=" * 60)
    print("IDA* SEARCH RESULTS")
    print("=" * 60)
    print(f"\nOptimal Path Found:")
    print(" -> ".join(path))
    print(f"\nTotal Travel Cost: {total_cost}")
    print(f"Number of Nodes Explored: {nodes_explored}")
    print(f"\nLocations Visited During Search:")
    for i, location in enumerate(visited_sequence):
        print(f"  {i+1}. {location}")
    print("=" * 60)


def run_test_case_1():
    # Test Case 1
    input_file = "inputPS1.txt"
    output_file = "outputPS1.txt"

    print("=" * 60)
    print("SMART WASTE COLLECTION ROBOT AGENT")
    print("IDA* Pathfinding Algorithm - Test Case 1")
    print("=" * 60)
    print(f"\nReading input from: {input_file}")

    # Parse input file
    graph, source, destination = parse_input_file(input_file)

    if graph is None or source is None or destination is None:
        print("\nError: Failed to parse input file.")
    else:
        print(f"\nGraph loaded successfully:")
        print(f"  Vertices: {len(graph.vertices)}")
        print(f"  Edges: {len(graph.edges)}")
        print(f"  Minimum Edge Weight: {graph.min_edge_weight}")
        print(f"\nSource: {source}")
        print(f"Destination: {destination}")

        print("\n" + "-" * 60)
        print("Starting IDA* Search...")
        print("-" * 60)

        # Run IDA* search
        path, total_cost, nodes_explored, visited_sequence = ida_star_search(graph, source, destination)

        if path is None:
            print("\nNo path found from source to destination.")
            print("The locations may not be connected in the graph.")
        else:
            # Print results to console
            print_results(path, total_cost, nodes_explored, visited_sequence)

            # Generate output file
            generate_output(path, total_cost, nodes_explored, visited_sequence, output_file)

            print("\nSearch completed successfully!")


def run_test_case_2():
    # Test Case 2 - Create input file programmatically
#     test2_input = """Number of Locations: 5
# Number of Roads: 6
# Road Connections:
# A B 3
# A C 2
# B D 4
# C D 1
# C E 7
# D E 2
# Source: A
# Destination: E
# """

#     with open("inputPS1_case2.txt", "w") as f:
#         f.write(test2_input)

#     print("")
#     print("=" * 60)
#     print("Test Case 2 input file created: inputPS1_case2.txt")

    # Run Test Case 2
    input_file = "inputPS1_case2.txt"
    output_file = "outputPS1_case2.txt"

    print("\n" + "=" * 60)
    print("SMART WASTE COLLECTION ROBOT AGENT")
    print("IDA* Pathfinding Algorithm - Test Case 2")
    print("=" * 60)
    print(f"\nReading input from: {input_file}")

    # Parse input file
    graph, source, destination = parse_input_file(input_file)

    if graph is None or source is None or destination is None:
        print("\nError: Failed to parse input file.")
    else:
        print(f"\nGraph loaded successfully:")
        print(f"  Vertices: {len(graph.vertices)}")
        print(f"  Edges: {len(graph.edges)}")
        print(f"  Minimum Edge Weight: {graph.min_edge_weight}")
        print(f"\nSource: {source}")
        print(f"Destination: {destination}")

        print("\n" + "-" * 60)
        print("Starting IDA* Search...")
        print("-" * 60)

        # Run IDA* search
        path, total_cost, nodes_explored, visited_sequence = ida_star_search(graph, source, destination)

        if path is None:
            print("\nNo path found from source to destination.")
            print("The locations may not be connected in the graph.")
        else:
            # Print results to console
            print_results(path, total_cost, nodes_explored, visited_sequence)

            # Generate output file
            generate_output(path, total_cost, nodes_explored, visited_sequence, output_file)

            print("\nSearch completed successfully!")


if __name__ == "__main__":
    run_test_case_1()
    run_test_case_2()
