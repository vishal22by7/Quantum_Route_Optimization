class ClassicalGreedyRouter:
    """
    Classical Greedy Router (Baseline algorithm).
    Picks the closest next stop iteratively, creating a closed loop.
    """
    def __init__(self, distance_matrix):
        self.distance_matrix = distance_matrix
        self.n_nodes = len(distance_matrix)
        
    def optimize(self):
        """Runs the Greedy TSP heuristic."""
        unvisited = set(range(1, self.n_nodes))
        current_node = 0 # Always start at the Warehouse
        route = [0]
        total_dist = 0.0
        
        while unvisited:
            next_node = None
            min_dist = float('inf')
            
            for candidate in unvisited:
                d = self.distance_matrix[current_node][candidate]
                if d < min_dist:
                    min_dist = d
                    next_node = candidate
                    
            route.append(next_node)
            total_dist += min_dist
            unvisited.remove(next_node)
            current_node = next_node
            
        route.append(0)
        total_dist += self.distance_matrix[current_node][0]
        
        return route, total_dist
