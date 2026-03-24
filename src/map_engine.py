import osmnx as ox
import networkx as nx
import numpy as np
import random
import folium

class MapEngine:
    """
    Geospatial engine that downloads real-world city streets and
    prepares the distance matrix for the Quantum TSP Solver.
    """
    
    def __init__(self, place_name="Indiranagar, Bengaluru, India"):
        self.place_name = place_name
        self.graph = None
        self.nodes = None
        self.edges = None
        self.delivery_nodes = []
        self.distance_matrix = None

    def download_city_graph(self, network_type="drive", dist=5000):
        """Downloads the graph from OpenStreetMap within a bounding box radius."""
        print(f"Downloading street network for: {self.place_name} ({dist}m radius)...")
        self.graph = ox.graph_from_address(self.place_name, dist=dist, network_type=network_type)
        
        hwy_speeds = {"residential": 35, "primary": 50, "secondary": 40, "tertiary": 35}
        self.graph = ox.add_edge_speeds(self.graph, hwy_speeds=hwy_speeds, fallback=35)
        self.graph = ox.add_edge_travel_times(self.graph)
        
        self.nodes, self.edges = ox.graph_to_gdfs(self.graph)
        print(f"Graph downloaded: {len(self.nodes)} intersections, {len(self.edges)} streets.")
        return self.graph

    def sample_delivery_nodes(self, n_nodes=4, seed=None, max_radius_meters=5000):
        """Randomly selects N valid intersection nodes within a driving radius."""
        if self.graph is None:
            raise ValueError("You must download the graph first.")
            
        if seed is not None:
            random.seed(seed)
        all_nodes = list(self.graph.nodes())
        
        # Ensure we pick nodes that belong to the largest connected component 
        # (Fixes the standard 'disconnected node' flaw in TSP algorithms)
        largest_cc = max(nx.strongly_connected_components(self.graph), key=len)
        valid_nodes = list(largest_cc)
        
        warehouse = random.choice(valid_nodes)
        
        lengths = nx.single_source_dijkstra_path_length(self.graph, warehouse, cutoff=max_radius_meters, weight='length')
        nearby_nodes = list(lengths.keys())
        
        if len(nearby_nodes) < n_nodes:
             print(f"Warning: Only {len(nearby_nodes)} nodes within {max_radius_meters}m. Falling back to wider search.")
             nearby_nodes = valid_nodes
             
        if warehouse in nearby_nodes:
            nearby_nodes.remove(warehouse)
        
        deliveries = random.sample(nearby_nodes, n_nodes - 1)
        
        self.delivery_nodes = [warehouse] + deliveries
        print(f"Selected warehouse and {n_nodes - 1} nearby delivery points.")
        return self.delivery_nodes

    def build_distance_matrix(self):
        """Calculates the shortest driving path distance between all selected nodes."""
        if not self.delivery_nodes:
            raise ValueError("Must sample delivery nodes first.")
            
        n = len(self.delivery_nodes)
        self.distance_matrix = np.zeros((n, n))
        
        print("Calculating true driving distances (Distance Matrix)...")
        for i in range(n):
            for j in range(n):
                if i != j:
                    source = self.delivery_nodes[i]
                    target = self.delivery_nodes[j]
                    # 'length' is in meters
                    dist = nx.shortest_path_length(self.graph, source, target, weight='length')
                    self.distance_matrix[i][j] = dist
                    
        return self.distance_matrix

    def plot_map_with_route(self, route_indices=None):
        """Generates an interactive Folium map."""
        if self.graph is None:
            return None
            
        # Calculate center based specifically on the sampled delivery waypoints
        delivery_coords = [(self.graph.nodes[node]['y'], self.graph.nodes[node]['x']) for node in self.delivery_nodes]
        center_lat = sum(p[0] for p in delivery_coords) / len(delivery_coords)
        center_lon = sum(p[1] for p in delivery_coords) / len(delivery_coords)
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles="CartoDB positron")
        
        # Automatically fit the map zoom to include all points
        m.fit_bounds(delivery_coords)
        
        # Plot delivery points
        for i, node_id in enumerate(self.delivery_nodes):
            lat = self.graph.nodes[node_id]['y']
            lon = self.graph.nodes[node_id]['x']
            
            if i == 0:
                # Warehouse Marker
                folium.Marker(
                    [lat, lon], 
                    tooltip="Warehouse (Base)",
                    icon=folium.Icon(color="green", icon="home")
                ).add_to(m)
            else:
                # Standard Drop-off Marker
                folium.Marker(
                    [lat, lon], 
                    tooltip=f"Drop-off {i}",
                    icon=folium.Icon(color="blue", icon="info-sign")
                ).add_to(m)
            
        if route_indices is not None and len(route_indices) > 0:
            route_coords = []
            for i in range(len(route_indices) - 1):
                u = self.delivery_nodes[route_indices[i]]
                v = self.delivery_nodes[route_indices[i+1]]
                path = nx.shortest_path(self.graph, u, v, weight='length')
                for node in path:
                    lat = self.graph.nodes[node]['y']
                    lon = self.graph.nodes[node]['x']
                    route_coords.append((lat, lon))
                    
            folium.PolyLine(
                route_coords,
                weight=5,
                color='red',
                opacity=0.8
            ).add_to(m)
            
        return m

if __name__ == "__main__":
    # Test script for the Geospatial Engine
    engine = MapEngine("Indiranagar, Bengaluru, India")
    engine.download_city_graph()
    engine.sample_delivery_nodes(n_nodes=4)
    dist_matrix = engine.build_distance_matrix()
    
    print("\n--- Route Distance Matrix (Meters) ---")
    print(dist_matrix)
