import streamlit as st
from streamlit_folium import st_folium
import pandas as pd
from src.map_engine import MapEngine
from src.qaoa_tsp import QAOATspSolver
from src.classical_router import ClassicalGreedyRouter

st.set_page_config(
    page_title="Enterprise Quantum Logistics",
    layout="wide"
)

# Professional CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #f8f9fa; color: #212529; }
    h1, h2, h3 { color: #2c3e50; font-weight: 600; }
    .stMetric label { color: #6c757d; font-weight: 500; }
    </style>
""", unsafe_allow_html=True)

st.title("Quantum Logistics Engine")
st.markdown("Enterprise Operations & Routing Intelligence")

@st.cache_resource(show_spinner=False)
def get_cached_map(city, radius):
    """Downloads and caches the OSMnx graph for a city/radius pair."""
    engine = MapEngine(place_name=city)
    engine.download_city_graph(dist=radius)
    return engine

def get_matrix(_engine, n_points, radius_limit):
    """Samples nodes and builds a distance matrix (fast, no caching needed to allow resampling)."""
    nodes = _engine.sample_delivery_nodes(n_nodes=n_points, max_radius_meters=radius_limit)
    matrix = _engine.build_distance_matrix()
    return nodes, matrix

st.sidebar.header("Operations Configuration")
city_target = st.sidebar.text_input("Region", "Indiranagar, Bengaluru, Karnataka")
# Defaulting to 5000m radius and 4 endpoints for a standard professional scenario
map_radius = st.sidebar.slider("Extraction Radius (m)", 1000, 10000, 5000, step=500)
n_stops = st.sidebar.slider("Delivery Endpoints", 2, 4, 4)
st.sidebar.caption("Simulated quantum constraints enforce a maximum of 4 endpoints for real-time local VQE execution.")

# Performance-Optimized Map Loading Logic
if 'map_engine_loc' not in st.session_state or st.session_state.map_engine_loc != city_target or st.session_state.get('map_engine_radius') < map_radius or st.sidebar.button("Reload Regional Data"):
    with st.spinner("Synchronizing geospatial grid..."):
        try:
            # Uses caching to prevent redundant internet calls
            st.session_state.map_engine = get_cached_map(city_target, map_radius)
            st.session_state.map_engine_loc = city_target
            st.session_state.map_engine_radius = map_radius
            st.session_state.map_error = None
            st.session_state.route = None
            
            # Reset points to trigger fresh sampling
            if 'delivery_nodes' in st.session_state:
                del st.session_state.delivery_nodes
        except Exception as e:
            st.session_state.map_error = str(e)

if st.session_state.get('map_error'):
    st.error(f"Geospatial retrieval failed: {st.session_state.map_error}")
    st.stop()
    
engine = st.session_state.map_engine

# Waypoint Sampling Logic (Reactive to sliders and manual resample button)
should_resample = st.sidebar.button("Resample Waypoints")
params_changed = st.session_state.get('last_n_stops') != n_stops or st.session_state.get('last_radius') != map_radius

if 'delivery_nodes' not in st.session_state or should_resample or params_changed:
    with st.spinner("Calculating feasible transport waypoints..."):
        nodes, matrix = get_matrix(st.session_state.map_engine, n_stops, map_radius * 0.8)
        st.session_state.delivery_nodes = nodes
        st.session_state.dist_matrix = matrix
        st.session_state.route = None
        st.session_state.last_n_stops = n_stops
        st.session_state.last_radius = map_radius

if st.sidebar.button("Execute Quantum Optimization", type="primary"):
    with st.spinner("Initiating QAOA Simulator & Classical Baseline routines..."):
        # Classical Runtime
        greedy_benchmark = ClassicalGreedyRouter(st.session_state.dist_matrix)
        c_route, c_dist = greedy_benchmark.optimize()
        st.session_state.c_dist = c_dist
        
        # Quantum Runtime
        solver = QAOATspSolver(st.session_state.dist_matrix)
        q_route, energy_history, probs = solver.optimize(steps=30)
        st.session_state.route = q_route
        st.session_state.energy_history = energy_history
        st.session_state.probs = probs

# Presentation Layout
if st.session_state.get('route') is not None:
    q_route = st.session_state.route
    route_str = " -> ".join([f"Node {n}" for n in q_route])
    st.success(f"Optimal Sequential Path: {route_str}")

with st.spinner("Rendering interface..."):
    m = engine.plot_map_with_route(st.session_state.get('route'))
    if m is not None:
        # Reduced map dimensions for better UI balance
        st_folium(m, width=700, height=400, returned_objects=[])

if st.session_state.get('route') is not None:
    st.markdown("---")
    c_dist = st.session_state.c_dist
    q_route = st.session_state.route
    q_dist = sum(st.session_state.dist_matrix[q_route[i]][q_route[i+1]] for i in range(len(q_route) - 1))
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Route Distance", f"{q_dist/1000:.2f} km", delta=f"{(q_dist - c_dist)/1000:.2f} km vs Classical", delta_color="inverse")
        
        SAVED_KM = (c_dist - q_dist) / 1000.0
        SAVED_MINUTES = (SAVED_KM / 30.0) * 60.0
        st.metric("Driver Time Reclaimed", f"{max(0, SAVED_MINUTES):.1f} min", delta="Operational Overhead Reduction", delta_color="normal")
        
    with col2:
        SAVED_CO2 = SAVED_KM * 0.115
        st.metric("Carbon Emissions Avoided", f"{max(0, SAVED_CO2):.2f} kg CO2", delta="Sustainability Improvement", delta_color="normal")

    st.markdown("---")

    if st.session_state.get('energy_history') is not None:
        colA, colB = st.columns(2)
        with colA:
            st.write("**Variational Energy Convergence**")
            st.line_chart(st.session_state.energy_history)
        with colB:
            st.write("**Final State Probabilities**")
            probs = st.session_state.probs
            n_qubits = len(probs).bit_length() - 1
            top_indices = probs.argsort()[-10:][::-1]
            
            prob_dict = {}
            for idx in top_indices:
                if probs[idx] > 0.001:
                    bitstring = format(idx, f'0{n_qubits}b')
                    prob_dict[f"|{bitstring}⟩"] = probs[idx]
            
            df_probs = pd.DataFrame(prob_dict.values(), index=prob_dict.keys(), columns=["Probability"])
            st.bar_chart(df_probs)

    st.markdown("---")
    st.write("**Source Distance Matrix (Meters)**")
    df_dist = pd.DataFrame(st.session_state.dist_matrix).astype(int)
    st.dataframe(df_dist, width='stretch')

st.markdown("---")
st.caption("Powered by NetworkX & PennyLane QAOA Architecture. Developed for Enterprise Logistics.")
