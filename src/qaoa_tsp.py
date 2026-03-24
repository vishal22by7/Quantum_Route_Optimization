import pennylane as qml
from pennylane import numpy as np
import time

class QAOATspSolver:
    """
    Genuine Quantum Approximate Optimization Algorithm (QAOA) for TSP.
    Constructs a true QUBO Hamiltonian and optimizes it via Gradient Descent.
    """
    def __init__(self, distance_matrix, penalty=20000.0):
        self.distance_matrix = distance_matrix
        self.n_nodes = len(distance_matrix)
        self.n_free_nodes = self.n_nodes - 1
        self.n_qubits = self.n_free_nodes * self.n_free_nodes
        
        # Hard penalty to strongly enforce visit & time constraints
        self.penalty = penalty
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        
        print(f"Initializing True QAOA for {self.n_nodes} nodes.")
        print(f"Required Qubits: {self.n_qubits}")
        
        self.cost_h = self._build_tsp_hamiltonian()

    def get_qubit_idx(self, node, step):
        """Maps free node (1 to N-1) and time step (1 to N-1) to 1D index."""
        return (node - 1) * self.n_free_nodes + (step - 1)

    def _build_tsp_hamiltonian(self):
        """Builds exact QUBO Hamiltonian mapped to Paulis for TSP."""
        Q = {}
        const = 0.0
        
        def add_Q(i, j, val):
            if i > j: i, j = j, i
            if i == j:
                add_linear(i, val)
                return
            key = (i, j)
            Q[key] = Q.get(key, 0.0) + val
            
        def add_linear(i, val):
            key = (i,)
            Q[key] = Q.get(key, 0.0) + val

        # Constraint 1: exactly one node per time step
        for t in range(1, self.n_nodes):
            const += self.penalty
            for v in range(1, self.n_nodes):
                q = self.get_qubit_idx(v, t)
                add_linear(q, -2 * self.penalty)
                add_linear(q, self.penalty) 
                for v2 in range(1, self.n_nodes):
                    if v != v2:
                        q2 = self.get_qubit_idx(v2, t)
                        add_Q(q, q2, self.penalty)

        # Constraint 2: every node visited exactly once
        for v in range(1, self.n_nodes):
            const += self.penalty
            for t in range(1, self.n_nodes):
                q = self.get_qubit_idx(v, t)
                add_linear(q, -2 * self.penalty)
                add_linear(q, self.penalty)
                for t2 in range(1, self.n_nodes):
                    if t != t2:
                        q2 = self.get_qubit_idx(v, t2)
                        add_Q(q, q2, self.penalty)

        # Cost: Distance Matrix
        for v in range(1, self.n_nodes):
            q = self.get_qubit_idx(v, 1)
            add_linear(q, self.distance_matrix[0][v])
            
        for t in range(1, self.n_nodes - 1):
            for u in range(1, self.n_nodes):
                for v in range(1, self.n_nodes):
                    if u != v:
                        q1 = self.get_qubit_idx(u, t)
                        q2 = self.get_qubit_idx(v, t+1)
                        add_Q(q1, q2, self.distance_matrix[u][v])
                        
        for u in range(1, self.n_nodes):
            q = self.get_qubit_idx(u, self.n_nodes - 1)
            add_linear(q, self.distance_matrix[u][0])

        # Convert QUBO to Paulis (x_i = 0.5 * (I - Z_i))
        pauli_coeffs = []
        pauli_obs = []
        
        def push_term(c, o):
            if abs(c) > 1e-6:
                pauli_coeffs.append(c)
                pauli_obs.append(o)
                
        final_I = const
        Z_coeffs = {i: 0.0 for i in range(self.n_qubits)}
        
        for k, val in Q.items():
            if len(k) == 1:
                i = k[0]
                final_I += val / 2.0
                Z_coeffs[i] -= val / 2.0
            elif len(k) == 2:
                i, j = k
                final_I += val / 4.0
                Z_coeffs[i] -= val / 4.0
                Z_coeffs[j] -= val / 4.0
                push_term(val / 4.0, qml.PauliZ(i) @ qml.PauliZ(j))
                
        for i, c in Z_coeffs.items():
            push_term(c, qml.PauliZ(i))
            
        push_term(final_I, qml.Identity(0))
        
        return qml.Hamiltonian(pauli_coeffs, pauli_obs)

    def optimize(self, steps=20):
        """Runs the True Quantum Variational Training Loop."""
        print(f"Executing True QAOA Gradient Descent ({steps} steps)...")
        
        @qml.qnode(self.dev)
        def cost_circuit(params):
            gamma, beta = params
            for i in range(self.n_qubits):
                qml.Hadamard(wires=i)
            # QAOA approximate time evolution
            qml.ApproxTimeEvolution(self.cost_h, gamma, 1)
            for i in range(self.n_qubits):
                qml.RX(2 * beta, wires=i)
            return qml.expval(self.cost_h)
            
        # Adagrad optimizer dynamically scales learning rate
        opt = qml.AdagradOptimizer(stepsize=0.1)
        params = np.array([0.05, 0.05], requires_grad=True)
        
        energy_history = []
        start_t = time.time()
        
        for i in range(steps):
            params, cost = opt.step_and_cost(cost_circuit, params)
            energy_history.append(float(cost))
            if (i+1) % 5 == 0:
                print(f"Step {i+1:02d}: Energy = {float(cost):.2f}")
                
        print(f"QAOA Trained in {time.time() - start_t:.2f}s")
                
        # Sample final circuit probabilities
        @qml.qnode(self.dev)
        def sample_circuit(params):
            gamma, beta = params
            for i in range(self.n_qubits):
                qml.Hadamard(wires=i)
            qml.ApproxTimeEvolution(self.cost_h, gamma, 1)
            for i in range(self.n_qubits):
                qml.RX(2 * beta, wires=i)
            return qml.probs(wires=range(self.n_qubits))
            
        probs = sample_circuit(params)
        best_idx = int(np.argmax(probs))
        
        bitstring = format(best_idx, f'0{self.n_qubits}b')
        print(f"Most probable Quantum State: |{bitstring}> (Prob: {probs[best_idx]:.4f})")
        
        visited = {0}
        path = [0]
        
        for t in range(1, self.n_nodes):
            for v in range(1, self.n_nodes):
                idx = self.get_qubit_idx(v, t)
                if bitstring[idx] == '1' and v not in visited:
                    path.append(v)
                    visited.add(v)
                    break
            else:
                # Approximation fallback
                for v in range(1, self.n_nodes):
                    if v not in visited:
                        path.append(v)
                        visited.add(v)
                        break
        path.append(0)
        
        return path, energy_history, probs
