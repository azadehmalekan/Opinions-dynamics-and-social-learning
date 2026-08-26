import numpy as np 
from src.neighbors import  hk_update_cell_numba
from numba import njit


@njit
def Deffuant_Weisbuch(x, epsilon, mu):

    N = len(x)

    i = np.random.randint(0, N)
    j = np.random.randint(0, N)

    while j == i:
        j = np.random.randint(0, N)

    xi = x[i]
    xj = x[j]

    if abs(xi - xj) < epsilon:

        x[i] = xi + mu * (xj - xi)
        x[j] = xj + mu * (xi - xj)

    mean_X = x.mean()

    return x, mean_X


@njit
def Deffuant_Weisbuch_network(x,A, epsilon, mu):

    N = len(x)

    i = np.random.randint(0, N)
    j = np.random.randint(0, N)

    while j == i:
        j = np.random.randint(0, N)

    xi = x[i]
    xj = x[j]
    
    if A[i,j] != 0:
        if abs(xi - xj) < epsilon:
            x[i] = xi + mu * (xj - xi)
            x[j] = xj + mu * (xi - xj)

    mean_X = x.mean()

    return x, mean_X



def Hegselmann_Krause_1(x, epsilon):


    # Opinions at time t
    x_old = x.copy()

    # Opinions at time t+1
    x_new = np.empty(len(x))

    for i in range(len(x)):

        # Find all confidence neighbors using x(t)
        neighbors = np.abs(x_old - x_old[i]) <= epsilon

        # Synchronous HK update
        x_new[i] = np.mean(x_old[neighbors])

    mean_X = x_new.mean()

    return x_new, mean_X


def Hegselmann_Krause(x, epsilon):


    # Synchronous HK update
    x_new = get_neighbors_HK(x, epsilon)

    mean_X = x_new.mean()

    return x_new, mean_X


@njit
def Hegselmann_Krause_numba(x, epsilon):

    x_new = hk_update_cell_numba(x, epsilon)

    mean_X = x_new.mean()

    return x_new, mean_X




def Hegselmann_Krause_network(x, A, epsilon):

    # Opinions at time t
    x_old = x.copy()

    # Opinions at time t+1
    x_new = np.empty(len(x))

    for i in range(len(A)):

        # Network neighbors
        network_neighbors = (A[i, :] != 0)

        # Bounded-confidence neighbors
        confidence_neighbors = (
            np.abs(x_old - x_old[i]) <= epsilon
        )

        # Must satisfy both conditions
        neighbors = network_neighbors & confidence_neighbors

        # Include the agent itself
        neighbors[i] = True

        # Synchronous HK update
        x_new[i] = np.mean(x_old[neighbors])

    mean_X = x_new.mean()

    return x_new, mean_X






def Degroot(x, W):
    x_new = W @ x
    mean_X = x_new.mean()

    return  x_new, mean_X



def weight_matrix(A, mu):

    degree = A.sum(axis=1)

    W = np.zeros_like(A, dtype=float)

    for i in range(len(A)):

        if degree[i] > 0:
            W[i, :] = mu * A[i, :] / degree[i]
            W[i, i] = 1 - mu

        else:
            W[i, i] = 1.0

    return W

def weight_matrix_DG(N, mu_dg):

    #A = np.random.rand(N, N) < p
    
    #np.fill_diagonal(A, True)

    #W = A.astype(float)

    #W /= W.sum(axis=1, keepdims=True)
    
    P = np.random.rand(N, N)
    P = P / P.sum(axis=1, keepdims=True)

    W = (1 - mu_dg) * np.eye(N) + mu_dg * P

    return W





# ============================================================
# Find clusters and isolated agents
# ============================================================


def find_clusters(x, tolerance=1e-3):

    x_sorted = np.sort(np.asarray(x))

    if len(x_sorted) == 0:
        return []

    clusters = []

    start = 0

    for i in range(1, len(x_sorted)):

        if abs(x_sorted[i] - x_sorted[i - 1]) > tolerance:

            clusters.append(x_sorted[start:i])

            start = i

    # Add the last cluster
    clusters.append(x_sorted[start:])

    return clusters



def check_convergence(x_old,x_new,tolerance_consensus,tolerance_stationary):

    spread = x_new.max() - x_new.min()

    change = np.max(np.abs(x_new - x_old))
    #print("change:",change)

    # Consensus
    if spread < tolerance_consensus:
        return "consensus"

    # Stationary state
    if change < tolerance_stationary:
        return "stationary"

    # Still evolving
    return "continue"



def check_convergence_DW(x_old,x_new,t,tolerance_consensus,

                          tolerance_stationary,window,cluster_tolerance,previous_number_clusters,
                          previous_centers,stable_windows,required_stable_windows):

    # ========================================================
    # 1. Check consensus
    # ========================================================

    spread = x_new.max() - x_new.min()

    if spread < tolerance_consensus:

        return ("consensus",stable_windows,len(previous_centers) if previous_centers is not None else 0,previous_centers)


    # ========================================================
    # 2. Check cluster stability
    # ========================================================

    if t % window != 0:

        return ("continue",stable_windows,previous_number_clusters, previous_centers)


    # --------------------------------------------------------
    # Find clusters
    # --------------------------------------------------------

    clusters = find_clusters(x_new,tolerance=cluster_tolerance)

    number_clusters = len(clusters)


    # --------------------------------------------------------
    # Calculate cluster centers
    # --------------------------------------------------------

    centers = np.array([np.mean(cluster)for cluster in clusters])


    # ========================================================
    # Compare with previous window
    # ========================================================

    if previous_number_clusters == number_clusters:

        if number_clusters > 0:

            center_change = np.max(np.abs(centers - previous_centers))

        else:

            center_change = 0.0


        if center_change < tolerance_stationary:

            stable_windows += 1

        else:

            stable_windows = 0

    else:

        stable_windows = 0


    # --------------------------------------------------------
    # Stationary multi-cluster state
    # --------------------------------------------------------

    if stable_windows >= required_stable_windows:

        return ("stationary",stable_windows,number_clusters,centers)


    # --------------------------------------------------------
    # Continue simulation
    # --------------------------------------------------------

    return ("continue",stable_windows,number_clusters,centers)

