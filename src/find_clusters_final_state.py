import numpy as np 




# ============================================================
# Find clusters and isolated agents
# ============================================================


def find_clusters(x, tolerance):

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




def find_clusters_network(x, A, tolerance):

    N = len(x)

    visited = np.zeros(N, dtype=bool)
    clusters = []

    for start in range(N):

        if visited[start]:
            continue

        stack = [start]
        visited[start] = True
        cluster = []

        while stack:

            i = stack.pop()
            cluster.append(i)

            for j in range(N):

                if visited[j]:
                    continue

                # Must be connected in the network
                if A[i, j] == 0:
                    continue

                # Opinions must be close
                if abs(x[i] - x[j]) > tolerance:
                    continue

                visited[j] = True
                stack.append(j)

        clusters.append(cluster)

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



def check_convergence_DW(x,t,tolerance_consensus,tolerance_stationary,window,cluster_tolerance
                                 ,previous_number_clusters,previous_centers,stable_windows,required_stable_windows):

    # ========================================================
    # 1. Consensus
    # ========================================================

    spread = x.max() - x.min()

    if spread < tolerance_consensus:

        return ("consensus",stable_windows,previous_number_clusters, previous_centers,None)


    # ========================================================
    # 2. Only check clusters every "window" steps
    # ========================================================

    if t % window != 0:

        return ("continue",stable_windows,previous_number_clusters,previous_centers, None)


    # ========================================================
    # 3. Find opinion clusters
    # ========================================================

    clusters = find_clusters(x, tolerance=cluster_tolerance)

    number_clusters = len(clusters)


    # ========================================================
    # 4. Calculate cluster centers
    # ========================================================

    centers = np.sort(np.array([ np.mean(cluster)for cluster in clusters]))


    # ========================================================
    # 5. Compare with previous window
    # ========================================================

    if ( previous_number_clusters == number_clusters and number_clusters > 0 ):

        center_change = np.max(np.abs(centers - previous_centers))

        if center_change < tolerance_stationary:

            stable_windows += 1

        else:

            stable_windows = 0

    else:

        stable_windows = 0


    # ========================================================
    # 6. Stationary multi-cluster state
    # ========================================================

    if stable_windows >= required_stable_windows:

        return ("stationary",stable_windows,number_clusters,centers,clusters )


    # ========================================================
    # 7. Continue
    # ========================================================

    return ("continue",  stable_windows,  number_clusters, centers, clusters )








def check_convergence_network_HK(x_old,x_new,t,A,tolerance_consensus,

                          tolerance_stationary,cluster_tolerance,previous_number_clusters,
                          previous_centers,stable_windows,required_stable_windows):

    # ========================================================
    # 1. Check consensus
    # ========================================================

    spread = x_new.max() - x_new.min()

    if spread < tolerance_consensus:

        return ("consensus",stable_windows,len(previous_centers) if previous_centers is not None else 0,previous_centers)


    


    # --------------------------------------------------------
    # Find clusters
    # --------------------------------------------------------

    clusters = find_clusters_network(x_new,A,cluster_tolerance)

    number_clusters = len(clusters)


    # --------------------------------------------------------
    # Calculate cluster centers
    # --------------------------------------------------------

    centers = np.array([np.mean(x_new[cluster])for cluster in clusters])
    #centers = np.sort(np.array([ np.mean(x_new[cluster]) for cluster in clusters]))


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





def check_convergence_network_DW(x,t,A,tolerance_consensus,
                                 tolerance_stationary,window,cluster_tolerance,previous_number_clusters,
                                 previous_centers,stable_windows,required_stable_windows):

    # ========================================================
    # 1. Check consensus
    # ========================================================

    spread = x.max() - x.min()

    if spread < tolerance_consensus:

        return ("consensus",stable_windows,previous_number_clusters,previous_centers,None)


    # ========================================================
    # 2. Only check cluster structure every window
    # ========================================================

    if t % window != 0:

        return ("continue",stable_windows,previous_number_clusters,previous_centers,None)


    # ========================================================
    # 3. Find network-opinion clusters
    # ========================================================

    clusters = find_clusters_network(x,A,cluster_tolerance)

    number_clusters = len(clusters)


    # ========================================================
    # 4. Calculate cluster centers
    # ========================================================

    centers = np.sort(np.array([np.mean(x[cluster]) for cluster in clusters ]))


    # ========================================================
    # 5. Compare with previous window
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


    # ========================================================
    # 6. Stationary state
    # ========================================================

    if stable_windows >= required_stable_windows:

        return ("stationary",stable_windows, number_clusters,centers,clusters)


    # ========================================================
    # 7. Continue
    # ========================================================

    return ("continue",stable_windows,number_clusters,centers,clusters)