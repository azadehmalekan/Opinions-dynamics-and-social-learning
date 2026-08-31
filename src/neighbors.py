#!/usr/bin/env python
# coding: utf-8

# In[ ]:




import numpy as np
from numba import njit


def build_cell_list(x, epsilon):

    N_cells = int(np.ceil(1.0 / epsilon))

    cells = [[] for _ in range(N_cells)]

    for i in range(len(x)):

        cell = int(x[i] / epsilon)

        # Keep cell index inside [0, N_cells-1]
        cell = min(cell, N_cells - 1)

        cells[cell].append(i)

    return cells, N_cells


def get_neighbor_cells(cell, N_cells):

    neighbor_cells = []

    # Current cell + one cell on each side
    for dc in [-1, 0, 1]:

        n = cell + dc

        # Non-periodic opinion space [0,1]
        if 0 <= n < N_cells:
            neighbor_cells.append(n)

    return neighbor_cells


def get_neighbors_cell(x, epsilon):

    cells, N_cells = build_cell_list(x, epsilon)

    neighbors = []

    for c in range(N_cells):
        
        # Search current cell and adjacent cells
        near_cells = get_neighbor_cells(c, N_cells)

        for i in cells[c]:


            for n in near_cells:

                for j in cells[n]:

                    # Avoid self-interaction
                    if i == j:
                        continue

                    # Avoid counting (i,j) and (j,i)
                    if i >= j:
                        continue

                    # Opinion difference
                    difference = np.abs(x[i] - x[j])

                    # Confidence bound
                    if difference < epsilon:

                        neighbors.append((i,j))

    return neighbors

def get_neighbors_HK(x, epsilon):

    cells, N_cells = build_cell_list(x, epsilon)

    x_new = np.empty(len(x))

    for c in range(N_cells):

        near_cells = get_neighbor_cells(c, N_cells)

        for i in cells[c]:

            opinion_sum = 0.0
            count = 0

            for n in near_cells:

                for j in cells[n]:

                    if abs(x[i] - x[j]) <= epsilon:

                        opinion_sum += x[j]
                        count += 1

            x_new[i] = opinion_sum / count

    return x_new




@njit
def build_cell_list_numba(x, epsilon):

    N = len(x)

    N_cells = int(np.ceil(1.0 / epsilon))

    head = np.full(N_cells, -1, dtype=np.int64)
    next_agent = np.full(N, -1, dtype=np.int64)

    for i in range(N):

        cell = int(x[i] / epsilon)

        if cell >= N_cells:
            cell = N_cells - 1

        next_agent[i] = head[cell]
        head[cell] = i

    return head, next_agent, N_cells


@njit
def hk_update_cell_numba(x, epsilon):

    N = len(x)

    head, next_agent, N_cells = build_cell_list_numba(
        x, epsilon
    )

    x_new = np.empty(N)

    for c in range(N_cells):

        c_start = max(0, c - 1)
        c_end = min(N_cells, c + 2)

        # all agents in cell c
        i = head[c]

        while i != -1:

            opinion_sum = 0.0
            count = 0

            # considering near cells   
            for cc in range(c_start, c_end):

                j = head[cc]

                while j != -1:

                    # confidence condition
                    if abs(x[i] - x[j]) <= epsilon:

                        opinion_sum += x[j]
                        count += 1

                    j = next_agent[j]

            # synchronous HK update
            x_new[i] = opinion_sum / count

            i = next_agent[i]

    return x_new