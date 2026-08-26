#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src.simulation import Deffuant_Weisbuch, Hegselmann_Krause_numba,Degroot,check_convergence,check_convergence_DW
from src.simulation import weight_matrix_DG,weight_matrix, Deffuant_Weisbuch_network,Hegselmann_Krause_network,find_clusters
from src.networks import Erdos_Renyi,Barabasi_Albert_preferential_attachment,Watts_Strogatz
from src.io import save_run,load_runs
from IPython.display import HTML
from matplotlib.animation import FuncAnimation, FFMpegWriter
import time
from src.make_save_video import create_save_video,save_opinion_plot,save_mean_opinion_plot,save_hist_plot


# In[2]:


N = 1000
mu = 0.01
mu_dg = 0.01
epsilon = 0.1
T = 5_000_000
T0 = 1000
p = 0.3
K = 10
N_init = 5
edge_add = 3

tolerance_consensus = 1e-3
tolerance_stationary=1e-6

x = np.random.rand(N)


W = weight_matrix_DG(N, mu_dg)  # weight matrix for DG model without any network 
#A , degree = Erdos_Renyi(N,p)
#A,degree = Barabasi_Albert_preferential_attachment(N_init,edge_add,3,N)
#A,degree = Watts_Strogatz(N,K,p )
#W = weight_matrix(A,mu_dg)

#print(W.sum(axis = 1))



M_DW = np.zeros(T)
M_HK = np.zeros(T0)
M_DG = np.zeros(T0)


X_DW = np.zeros((N, T))
X_HK = np.zeros((N, T0))
X_DG = np.zeros((N, T0))

x_dw = x.copy()
x_hk = x.copy()
x_dg = x.copy()
x_dw_old = x.copy()


X_DW[:, 0] = x
X_HK[:, 0] = x
X_DG[:, 0] = x

M_DW[0] = x.mean()
M_HK[0] = x.mean()
M_DG[0] = x.mean()


# In[12]:


convergence_time = None
convergence_status = "no convergence"

for t in range(1, T): 

    x_old = x_dg.copy()

    x_dg, Mean =  Degroot(x_dg,W)

    status = check_convergence(x_old,x_dg,tolerance_consensus,tolerance_stationary)

    X_DG[:, t] = x_dg
    M_DG[t] = Mean

    if status == "consensus":
        convergence_time = t
        convergence_status = "consensus"
        T_stop_DG = t
        print("Consensus time:", t)
        break
    elif status == "stationary":
        convergence_time = t
        convergence_status = "stationary"
        T_stop_DG = t
        print("Stationary time:", t)
        break

# If neither condition was reached
if convergence_time is None:

    print("No convergence within T =", T)


print("Status:", convergence_status)


# In[5]:


save_hist_plot(X_DG, T_stop_DG,30,filename="hist_opinions_Degroot.png")
save_opinion_plot(X_DG, T_stop_DG,filename="final_opinions_Degroot.png")
save_mean_opinion_plot(M_DG,T_stop_DG, filename="mean_opinions_Degroot.png")
create_save_video( X_DG,T_stop_DG,filename="Degroot.mp4",step=1,fps=1)


# In[6]:


convergence_time = None
convergence_status = "no convergence"

for t in range(1, T):

    x_old = x_hk.copy()

    x_hk, Mean = Hegselmann_Krause_numba(x_hk, epsilon)
    #x_hk , Mean = Hegselmann_Krause_network(x_hk,A, epsilon=epsilon)

    status = check_convergence(x_old,x_hk,tolerance_consensus,tolerance_stationary)

    X_HK[:, t] = x_hk
    M_HK[t] = Mean

    if status == "consensus":
        convergence_time = t
        convergence_status = "consensus"
        T_stop_HK = t
        print("Consensus time:", t)
        break

    elif status == "stationary":
        convergence_time = t
        convergence_status = "stationary"
        T_stop_HK = t
        print("Stationary time:", t)
        break

# If neither condition was reached
if convergence_time is None:

    print("No convergence within T =", T)


print("Status:", convergence_status)


# In[7]:


save_hist_plot(X_HK,T_stop_HK, 30,filename="hist_opinions_Hegselmann_Krause.png")
save_opinion_plot(X_HK,T_stop_HK, filename="final_opinions_Hegselmann_Krause.png")
save_mean_opinion_plot(M_HK,T_stop_HK, filename="mean_opinions_Hegselmann_Krause.png")
create_save_video( X_HK,T_stop_HK,filename="Hegselmann_Krause.mp4",step=1, fps=1)


# In[3]:


tolerance_consensus = 1e-3
tolerance_stationary = 1e-5

cluster_tolerance = 1e-3

window = 1000
required_stable_windows = 10

previous_number_clusters = None
previous_centers = None
stable_windows = 0

convergence_time = None
convergence_status = "no convergence"
T_stop_DW = T


for t in range(1, T):

    x_old = x_dw.copy()

    x_dw, Mean = Deffuant_Weisbuch(x_dw,epsilon=epsilon,mu=mu)
    #x_dw , Mean = Deffuant_Weisbuch_network( x_dw,A, epsilon=epsilon, mu=mu)

    X_DW[:, t] = x_dw
    M_DW[t] = Mean


    (status,stable_windows,number_clusters,centers) = check_convergence_DW(x_old,x_dw,t,tolerance_consensus,tolerance_stationary,window,cluster_tolerance,previous_number_clusters,previous_centers,stable_windows,required_stable_windows)


    # Update information only at window checks
    if t % window == 0:

        previous_number_clusters = number_clusters
        previous_centers = centers.copy()


    # ========================================================
    # Stop conditions
    # ========================================================

    if status == "consensus":

        convergence_time = t
        convergence_status = "consensus"
        T_stop_DW = t

        print("Consensus time:", t)

        break


    elif status == "stationary":

        convergence_time = t
        convergence_status = "stationary"
        T_stop_DW = t

        print("Stationary time:", t)

        print(
            "Number of clusters:",
            number_clusters
        )

        print(
            "Cluster centers:",
            centers
        )

        break


# ============================================================
# No convergence
# ============================================================

if convergence_time is None:

    print("No convergence within T =", T)


print("Status:", convergence_status)
print("T_stop_DW:", T_stop_DW)


# In[9]:


#save_hist_plot(X_DW,T_stop_DW, 30,filename="hist_opinions_Deffuant_Weisbuch.png")
save_opinion_plot(X_DW,T_stop_DW, filename="final_opinions_Deffuant_Weisbuch.png")
save_mean_opinion_plot(M_DW,T_stop_DW, filename="mean_opinions_Deffuant_Weisbuch.png")
create_save_video( X_DW,T_stop_DW,filename="Deffuant_Weisbuch.mp4",step=20000,fps=1)


# In[9]:


start = time.time()
for t in range (1,T ):
    #print(t);
    x_dw , Mean = Deffuant_Weisbuch( x_dw_old, epsilon=epsilon, mu=mu)
    #x_dw , Mean = Deffuant_Weisbuch_network( x_dw,A, epsilon=epsilon, mu=mu)
    X_DW[:, t] = x_dw
    M_DW[t] = Mean

print("Execution time:",time.time()- start)


# In[12]:


#save_hist_plot(X_DW,T, 30,filename="hist_opinions_Deffuant_Weisbuch.png")
save_opinion_plot(X_DW,T, filename="final_opinions_Deffuant_Weisbuch.png")
save_mean_opinion_plot(M_DW,T, filename="mean_opinions_Deffuant_Weisbuch.png")
create_save_video( X_DW,T,filename="Deffuant_Weisbuch.mp4",step=20000,fps=1)


# In[13]:


clusters = find_clusters(X_DW[:, T_stop_DW], tolerance=1e-3)

print("Number of clusters:", len(clusters))

for i, cluster in enumerate(clusters):

    print(i + 1,"size =", len(cluster),"opinion =", np.mean(cluster))


# In[10]:


save_run(X_DW)
save_run(X_HK)
save_run(X_DG)
save_run(A)
save_run(W)


# In[11]:


save_run(W)


# In[7]:


load_runs()


# In[10]:


get_ipython().system('jupyter nbconvert --to script run_simulation.ipynb')


# In[ ]:




