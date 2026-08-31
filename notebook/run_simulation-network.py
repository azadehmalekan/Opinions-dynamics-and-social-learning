#!/usr/bin/env python
# coding: utf-8

# In[11]:


import numpy as np 
from src.find_clusters_final_state import check_convergence,check_convergence_network_DW,check_convergence_network_HK,find_clusters_network
from src.simulation import Deffuant_Weisbuch, Hegselmann_Krause_numba,Degroot
from src.simulation import Deffuant_Weisbuch_network,Hegselmann_Krause_network,weight_matrix
from src.networks import Erdos_Renyi,Barabasi_Albert_preferential_attachment,Watts_Strogatz
import time


# In[12]:


N = 1000
mu = 0.01
mu_dg = 0.01
epsilon = 0.1
T = 60_000_000

p = 0.3
K = 4
N_init = 5
edge_add = 2

tolerance_consensus = 1e-3
tolerance_stationary=1e-6
cluster_tolerance = 1e-3

required_stable_windows = 20



x = np.random.rand(N)



#A , degree = Erdos_Renyi(N,p)
#A,degree = Barabasi_Albert_preferential_attachment(N_init,edge_add,N)
A,degree = Watts_Strogatz(N,K,p )
#print(A)
#print(degree)
W = weight_matrix(A,mu_dg)

#print(W.sum(axis = 1))

save_step = N

N_save = T // save_step + 1



M_HK = np.zeros(int(T/1000))
M_DG = np.zeros(int(T/100))
M_DW = np.zeros(N_save)


X_DW = np.zeros((N, N_save))
X_HK = np.zeros((N, int(T/1000)))
X_DG = np.zeros((N, int(T/100)))






save_index = 0

x_dw = x.copy()
x_hk = x.copy()
x_dg = x.copy()



X_DW[:, 0] = x
X_HK[:, 0] = x
X_DG[:, 0] = x


M_HK[0] = x.mean()
M_DG[0] = x.mean()
M_DW[save_index] = x.mean()


# In[13]:


clusters = find_clusters_network(x, A, cluster_tolerance)

#for i in  range(N):
    #print(i,x[i],A[i,:])

print("Number of clusters:", len(clusters))
#for i, cluster in enumerate(clusters):

    #print("Cluster", i + 1,"size =", len(cluster),"nodes =", cluster )


# In[14]:


convergence_time = None
convergence_status = "no convergence"


start  = time.time()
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

print(time.time()-start)


# In[15]:


clusters = find_clusters_network(x_dg, A, cluster_tolerance)

print("Number of clusters:", len(clusters))


# In[16]:


print("DG:",X_DG.shape)
X_DG = X_DG[:, :T_stop_DG + 1]
M_DG = M_DG[:T_stop_DG + 1]
print("DG:",X_DG.shape)


# In[ ]:


Frame = 500
new = (T_stop_DG + 1)//Frame+1
# saved frames + final state
X_DG_final = np.zeros((N, new))
print("DW:",X_DG_final.shape)
# Copy the saved frames
X_DG_final = X_DG[:, ::Frame]

# Add the actual final state
X_DG_final[:, new-1] = X_DG[:,-1]

print("X_DG_final shape:", X_DG_final.shape)


# In[19]:




start = time.time()
clusters = find_clusters_network(x, A, cluster_tolerance)
#print("Number of clusters:", len(clusters))

centers = np.array([np.mean(x[cluster])for cluster in clusters])
#print(centers)



previous_number_clusters = len(clusters)
previous_centers = centers
stable_windows = 0

convergence_time = None
convergence_status = "no convergence"
T_stop_HK = T




for t in range(1, T):
    
   
    x_old = x_hk.copy()
   

    x_hk, Mean = Hegselmann_Krause_network(x_hk,A, epsilon)

    

    X_HK[:, t] = x_hk
    M_HK[t] = Mean
    
    


    (status,previous_stable_windows,number_clusters,centers) = check_convergence_network_HK(x_old,x_hk,t,A,tolerance_consensus,tolerance_stationary,cluster_tolerance,previous_number_clusters,previous_centers,stable_windows,required_stable_windows)

    stable_windows = previous_stable_windows

    previous_number_clusters = number_clusters

    if centers is not None:
        previous_centers = centers.copy()


    # ========================================================
    # Stop conditions
    # ========================================================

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

        print("Number of clusters:",number_clusters)

        print("Cluster centers:", centers)

        break


# ============================================================
# No convergence
# ============================================================

if convergence_time is None:

    print("No convergence within T =", T)


print("Status:", convergence_status)
print("T_stop_HK:", T_stop_HK)
print("stable_windows:",stable_windows)
print(time.time() - start )


# In[20]:


print("HK:",X_HK.shape)
X_HK = X_HK[:, :T_stop_HK + 1]
M_HK = M_HK[:T_stop_HK + 1]
print("HK:",X_HK.shape)


# In[ ]:


# ============================================================
# Parameters
# ============================================================
window = N

save_index = 0


# ============================================================
# Initial cluster information
# ============================================================

clusters = find_clusters_network(x,A,cluster_tolerance)

previous_number_clusters = len(clusters)

previous_centers = np.sort(np.array([np.mean(x[cluster])for cluster in clusters]))

stable_windows = 0


# ============================================================
# Convergence information
# ============================================================

convergence_time = None
convergence_status = "no convergence"

T_stop_DW = T


# ============================================================
# Initial opinion
# ============================================================

x_dw = x.copy()

start = time.time()
# ============================================================
# Networked DW simulation
# ============================================================
for t in range(1, T):

    # --------------------------------------------------------
    # One DW interaction
    # --------------------------------------------------------

    x_dw, Mean = Deffuant_Weisbuch_network(x_dw,A,epsilon,mu)


    # ========================================================
    # Check convergence
    # ========================================================

    (status,stable_windows_new,number_clusters,centers,clusters) = check_convergence_network_DW(x_dw,t,A,tolerance_consensus,tolerance_stationary,window,cluster_tolerance,previous_number_clusters,previous_centers,stable_windows,required_stable_windows)


    # ========================================================
    # At each window: save + update cluster information
    # ========================================================

    if t % window == 0:

        # Save
        save_index += 1

        X_DW[:, save_index] = x_dw
        M_DW[save_index] = Mean


        # Update convergence information
        stable_windows = stable_windows_new

        previous_number_clusters = number_clusters

        if centers is not None:

            previous_centers = centers.copy()


    # ========================================================
    # Consensus
    # ========================================================

    if status == "consensus":

        convergence_time = t
        convergence_status = "consensus"
        T_stop_DW = t
        

        # Save final state if this is not a window
        if t % window != 0:

            save_index += 1

            X_DW[:, save_index] = x_dw
            M_DW[save_index] = Mean

        print("Consensus time:", t)

        break


    # ========================================================
    # Stationary
    # ========================================================

    elif status == "stationary":

        convergence_time = t
        convergence_status = "stationary"
        T_stop_DW = t
        

        print("Stationary time:", t)
        print("Number of clusters:", number_clusters)
        print("Cluster centers:", centers)

        break


# ============================================================
# No convergence
# ============================================================

if convergence_time is None:

    print("No convergence within T =", T)


# ============================================================
# Final information
# ============================================================

print("Status:", convergence_status)
print("T_stop_DW:", T_stop_DW)

print("Number of saved states:", save_index + 1)
print(time.time()-start)


# In[14]:


print(X_DW.shape)
X_DW = X_DW[:, :save_index+1]
M_DW = M_DW[:save_index+1]
print(X_DW.shape)
Frame = 100
new = (save_index + 1)//Frame+1
# saved frames + final state
X_DW_final = np.zeros((N, new))
print("DW:",X_DW_final.shape)
# Copy the saved frames
X_DW_final = X_DW[:, ::Frame]

# Add the actual final state
X_DW_final[:, new-1] = X_DW[:,-1]

print("X_DW_final shape:", X_DW_final.shape)


# In[15]:


save_hist_plot(X_DW,save_index, 30,filename="hist_opinions_Deffuant_Weisbuch.png")
save_opinion_plot(X_DW,save_index , filename="final_opinions_Deffuant_Weisbuch.png")
save_mean_opinion_plot(M_DW,save_index , filename="mean_opinions_Deffuant_Weisbuch.png")


# In[16]:


save_run(X_DG, "X_DG")
save_run(A, "A")
save_run(W, "W")
save_run(X_HK, "X_HK")
save_run(X_DW,"X_DW")
save_run(x, "x")


# In[10]:


get_ipython().system('jupyter nbconvert --to script run_simulation-network.ipynb')


# In[ ]:




