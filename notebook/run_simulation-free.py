#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np 

from src.find_clusters_final_state import check_convergence,check_convergence_DW,find_clusters
from src.simulation import Deffuant_Weisbuch, Hegselmann_Krause_numba,Degroot
from src.simulation import weight_matrix_DG,weight_matrix

import time


# In[2]:


N = 1000
mu = 0.01
mu_dg = 0.01
epsilon = 0.1
T = 60_000_000

p = 0.3

tolerance_consensus = 1e-3
tolerance_stationary=1e-6
cluster_tolerance = 1e-3

required_stable_windows = 20




x = np.random.rand(N)


W = weight_matrix_DG(N, mu_dg)  # weight matrix for DG model without any network 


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


# In[3]:


clusters = find_clusters(x, cluster_tolerance)

print("Number of clusters:", len(clusters))

#for i, cluster in enumerate(clusters):

    #print(i + 1,"size =", len(cluster),"opinion =", np.mean(cluster))


# In[4]:


convergence_time = None
convergence_status = "no convergence"


start  = time.time()
for t in range(1, T): 

    x_old = x_dg.copy()

    x_dg, Mean =  Degroot(x_dg,W)
    X_DG[:, t] = x_dg
    M_DG[t] = Mean

    status = check_convergence(x_old,x_dg,tolerance_consensus,tolerance_stationary)

   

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


# In[5]:


clusters = find_clusters(x_dg,  cluster_tolerance)

print("Number of clusters:", len(clusters))


# In[6]:


print("DG:",X_DG.shape)
X_DG = X_DG[:, :T_stop_DG + 1]
M_DG = M_DG[:T_stop_DG + 1]
print("DG:",X_DG.shape)


# In[7]:


Frame = 10
new = (T_stop_DG + 1)//Frame+1
# saved frames + final state
X_DG_final = np.zeros((N, new))
print("DG:",X_DG_final.shape)
# Copy the saved frames
X_DG_final = X_DG[:, ::Frame]

# Add the actual final state
X_DG_final[:, new-1] = X_DG[:,-1]

print("X_DG_final shape:", X_DG_final.shape)


# In[8]:


convergence_time = None
convergence_status = "no convergence"

for t in range(1, T):
    
   
    x_old = x_hk.copy()

    x_hk, Mean = Hegselmann_Krause_numba(x_hk, epsilon)
    

    X_HK[:, t] = x_hk
    M_HK[t] = Mean
    
    
    status = check_convergence(x_old,x_hk,tolerance_consensus,tolerance_stationary)
    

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
        break

# If neither condition was reached
if convergence_time is None:

    print("No convergence within T =", T)


print("Status:", convergence_status)




print(time.time() - start )


# In[9]:


print("HK:",X_HK.shape)
X_HK = X_HK[:, :T_stop_HK + 1]
M_HK = M_HK[:T_stop_HK + 1]
print("HK:",X_HK.shape)


# In[10]:


# ============================================================
# Parameters
# ============================================================
window = N

save_index = 0



# ============================================================
# Initial cluster information
# ============================================================

clusters = find_clusters(x,cluster_tolerance)

previous_number_clusters = len(clusters)

previous_centers = np.sort(np.array([np.mean(cluster)for cluster in clusters]))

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

    x_dw, Mean = Deffuant_Weisbuch(x_dw,epsilon=epsilon,mu=mu)
  

   




    # ========================================================
    # Check convergence
    # ========================================================

    (status,stable_windows_new,number_clusters,centers,clusters) =  check_convergence_DW(x_dw,t,tolerance_consensus,tolerance_stationary,window,cluster_tolerance
                                 ,previous_number_clusters,previous_centers,stable_windows,required_stable_windows)
    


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


# In[11]:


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


# In[13]:


get_ipython().system('jupyter nbconvert --to script run_simulation-freeipynb')


# In[ ]:




