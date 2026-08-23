#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src.simulation import Deffuant_Weisbuch, Hegselmann_Krause_numba,Degroot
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
T_DW = 2_000_000
T_HK = 1_00
T_DG= 1_000
p = 0.3
K = 10
N_init = 5
edge_add = 3


x = np.random.rand(N)


W = weight_matrix_DG(N, mu_dg)  # weight matrix for DG model without any network 
#A , degree = Erdos_Renyi(N,p)
#A,degree = Barabasi_Albert_preferential_attachment(N_init,edge_add,3,N)
#A,degree = Watts_Strogatz(N,K,p )
#W = weight_matrix(A,mu_dg)

#print(W.sum(axis = 1))



M_DW = np.zeros(T_DW)
M_HK = np.zeros(T_HK)
M_DG = np.zeros(T_DG)


X_DW = np.zeros((N, T_DW))
X_HK = np.zeros((N, T_HK))
X_DG = np.zeros((N, T_DG))

x_dw = x.copy()
x_hk = x.copy()
x_dg = x.copy()

X_DW[:, 0] = x
X_HK[:, 0] = x
X_DG[:, 0] = x

M_DW[0] = x.mean()
M_HK[0] = x.mean()
M_DG[0] = x.mean()


# In[3]:


print("")


# In[4]:


start = time.time()
for t in range (1,T_HK):
 
   
    x_hk , Mean = Hegselmann_Krause_numba(x_hk, epsilon=epsilon)
    #x_hk , Mean = Hegselmann_Krause_network(x_hk,A, epsilon=epsilon)
    X_HK[:, t] = x_hk
    M_HK[t] = Mean
print("Execution time:",time.time()- start)
start = time.time()
for t in range (1,T_DG):
    x_dg , Mean = Degroot(x_dg, W)
    X_DG[:, t] = x_dg
    M_DG[t] = Mean
print("Execution time:",time.time()- start)
start = time.time()
for t in range (1,T_DW ):
    #print(t);
    x_dw , Mean = Deffuant_Weisbuch( x_dw, epsilon=epsilon, mu=mu)
    #x_dw , Mean = Deffuant_Weisbuch_network( x_dw,A, epsilon=epsilon, mu=mu)
    X_DW[:, t] = x_dw
    M_DW[t] = Mean

print("Execution time:",time.time()- start)


# In[8]:


clusters = find_clusters(X_DG[:, -1], tolerance=1e-3)

print("Number of clusters:", len(clusters))

for i, cluster in enumerate(clusters):

    print(i + 1,"size =", len(cluster),"opinion =", np.mean(cluster))


# In[6]:


save_hist_plot(X_HK, 30,filename="hist_opinions_Hegselmann_Krause.png")
save_hist_plot(X_DW, 30,filename="hist_opinions_Deffuant_Weisbuch.png")
save_hist_plot(X_DG, 30,filename="hist_opinions_Degroot.png")
save_opinion_plot(X_HK, filename="final_opinions_Hegselmann_Krause.png")
save_opinion_plot(X_DW, filename="final_opinions_Deffuant_Weisbuch.png")
save_opinion_plot(X_DG, filename="final_opinions_Degroot.png")
save_mean_opinion_plot(M_HK, filename="mean_opinions_Hegselmann_Krause.png")
save_mean_opinion_plot(M_DW, filename="mean_opinions_Deffuant_Weisbuch.png")
save_mean_opinion_plot(M_DG, filename="mean_opinions_Degroot.png")


# In[9]:


create_save_video( X_HK,
    filename="Hegselmann_Krause.mp4",
    step=1,
    fps=1)
create_save_video( X_DW,
    filename="Deffuant_Weisbuch.mp4",
    step=20000,
    fps=1)
create_save_video( X_DG,
    filename="Degroot.mp4",
    step=1,
    fps=1)


# In[10]:


save_run(X_DW)
save_run(X_HK)
save_run(X_DG)
save_run(A)
save_run(W)





# In[7]:


load_runs()





