#!/usr/bin/env python
# coding: utf-8

# In[5]:


import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src.simulation import Deffuant_Weisbuch, Hegselmann_Krause_numba,Degroot,Weight_matrix
from src.io import save_run,load_runs
from IPython.display import HTML
from matplotlib.animation import FuncAnimation, FFMpegWriter
import time
from src.make_save_video import create_save_video,save_opinion_plot,save_mean_opinion_plot


# In[6]:


N = 1000
mu = 0.01
mu_dg = 0.01
epsilon = 0.1
T_DW = 2_000_000
T_HK = 1_00
T_DG= 1_000

x = np.random.rand(N)
W = Weight_matrix(N,mu_dg)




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





# In[7]:


start = time.time()
for t in range (1,T_HK):
 
    x_hk , Mean = Hegselmann_Krause_numba(x_hk, epsilon=epsilon)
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
    X_DW[:, t] = x_dw
    M_DW[t] = Mean

print("Execution time:",time.time()- start)


# In[9]:


save_opinion_plot(X_HK, filename="final_opinions_Hegselmann_Krause.png")
save_opinion_plot(X_DW, filename="final_opinions_Deffuant_Weisbuch.png")
save_opinion_plot(X_DG, filename="final_opinions_Degroot.png")
save_mean_opinion_plot(M_HK, filename="mean_opinions_Hegselmann_Krause.png")
save_mean_opinion_plot(M_DW, filename="mean_opinions_Deffuant_Weisbuch.png")
save_mean_opinion_plot(M_DG, filename="mean_opinions_Degroot.png")


# In[16]:


create_save_video( X_HK,
    filename="Hegselmann_Krause.mp4",
    step=1,
    fps=1)


# In[17]:


create_save_video( X_DW,
    filename="Deffuant_Weisbuch.mp4",
    step=20000,
    fps=1)


# In[18]:


create_save_video( X_DG,
    filename="Degroot.mp4",
    step=1,
    fps=1)


# In[79]:


save_run(X_DW)
save_run(X_HK)
save_run(X_DG)


# In[ ]:





# In[ ]:





# In[12]:


X_DG[:,1000]


# In[7]:


load_runs()


# In[7]:


get_ipython().system('jupyter nbconvert --to script run_simulation.ipynb')

