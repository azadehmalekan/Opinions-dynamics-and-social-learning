#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np 


# In[108]:


def  Erdos_Renyi(N,p):
    
    E_R = np.zeros((N,N))
    for i in range(N):
        for j in range(i+1,N):
            r = np.random.rand()
            if (r < p):
                E_R [i, j]  = 1
                E_R [j, i] = 1
                    
        
    degree = E_R.sum(axis = 1)               
        
    return E_R , degree
    


# In[109]:




def Barabasi_Albert_preferential_attachment(N_init,n,N_final):
    
    
    # --------------------------------
    # Create adjacency matrix
    # --------------------------------
    
    B_A = np.zeros((N_final,N_final))
  
  
    # --------------------------------
    # Initial ring network
    # --------------------------------
    for i in range(N_init):
        B_A[i,((i+1)%N_init)] = 1
        B_A[((i+1)%N_init,i)] = 1
      
    # --------------------------------
    # Initial degree
    # --------------------------------   
   
    degree = B_A.sum(axis = 1)
    # --------------------------------
    # Add new nodes
    # --------------------------------
    
    for new_node in range(N_init, N_final):
        #print("new_node:",new_node+1)
        # Probability of choosing each existing node
        probability = (degree[:new_node] / degree[:new_node].sum())
        
        #print("degree:",degree)
    
        # Choose n different nodes
        targets = np.random.choice( new_node,size=n,replace=False,p=probability)
        #print("target:",targets)
        
        for target in targets:
            # Add edges
            for target in targets:
                B_A[new_node, target] = 1
                B_A[target, new_node] = 1
        # Update degree
        degree = B_A.sum(axis=1)    
        
    
          
    return B_A,degree


    



# In[113]:


def Watts_Strogatz(N , K ,p):
    
    S_W = np.zeros((N,N), dtype=int)
  
    for i in range(N):
       
        for j in range(int(K/2)-1):
          
            right = int((i+j+1)%N);
            left = int((i-j-1+N)%N);
        
            
            S_W[i , right] = 1
            S_W[right , i] = 1
            S_W[i , left] = 1
            S_W[left , i] = 1
        
    for i in range(N):

        # Only consider the K/2 neighbors
        # on the right side
        for j in range(int(K/2)-1):

            old_node = int((i+j+1)%N);

            # Decide whether to rewire
            if np.random.rand() < p:

                # Find a new node
                possible_nodes = np.where(S_W[i] == 0)[0]

                # Remove self
                possible_nodes = possible_nodes[
                    possible_nodes != i
                ]

                # Random new node
                new_node = np.random.choice(possible_nodes)

                # Remove old edge
                S_W[i, old_node] = 0
                S_W[old_node, i] = 0

                # Add new edge
                S_W[i, new_node] = 1
                S_W[new_node, i] = 1


    # --------------------------------
    # Degree
    # --------------------------------

    degree = S_W.sum(axis=1)

    
    
    return S_W,degree



