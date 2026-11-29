# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 11:24:42 2026

@author: getsh
"""

import numpy as np 
from scipy.special import sph_harm_y
import matplotlib.pyplot as plt 


class harmonic: 
    
    def __init__(self, random_state=1):
        
        self.random_state = random_state
        
    def function(self, l, m, Nsample=1000): 
        
        #setting the seed
        rng = np.random.RandomState(self.random_state)
        
        #generating the spherical coordinates 
        self.theta = np.acos(rng.uniform(-1, 1, Nsample))
        self.phi = 2*np.pi*rng.uniform(0, 1, Nsample)
        
        #defining returning variables
        X_coord = np.array([self.theta, self.phi]).T
        Y_lm = sph_harm_y(l, m, self.theta, self.phi) 
        
        #abiding to the convention we used on our interactive harmonic function analysis
        if m >= 0: 
            Y_lm = Y_lm.real
        else: 
            Y_lm = Y_lm.imag
        
        #labeling the data 
        self.y = Y_lm
        Y_lm = np.where(Y_lm >= 0, 1, 0)
        
        self.label = Y_lm
        self.X_coord = X_coord
        
        return X_coord, Y_lm 
    
    def functions(self, l, m, Nsample=1000, a_lm = "default 1"): 
        
        num_states = 2*l + 1
        if a_lm == "default 1": 
            a_lm = np.ones(num_states)/np.sqrt(num_states) 
            
        elif len(a_lm) != (2*l + 1): 
           raise ValueError("The dimension of a_lm must be equal to the dimension of") 
        
        #normalizing the ampliude 
        a_lm = a_lm/np.linalg.norm(a_lm)
        
        #preparing dimensionally consistent tensor of harmonic function
        y_lm = np.zeros(shape=(num_states, Nsample))
        
        
        # calling the function for each m
        for idx, num in enumerate(m): 
            
            self.function(l, num, Nsample) 
            y_lm[idx, :] = a_lm[idx]*self.y
        
        # supper-posing the states and deciding the labels
        Y_lm = np.sum(y_lm, axis=0)
        Y_lm = np.where(Y_lm >= 0, 1, 0)
        X_coord = np.array([self.theta, self.phi]).T 
        
        self.label = Y_lm
        self.X_coord = X_coord
        
        
        return X_coord, Y_lm  
    
    def visualize(self, projection="2d"): 
        data_visualize(self.X_coord, self.label, projection=projection)
    
    
            
        
    
def data_visualize(X,y, projection="2d"):
    
    
    fig = plt.figure(figsize=(6,5))
    
    cl = np.unique(y)
    
    if projection=="2d":
       
        ax = fig.add_subplot(111)
        ax.scatter(
            X[y==cl[0], 0],
            X[y==cl[0], 1],
            marker="o",
            alpha=0.8,
            label="class 0"
        )
    
        ax.scatter(
            X[y==cl[1], 0],
            X[y==cl[1], 1],
            marker=",",
            alpha=0.8,
            label="class 1"
        )
        
        ax.set_xlabel(f"$X_{1}$")
        ax.set_ylabel(f"$X_{2}$")
        
        ax.grid()
        ax.legend()
        plt.tight_layout()
        
    elif projection == "3d": 
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter3D(
            np.sin(X[y==cl[0], 0])*np.cos(X[y==cl[0], 1]),
            np.sin(X[y==cl[0], 0])*np.sin(X[y==cl[0], 1]),
            np.cos(X[y==cl[0], 0]),
            marker="o",
            alpha=0.6,
            label="class 0"
        ) 
        ax.scatter3D(
            np.sin(X[y==cl[1], 0])*np.cos(X[y==cl[1], 1]),
            np.sin(X[y==cl[1], 0])*np.sin(X[y==cl[1], 1]),
            np.cos(X[y==cl[1], 0]),
            marker=",",
            alpha=0.6,
            label="class 1"
        ) 
        ax.set_xlabel(f"$X_{1}$")
        ax.set_ylabel(f"$X_{2}$")
        
        ax.grid()
        ax.legend()
        plt.tight_layout() 
    else: 
        raise ValueError("The value of array must be either of '2d' or '3d'")
        
    





