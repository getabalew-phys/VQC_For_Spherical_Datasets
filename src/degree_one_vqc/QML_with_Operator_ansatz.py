# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 14:12:37 2026

@author: getsh
"""

import numpy as np 
import matplotlib.pyplot as plt 

from qiskit.quantum_info import SparsePauliOp, Statevector 
from qiskit import QuantumCircuit 
from qiskit.primitives import StatevectorEstimator

from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from spherical_harm import harmonic




X = np.random.uniform(low=-1, high=1, size=(100,2))
y = np.ones(len(X))
y[X[:, 0]*X[:,1] < 0] =  0


X = MinMaxScaler().fit_transform(X)

X[:, 0] = np.acos(2*X[:, 0] - 1)
X[:, 1] = 2*np.pi*X[:, 1] 

Harmonic = harmonic()

X, y = Harmonic.functions(1,[1, 0, -1], a_lm=[0.1, 0.09, 0.01], Nsample=300)
y = np.where(y > 0, 1, -1)

Xtrain, Xtest, ytrain,ytest = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)


# Here is the visualization of the data 
def data_visualize(X,y):
    num_features = X.shape[1]
    n_plots = int(num_features*(num_features-1)/2)
    fig = plt.figure(figsize=(6*n_plots,4))
    
    for i in range(num_features -1):
        for j in range(i+1,num_features):
            ax = fig.add_subplot(1, n_plots, i+j)
            ax.scatter(
                X[y==-1, i],
                X[y==-1, j],
                marker="o",
                alpha=0.8,
                label="class 0"
            )
    
            ax.scatter(
                X[y==1, i],
                X[y==1, j],
                marker=",",
                alpha=0.8,
                label="class 1"
            )
            
            ax.set_xlabel(f"$X_{i}$")
            ax.set_ylabel(f"$X_{j}$")
            
            ax.grid()
    plt.tight_layout()
            
    
data_visualize(X, y)

I = SparsePauliOp("I")
Px = SparsePauliOp("X")
Py = SparsePauliOp("Y")
Z = SparsePauliOp("Z")

H = [I, Px, Py, Z] 
param = np.random.normal(0,0.1, size=4)

def encoder(X): 
    qubit = QuantumCircuit(2) 
    
    qubit.ry(X[0], 0)
    qubit.rz(X[1], 0)
    
    return qubit 

def predictor(X, H, param): 
    
    qc = encoder(X) 
    psi = Statevector.from_instruction(qc) 
    
    pI = float(psi.expectation_value(H[0]).real)*param[0]
    pX = float(psi.expectation_value(H[1]).real)*param[1]
    pY = float(psi.expectation_value(H[2]).real)*param[2]
    pZ = float(psi.expectation_value(H[3]).real)*param[3] 
    
    pred = pI + pX + pY + pZ 
    
    return pred 

def cost_fun(param, Xtrain, ytrain, H): 
    
    cost = 0
    for xdata, ydata in zip(X,y):
        ypred = (predictor(xdata, H, param) ) 
        cost += (ypred - ydata)**2 
    
    cost /= X.shape[0] 
    return cost 

def test_predictor(X, y, param, H): 
    
    ypred = [] 
    for xdata in X: 
        ypred.append(np.where(predictor(xdata, H, param) > 0, 1, -1))
    
    acc = np.mean(ypred == ytest) 
    
    return acc*100, ypred

training_result = minimize(cost_fun, x0 = param, args=(X, y, H))



parameters = training_result.x
accuracy, ypred = test_predictor(Xtest, ytest, parameters, H)
print(training_result)
print(f"Accuracy: {accuracy: .2f} %")

Xcorrect = (ypred == ytest).astype(float)
plt.figure("Result")
plt.scatter(Xtest[(Xcorrect == 1) & (ytest ==-1), 0], Xtest[(Xcorrect == 1) & (ytest ==-1), 1], label="Acc_0", marker="o", s=50, alpha=0.9)
plt.scatter(Xtest[(Xcorrect == 1) & (ytest ==1), 0], Xtest[(Xcorrect == 1) & (ytest ==1), 1], label="Acc_1", marker=",",s=50, alpha=0.9)
plt.scatter(Xtest[(Xcorrect == 0) & (ytest ==-1), 0], Xtest[(Xcorrect == 0) & (ytest ==-1), 1], label="F_0", marker=">",s=50, alpha=0.7)
plt.scatter(Xtest[(Xcorrect == 0) & (ytest ==1), 0], Xtest[(Xcorrect == 0) & (ytest ==1), 1], label="F_1", marker="<",s=50, alpha=0.7)
plt.xlabel("$X_1$")
plt.ylabel("$X_2$")
plt.legend()
plt.tight_layout()
plt.grid()


    