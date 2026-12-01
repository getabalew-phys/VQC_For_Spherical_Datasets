
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 14:12:37 2026

@author: getsh
"""

import numpy as np
import matplotlib.pyplot as plt

from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit import QuantumCircuit

from scipy.optimize import minimize
from sklearn.model_selection import train_test_split

from spherical_harm import harmonic


# ============================================================
# 1. DATA GENERATION
# ============================================================

Harmonic = harmonic()

X, y = Harmonic.functions(
    l=1,
    m=[0, 1,-1],
    a_lm=[0.8, 1, 5],
    Nsample=200
)

# Preserve the continuous target function
y_function = Harmonic.y.copy()

# Binary labels for classification evaluation
y_label = np.where(y_function >= 0, 1, -1)

# Splitting the dataset
Xtrain, Xtest, ftrain, ftest, ytrain, ytest = train_test_split(
    X,
    y_function,
    y_label,
    test_size=0.3,
    random_state=1,
    stratify=y_label
)


# ============================================================
# 2. DATA VISUALIZATION
# ============================================================

def data_visualize(X, y):

    fig, ax = plt.subplots(figsize=(6, 5))

    for label, marker in zip([-1, 1], ["o", ","]):

        ax.scatter(
            X[y == label, 0],
            X[y == label, 1],
            marker=marker,
            alpha=0.8,
            label=f"Class {label}"
        )

    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$\phi$")
    ax.set_title("Spherical Harmonic Dataset")
    ax.grid()
    ax.legend()

    plt.tight_layout()
    plt.show()

plt.close()
data_visualize(X, y_label)


# ============================================================
# 3. QUANTUM OBSERVABLES
# ============================================================

I = SparsePauliOp("I")
Px = SparsePauliOp("X")
Py = SparsePauliOp("Y")
Z = SparsePauliOp("Z")

H = [I, Px, Py, Z]

param = np.random.normal(0, 0.1, size=4)


# ============================================================
# 4. QUANTUM ENCODER
# ============================================================

def encoder(X):

    qubit = QuantumCircuit(1)

    qubit.ry(X[0], 0)
    qubit.rz(X[1], 0)

    return qubit


# ============================================================
# 5. QUANTUM PREDICTOR
# ============================================================

def predictor(X, H, param):

    qc = encoder(X)
    psi = Statevector.from_instruction(qc)

    pI = float(psi.expectation_value(H[0]).real) * param[0]
    pX = float(psi.expectation_value(H[1]).real) * param[1]
    pY = float(psi.expectation_value(H[2]).real) * param[2]
    pZ = float(psi.expectation_value(H[3]).real) * param[3]

    pred = pI + pX + pY + pZ

    return pred


# ============================================================
# 6. TRAINING
# ============================================================

# Registering the deviations during optimization
deviation_history = []


def cost_fun(param, Xtrain, ytrain, H):

    ypred = np.array([
        predictor(xdata, H, param) for xdata in Xtrain
    ])

    # Mean squared deviation from the actual function
    cost = np.mean((ypred - ytrain)**2)

    # Registering the current deviation
    deviation_history.append(np.sqrt(cost))

    return cost


training_result = minimize(
    cost_fun,
    x0=param,
    args=(Xtrain, ftrain, H),
    method="BFGS"
)


parameters = training_result.x


# ============================================================
# 7. EVALUATION
# ============================================================

# Continuous predictions
f_pred = np.array([
    predictor(xdata, H, parameters) for xdata in Xtest
])

# Function recovery deviation
deviation = ftest - f_pred

test_rmse = np.sqrt(np.mean(deviation**2))
test_mae = np.mean(np.abs(deviation))

# Binary classification predictions
ypred = np.where(f_pred >= 0, 1, -1)

accuracy = np.mean(ypred == ytest) * 100


print(training_result)
print(f"Training RMSE Loss: {deviation_history[-1]:.6f}")
print(f"Test RMSE Loss:     {test_rmse:.6f}")
print(f"Test MAE:      {test_mae:.6f}")
print(f"Accuracy:      {accuracy:.2f} %")


# ============================================================
# 8. TRAINING CONVERGENCE
# ============================================================


plt.figure("Training Convergence", figsize=(7, 4))

plt.plot(
    deviation_history,
    label="Training RMSE"
)

plt.xlabel("Objective Function Evaluation")
plt.ylabel("Root Mean Squared Error")
plt.title("Function Recovery During Training")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 9. FUNCTION RECOVERY VISUALIZATION
# ============================================================

def sphere_coordinates(X):

    theta = X[:, 0]
    phi = X[:, 1]

    x = np.sin(theta)*np.cos(phi)
    y = np.sin(theta)*np.sin(phi)
    z = np.cos(theta)

    return x, y, z



def plot_recovery(X, f_actual, f_pred):

    y_actual = np.where(f_actual >= 0, 1, -1)
    y_pred = np.where(f_pred >= 0, 1, -1)

    correct = y_pred == y_actual

    fig, ax = plt.subplots(figsize=(8, 6))

    for label, color in zip([-1, 1], ["tab:orange", "tab:blue"]):

        mask = (y_actual == label) & correct
        ax.scatter(
            X[mask, 1], X[mask, 0],
            c=color, marker="o", s=35, alpha=0.8,
            label=f"Actual {label:+d} (Correct)"
        )

        mask = (y_actual == label) & ~correct
        ax.scatter(
            X[mask, 1], X[mask, 0],
            c=color, marker="x", s=45,
            label=f"Actual {label:+d} (Incorrect)"
        )

    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$\theta$")
    ax.set_title("Test-set classification")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


plot_recovery(Xtest, ftest, f_pred)





