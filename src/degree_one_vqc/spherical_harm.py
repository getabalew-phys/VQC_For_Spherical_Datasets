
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
        self.rng = np.random.RandomState(self.random_state)

    def function(self, l, m, Nsample=1000):

        # Checking the quantum numbers
        if l < 0 or int(l) != l:
            raise ValueError("l must be a non-negative integer")

        if abs(m) > l or int(m) != m:
            raise ValueError("m must satisfy -l <= m <= l")

        # Generating the spherical coordinates
        self.theta = np.arccos(self.rng.uniform(-1, 1, Nsample))
        self.phi = 2*np.pi*self.rng.uniform(0, 1, Nsample)

        # Defining returning variables
        X_coord = np.array([self.theta, self.phi]).T
        Y_lm = sph_harm_y(l, m, self.theta, self.phi)

        # Selecting the real spherical harmonic basis
        if m > 0:
            Y_lm = np.sqrt(2)*Y_lm.real

        elif m < 0:
            Y_lm = np.sqrt(2)*Y_lm.imag

        else:
            Y_lm = Y_lm.real

        # Labeling the data
        self.y = Y_lm
        Y_label = np.where(Y_lm >= 0, 1, 0)

        self.label = Y_label
        self.X_coord = X_coord

        return X_coord, Y_label

    def functions(self, l, m, Nsample=1000, a_lm="default 1"):

        # Checking the magnetic quantum numbers
        m = list(m)

        if len(m) != len(set(m)):
            raise ValueError("The magnetic quantum numbers m must be unique")

        if any(abs(num) > l or int(num) != num for num in m):
            raise ValueError("Every m must satisfy -l <= m <= l")

        num_states = len(m)

        # Defining the expansion coefficients
        if isinstance(a_lm, str) and a_lm == "default 1":
            a_lm = np.ones(num_states)/np.sqrt(num_states)

        else:
            a_lm = np.asarray(a_lm, dtype=float)

            if len(a_lm) != num_states:
                raise ValueError(
                    "The dimension of a_lm must be equal to the number of m values"
                )

        # Normalizing the amplitude
        norm = np.linalg.norm(a_lm)

        if norm == 0:
            raise ValueError("The coefficient vector cannot be zero")

        a_lm = a_lm/norm

        # Generating common spherical coordinates
        self.theta = np.arccos(self.rng.uniform(-1, 1, Nsample))
        self.phi = 2*np.pi*self.rng.uniform(0, 1, Nsample)

        X_coord = np.array([self.theta, self.phi]).T

        # Preparing dimensionally consistent tensor of harmonic functions
        y_lm = np.zeros(shape=(num_states, Nsample))

        # Calling the function for each m
        for idx, num in enumerate(m):

            Y_lm = sph_harm_y(l, num, self.theta, self.phi)

            # Selecting the real spherical harmonic basis
            if num > 0:
                Y_lm = np.sqrt(2)*Y_lm.real

            elif num < 0:
                Y_lm = np.sqrt(2)*Y_lm.imag

            else:
                Y_lm = Y_lm.real

            y_lm[idx, :] = a_lm[idx]*Y_lm

        # Superposing the states and deciding the labels
        Y_lm = np.sum(y_lm, axis=0)

        self.y = Y_lm
        self.y_lm = y_lm

        Y_label = np.where(Y_lm >= 0, 1, 0)

        self.label = Y_label
        self.X_coord = X_coord

        return X_coord, Y_label

    def visualize(self, projection="2d"):

        data_visualize(self.X_coord, self.label, projection=projection)


def data_visualize(X, y, projection="2d"):

    fig = plt.figure(figsize=(6, 5))

    cl = np.unique(y)

    markers = ["o", ","]

    if projection == "2d":

        ax = fig.add_subplot(111)

        for idx, num in enumerate(cl):

            ax.scatter(
                X[y == num, 0],
                X[y == num, 1],
                marker=markers[idx % len(markers)],
                alpha=0.8,
                label=f"class {num}"
            )

        ax.set_xlabel(f"$X_1$")
        ax.set_ylabel(f"$X_2$")

        ax.grid()
        ax.legend()
        plt.tight_layout()

    elif projection == "3d":

        ax = fig.add_subplot(111, projection="3d")

        for idx, num in enumerate(cl):

            ax.scatter3D(
                np.sin(X[y == num, 0])*np.cos(X[y == num, 1]),
                np.sin(X[y == num, 0])*np.sin(X[y == num, 1]),
                np.cos(X[y == num, 0]),
                marker=markers[idx % len(markers)],
                alpha=0.6,
                label=f"class {num}"
            )

        ax.set_xlabel("$X_1$")
        ax.set_ylabel("$X_2$")
        ax.set_zlabel("$X_3$")

        ax.grid()
        ax.legend()
        plt.tight_layout()

    else:

        raise ValueError("The value of projection must be either '2d' or '3d'")
