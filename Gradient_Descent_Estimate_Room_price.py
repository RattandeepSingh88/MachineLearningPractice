# -*- coding: utf-8 -*-
"""
Created on Sun Aug 31 08:15:43 2025

@author: lwnsir3
"""
import numpy as np
import matplotlib.pyplot as plt
import random as rd

def plot_data(X, Y, xlabel, ylabel):
    plt.scatter(X, Y, color='black', marker='o')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

def mean_square_error_method(slope, bias, learning_rate, measured_val, expected_val, feature_val):
    print(f'measured value = {measured_val} and expected value = {expected_val}')
    new_slope = slope + learning_rate*(expected_val - measured_val)*feature_val
    new_bias = bias + learning_rate*(expected_val - measured_val)
    return new_slope, new_bias

def linear_regression(features, labels, learning_rate = 0.01, epochs = 100000):
    slope = rd.random()
    bias = rd.random()
    for epoch in range(epochs):
        i = rd.randint(0, len(features)-1)
        current_val = slope*features[i] + bias
        slope, bias = mean_square_error_method(slope, bias, learning_rate, current_val, labels[i], features[i])
        #slope, bias = mean_square_error_method(slope, bias, learning_rate, measured_val, expected_val, feature_val)
    return slope, bias

Y = np.array([155, 197, 244, 356, 407, 448], dtype = 'float64')
X = np.array([1,2,3,5,6,7], dtype = 'float64')

slope, bias = linear_regression(X, Y)
print(f"Slope = {slope} and bias = {bias}")
plot_data(X,Y,'rooms','price')
plt.plot(X, slope*X+bias)
plt.show()
