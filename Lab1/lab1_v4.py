import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

def function(x, y):
    return 2*np.sin(x)+3*np.cos(y)

def newton_method(initial_guess, alpha, tol=1e-6, max_iter=1000):
    """
    Newton method
    
    Parameters:
    - initial_guess: initial 2D coordinate vector
    - alpha: step size parameter
    - tol: tolerance, convergence criteria
    - max_iter: maximum number of iterations

    """
    x = np.array(initial_guess, dtype = float)

    for iteration in range( 1, max_iter + 1):
        #gradiant of the target function
        grad = np.array([2 * np.cos(x[0]), -3 * np.sin(x[1])], dtype = float)

        #hessian matrix
        hessian = np.array([[-2 * np.sin(x[0]), 0],[0, -3 * np.cos(x[1])]], dtype = float)

        if np.linalg.norm(grad) < tol:
            return x, iteration - 1

        if abs(np.linalg.det(hessian)) < 1e-12:
            print("Hessian is singular or nearly singular. Method stopped.")
            return x, iteration - 1 

        delta = np.linalg.solve(hessian, grad)# solve Hessian* delta = grad

        new_guess = x - alpha * delta

        if np.linalg.norm(new_guess - x) < tol:
            return new_guess, iteration
        
        x = new_guess
    
    return x, max_iter


def visualize():
    """
    Visualization function: creates 3D plot of the function. Use colors to show the Z-coordinate
    """

visualize()

#Example usage:
initial_guess_1 = [2.0, 2.0]
learning_rate_1 = 0.1
minimum_1, iterations_1 = newton_method(initial_guess_1, learning_rate_1)


print(f"Minimum approximation with initial guess {initial_guess_1}: {minimum_1}, Iterations: {iterations_1}")
