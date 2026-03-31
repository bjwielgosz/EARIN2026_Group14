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
    history = [x.copy()]

    for iteration in range( 1, max_iter + 1):
        #gradient of the target function
        grad = np.array([2 * np.cos(x[0]), -3 * np.sin(x[1])], dtype = float)

        #hessian matrix
        hessian = np.array([[-2 * np.sin(x[0]), 0],[0, -3 * np.cos(x[1])]], dtype = float)

        if np.linalg.norm(grad) < tol:
            return x, iteration - 1, history

        if abs(np.linalg.det(hessian)) < 1e-12:
            print("Hessian is singular or nearly singular. Method stopped.")
            return x, iteration - 1, history

        #delta = np.linalg.solve(hessian, grad)# solve Hessian* delta = grad
        #new_guess = x - alpha * delta

        #since the Hessian is diagonal, we can compute the step directly without solving a linear system
        step_x = alpha * np.cos(x[0])/np.sin(x[0]) # - (2cos/-2sin) = cos/sin (cot)
        step_y = alpha *  -np.tan(x[1]) # - (-3sin/-3cos) = -tan

        new_guess = np.array([x[0] + step_x, x[1] + step_y])
        history.append(new_guess.copy())

        if np.linalg.norm(new_guess - x) < tol:
            return new_guess, iteration, history
        
        x = new_guess
    
    return x, max_iter, history


def visualize():
    """
    Visualization function: creates 3D plot of the function. Use colors to show the Z-coordinate
    """
    # Create grid
    x_vals = np.linspace(-5, 5, 400)
    y_vals = np.linspace(-5, 5, 400)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = function(X, Y)

    # Create figure
    plt.figure(figsize=(10, 8))

    # Contour plot
    contour = plt.contour(X, Y, Z, levels=30)
    plt.clabel(contour, inline=True, fontsize=8)

    # Test cases
    test_cases = [
        ([2.0, 2.0], 1.0),
        ([2.0, 2.0], 0.5),
        ([-2.0, 3.0], 1.0),
        ([4.5, 3.0], 1.0),
        ([1.6, 0.1], 1.0),
        ([5, 5], 1.0),
        ([-5, -5], 1.0),
        ([4.5, -4.5], 1.0),
        ([4.5, -4.5], 0.5),
        ([4.5, 4.5], 1.0),
        ([4.5, 4.5], 0.5)
    ]

    # Plot each trajectory
    for initial_guess, alpha in test_cases:
        solution, iterations, history = newton_method(initial_guess, alpha)

        history = np.array(history)

        
        plt.plot(
            history[:, 0],
            history[:, 1],
            marker='o',
            linewidth=2,
            markersize=4,
            label=f"init={initial_guess}, α={alpha}, iter={iterations}"
        )

        plt.scatter(
            history[0, 0],
            history[0, 1],
            color='green',
            s=60,
            marker='s'
        )

        plt.scatter(
            solution[0],
            solution[1],
            color='red',
            s=80,
            marker='x'
        )

    plt.xlim(-6, 6)
    plt.ylim(-6, 6)

    # Labels
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Newton Method Trajectories (Contour Plot)")

    # Legend
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.grid(True)
    plt.tight_layout()
    plt.show()

visualize()
