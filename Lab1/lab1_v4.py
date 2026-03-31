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
        #gradiant of the target function
        grad = np.array([2 * np.cos(x[0]), -3 * np.sin(x[1])], dtype = float)

        #hessian matrix
        hessian = np.array([[-2 * np.sin(x[0]), 0],[0, -3 * np.cos(x[1])]], dtype = float)

        if np.linalg.norm(grad) < tol:
            return x, iteration - 1, history

        if abs(np.linalg.det(hessian)) < 1e-12:
            print("Hessian is singular or nearly singular. Method stopped.")
            return x, iteration - 1, history

        delta = np.linalg.solve(hessian, grad)# solve Hessian* delta = grad

        new_guess = x - alpha * delta
        history.append(new_guess.copy())

        if np.linalg.norm(new_guess - x) < tol:
            return new_guess, iteration, history
        
        x = new_guess
    
    return x, max_iter, history


def visualize():
    """
    Visualization function: creates 3D plot of the function. Use colors to show the Z-coordinate
    """
    x_vals = np.linspace(-5, 5, 200)
    y_vals = np.linspace(-5, 5, 200)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = function(X, Y)

    # Create figure
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Plot surface
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.75, edgecolor='none')

    # Example experiments: leave them in code as required
    test_cases = [
        ([2.0, 2.0], 1.0),
        ([2.0, 2.0], 0.5),
        ([-2.0, 3.0], 1.0),
        ([4.5, 3.0], 1.0),
        ([1.6, 0.1], 1.0)
    ]

    # Plot each Newton trajectory
    for initial_guess, alpha in test_cases:
        solution, iterations, history = newton_method(initial_guess, alpha)

        history = np.array(history)
        z_history = function(history[:, 0], history[:, 1])

        # Plot iteration points and connecting line
        ax.plot(
            history[:, 0],
            history[:, 1],
            z_history,
            marker='o',
            linewidth=2,
            markersize=4,
            label=f"init={initial_guess}, α={alpha}, iter={iterations}"
        )

        # Mark final point more clearly
        ax.scatter(
            solution[0],
            solution[1],
            function(solution[0], solution[1]),
            s=60
        )

    # Labels and title
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f(x, y)")
    ax.set_title("Newton Method Visualization for f(x, y) = 2sin(x) + 3cos(y)")

    # Color bar for surface
    fig.colorbar(surf, shrink=0.5, aspect=10)

    # Legend
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0))

    plt.tight_layout()
    plt.show()

visualize()

#Example usage:
initial_guess_1 = [2.0, 2.0]
learning_rate_1 = 0.1
minimum_1, iterations_1, history_1 = newton_method(initial_guess_1, learning_rate_1)


print(f"Minimum approximation with initial guess {initial_guess_1}: {minimum_1}, Iterations: {iterations_1}")
