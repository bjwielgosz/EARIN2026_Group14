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
    print(f"Initial guess: {x}, alpha: {alpha}")
    history = [x.copy()]

    for iteration in range( 1, max_iter + 1):
        #gradient of the target function
        grad = np.array([2 * np.cos(x[0]), -3 * np.sin(x[1])], dtype = float)

        #hessian matrix
        #hessian = np.array([[-2 * np.sin(x[0]), 0],[0, -3 * np.cos(x[1])]], dtype = float)
        Hxx = -2 * np.sin(x[0])
        Hyy = -3 * np.cos(x[1])

        if np.linalg.norm(grad) < tol:
            if Hxx > 0 and Hyy > 0:
                print("Convergence achieved: local minimum found.\n")
                return x, iteration - 1, history, True
            else:
                print("Convergence achieved: stationary point found, but it is not a local minimum.\n")
                return x, iteration - 1, history, False

        if abs(Hxx * Hyy) < 1e-12:
            print("Hessian is singular or nearly singular. Method stopped.\n")
            return x, iteration - 1, history, False

        #delta = np.linalg.solve(hessian, grad)# solve Hessian* delta = grad
        #new_guess = x - alpha * delta

        #since the Hessian is diagonal, we can compute the step directly without solving a linear system
        step_x = alpha * np.cos(x[0])/np.sin(x[0]) # - (2cos/-2sin) = cos/sin (cot)
        step_y = alpha *  -np.tan(x[1]) # - (-3sin/-3cos) = -tan

        new_guess = np.array([x[0] + step_x, x[1] + step_y])
        history.append(new_guess.copy())

        if np.linalg.norm(new_guess - x) < tol:
            if Hxx > 0 and Hyy > 0:
                print("Convergence achieved: local minimum found.\n")
                return new_guess, iteration, history, True
            else:
                print("Convergence achieved: stationary point found, but it is not a local minimum.\n")
                return new_guess, iteration, history, False
        
        x = new_guess
    
    print("Maximum iterations reached without convergence.\n")
    return x, max_iter, history, False


def visualize(test_cases, plot_title="Newton Method Trajectories"):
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

    

    # Plot each trajectory
    for initial_guess, alpha in test_cases:
        solution, iterations, history, minimised = newton_method(initial_guess, alpha)

        history = np.array(history)

        if minimised:
            # solid line for minimising trajectories
            plt.plot(
                history[:, 0],
                history[:, 1],
                marker='o',
                linewidth=2,
                markersize=4,
                label=f"init={initial_guess}, α={alpha}, iter={iterations}"
            )
        else:
            # dashed line for non-minimising trajectories
            plt.plot(
                history[:, 0],
                history[:, 1],
                marker='o',
                linewidth=2,
                markersize=4,
                linestyle='dashed',
                label=f"init={initial_guess}, α={alpha}, iter={iterations} (not minimised)"
            )

        # Initial guess marker
        plt.scatter(
            history[0, 0],
            history[0, 1],
            color='green',
            s=60,
            marker='s'
        )

        # Final solution marker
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
    plt.title(plot_title)

    # Legend
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Test cases
print("Minimising cases:    \n")
minimising_cases = [
    ([-2.0, 3.0], 1.0),
    ([4.5, 3.0], 0.5),
    ([-0.5, 4.0], 0.5),
    ([4.0, -2.0], 0.5),
    ([-1.0, -4.0], 1.0),
    ([-2.0, -2.0], 1.0),
    ([-2.0, -4.0], 1.0)
]
visualize(minimising_cases, "Minimising Cases")

print("Non-minimising cases:    \n")
non_minimising_cases = [
    ([2.0, 2.0], 1.0),
    ([2.0, 2.0], 0.5),
    ([1.6, 0.1], 1.0)
]
visualize(non_minimising_cases, "Non-Minimising Cases")

print("Same vector, different step sizes:    \n")
different_steps = [
    ([-2.0, 2.0], 1.5),
    ([-2.0, 2.0], 1.0),
    ([-2.0, 2.0], 0.5),
    ([-2.0, 2.0], 0.1)
]
visualize(different_steps, "Different Step Sizes")

print("Cases leaving the boundary:    \n")
five_with_different_steps = [
    ([5.0, 5.0], 1.0),
    ([5.0, 5.0], 0.5),
    ([5.0, 5.0], 0.1)
]
visualize(five_with_different_steps, "Cases Leaving the Boundary")

print("Cases close to pi values:    \n")
close_to_pi = [
    ([3.14, 3.14], 1.0),
    ([3.14, 3.14], 0.5),
    ([3.14, 3.14], 0.1),
    ([1.57, 1.57], 1.0),
    ([4.71, 4.71], 1.0)
]
visualize(close_to_pi, "Cases Close to Pi Values")

close_to_0 = [
    ([0.0, 0.0], 1.0),
    ([0.0, 0.0], 0.5),
    ([0.1, 0.1], 1.0),
    ([0.1, 0.1], 0.5)
]
visualize(close_to_0, "Cases Close to Zero")

step_helping_convergence = [
    ([3.0, 3.0], 1.0),
    ([3.0, 3.0], 0.5),
    ([3.0, 3.0], 0.1)
]
visualize(step_helping_convergence, "Step Helping Convergence")