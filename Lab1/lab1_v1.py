def bfs(maze, start, finish):
    """
    Breadth-first search

    Parameters:
    - maze: The 2D matrix that represents the maze with 0 represents emptry space and 1 represents a wall
    - start: A tuple with the coordinates of starting position
    - finish: A tuple with the coordinates of finishing position

    Returns:
    - Number of steps from start to finish, equals -1 if the path is not found
    - Viz - anything required for step-by-step vizualization
    
    """
    # Write your code here

def dfs(maze, start, finish):
    """
    Depth-first search

    Parameters:
    - maze: The 2D matrix that represents the maze with 0 represents emptry space and 1 represents a wall
    - start: A tuple with the coordinates of starting position
    - finish: A tuple with the coordinates of finishing position

    Returns:
    - Number of steps from start to finish, equals -1 if the path is not found
    - Viz - everything required for step-by-step vizualization
    
    """
    # Write your code here

def vizualize(viz):
    """
    Vizualization function. Shows step by step the work of the search algorithm

    Parameters:
    - viz: Everything required for vizualization
    """


# Example usage:
maze = [
    [0, 1, 0, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 0, 1, 0],
    [1, 0, 1, 0, 0],
    [0, 0, 0, 1, 0]
]

start_position = (0, 0)
finish_position = (4, 4)

num_steps_bfs, viz_bfs = bfs(maze, start_position, finish_position)
num_steps_dfs, viz_dfs = dfs(maze, start_position, finish_position)

# Print number of steps in path
if num_steps_bfs != -1:
    print(f"Path from {start_position} to {finish_position} using bfs is {num_steps_bfs} steps.")
else:
    print(f"No path from {start_position} to {finish_position} exists.")

if num_steps_dfs != -1:
    print(f"Path from {start_position} to {finish_position} using dfs is {num_steps_dfs} steps.")
else:
    print(f"No path from {start_position} to {finish_position} exists.")

# Vizualize algorithm step-by-step even if the path was not found
vizualize(viz_bfs)
vizualize(viz_dfs)