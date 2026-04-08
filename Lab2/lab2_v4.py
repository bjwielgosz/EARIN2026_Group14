class CSP:
    def __init__(self, variables, domains, constraints, board):
        """
        Initialization of the CSP class

        Parameters:
        - variables: list of empty sudoku cells, e.g. [(0, 2), (0, 3), ...]
        - domains: dictionary {cell: set_of_possible_values}
        - constraints: dictionary {cell: set(of neighboring variable cells)}
        - board: initial sudoku board

        Objective:
        - solution: sudoku solution as assignment dictionary
        - viz: list of text messages used for step-by-step visualization
        """
        self.variables = variables
        # Copy domains because forward checking will modify them
        self.domains = {var: set(values) for var, values in domains.items()}
        self.constraints = constraints
        self.initial_board = [row[:] for row in board]
        self.solution = None
        self.viz = []
        self.step_counter = 0

    def board_from_assignment(self, assignment):
        """Function that creates a sudoku board from the initial board and the current assignment"""
        board = [row[:] for row in self.initial_board]
        for (row, col), value in assignment.items():
            board[row][col] = value
        return board

    def board_to_string(self, board):
        """Function that converts a sudoku board to a string for visualization"""
        lines = []
        for i in range(9):
            if i % 3 == 0 and i != 0:
                lines.append("- - - - - - - - - - -")
            row_values = []
            for j in range(9):
                if j % 3 == 0 and j != 0:
                    row_values.append("|")
                row_values.append(str(board[i][j]))
            lines.append(" ".join(row_values))
        return "\n".join(lines)

    def visualize(self):
        """Function to print the visualization messages"""
        print("\n" + "*" * 7 + " Visualization " + "*" * 7)
        for message in self.viz:
            print(message)

    def solve(self):
        """Main function to solve the CSP using backtracking with forward checking and MRV heuristic"""
        for var in self.variables:
            if len(self.domains[var]) == 0:
                self.viz.append(
                    f"Initial failure: cell {var} has an empty domain, so solution does not exist."
                )
                return None, self.viz

        assignment = {}
        self.solution = self.backtrack(assignment)
        return self.solution, self.viz

    def select_unassigned_variable(self, assignment):
        """Function that selects the next variable to assign using MRV heuristic"""
        unassigned = [var for var in self.variables if var not in assignment]
        if not unassigned:
            return None

        # MRV heuristic: choose the variable with the smallest domain
        return min(unassigned, key=lambda var: len(self.domains[var]))

    def is_consistent(self, var, value, assignment):
        """Function that checks if assigning value to var is consistent with the current assignment"""
        for neighbor in self.constraints[var]:
            if neighbor in assignment and assignment[neighbor] == value:
                return False
        return True

    def forward_checking(self, var, value, assignment):
        """
        Function that removes the value from the domains of free variables
        that are in the constraints of the var

        Parameters:
        - var: variable that was assigned the value
        - value: value that was assigned to the variable
        - assignment: dict with all the assignments to the variables

        Returns:
        - success: False if some future domain becomes empty, otherwise True
        - removed: list of removed (variable, value) pairs, needed for undo
        """
        removed = []

        for neighbor in self.constraints[var]:
            if neighbor not in assignment and value in self.domains[neighbor]:
                self.domains[neighbor].remove(value)
                removed.append((neighbor, value))
                self.viz.append(
                    f"FC: remove {value} from domain of {neighbor}; "
                    f"new domain = {sorted(self.domains[neighbor])}"
                )

                if len(self.domains[neighbor]) == 0:
                    self.viz.append(
                        f"FC failure: domain of {neighbor} became empty."
                    )
                    return False, removed

        return True, removed

    def restore_domains(self, removed):
        """Function that restores the domains after backtracking"""
        for var, value in removed:
            self.domains[var].add(value)

    def backtrack(self, assignment):
        """
        Backtracking algorithm

        Parameters:
        - assignment: dict with all the assignments to the variables

        Returns:
        - assignment: dict with all the assignments to the variables,
                      or None if solution is not found.
                      Return the first found solution.
        """
        if len(assignment) == len(self.variables):
            self.viz.append("All variables assigned. First solution found.")
            return assignment.copy()

        var = self.select_unassigned_variable(assignment)
        self.viz.append(
            f"Select variable {var} with domain {sorted(self.domains[var])}"
        )

        for value in sorted(self.domains[var]):
            self.step_counter += 1
            self.viz.append(f"\nStep {self.step_counter}: try {var} = {value}")

            if self.is_consistent(var, value, assignment):
                assignment[var] = value
                current_board = self.board_from_assignment(assignment)
                self.viz.append(
                    "Board after assignment:\n" + self.board_to_string(current_board)
                )

                success, removed = self.forward_checking(var, value, assignment)

                if success:
                    result = self.backtrack(assignment)
                    if result is not None:
                        return result

                self.restore_domains(removed)
                del assignment[var]
                self.viz.append(f"Backtrack: undo {var} = {value}")
            else:
                self.viz.append(
                    f"Reject {var} = {value} because it is inconsistent."
                )

        return None


def validate_puzzle(puzzle):
    """Function that validates the input puzzle format and checks for initial consistency"""
    # Check if puzzle is a list of 9 lists
    if not isinstance(puzzle, list) or len(puzzle) != 9:
        raise ValueError("Puzzle must be a list with exactly 9 rows.")

	# Check if each row is a list of length 9
    for row in puzzle:
        if not isinstance(row, list) or len(row) != 9:
            raise ValueError("Each row must be a list with exactly 9 elements.")

	# Check if all entries are integers between 0 and 9
    for i in range(9):
        for j in range(9):
            value = puzzle[i][j]
            if not isinstance(value, int):
                raise ValueError(f"Puzzle entry at ({i}, {j}) must be an integer.")
            if value < 0 or value > 9:
                raise ValueError(f"Puzzle entry at ({i}, {j}) must be between 0 and 9.")

    # Check duplicates in rows
    for i in range(9):
        row_values = [x for x in puzzle[i] if x != 0]
        if len(row_values) != len(set(row_values)):
            raise ValueError(f"Invalid puzzle: duplicate value in row {i}.")

    # Check duplicates in columns
    for j in range(9):
        col_values = [puzzle[i][j] for i in range(9) if puzzle[i][j] != 0]
        if len(col_values) != len(set(col_values)):
            raise ValueError(f"Invalid puzzle: duplicate value in column {j}.")

    # Check duplicates in 3x3 boxes
    for box_row in range(0, 9, 3):
        for box_col in range(0, 9, 3):
            box_values = []
            for i in range(box_row, box_row + 3):
                for j in range(box_col, box_col + 3):
                    if puzzle[i][j] != 0:
                        box_values.append(puzzle[i][j])
            if len(box_values) != len(set(box_values)):
                raise ValueError(
                    f"Invalid puzzle: duplicate value in 3x3 box starting at ({box_row}, {box_col})."
                )

def get_neighbors(cell):
    """Function that returns the neighboring cells of a given cell in the sudoku grid"""
    row, col = cell
    neighbors = set()

    # Same row
    for c in range(9):
        if c != col:
            neighbors.add((row, c))

    # Same column
    for r in range(9):
        if r != row:
            neighbors.add((r, col))

    # Same 3x3 box
    start_row = (row // 3) * 3
    start_col = (col // 3) * 3
    for r in range(start_row, start_row + 3):
        for c in range(start_col, start_col + 3):
            if (r, c) != cell:
                neighbors.add((r, c))

    return neighbors


def get_domain(puzzle, cell):
    """Function that returns the legal values for a given cell based on the current puzzle state"""
    row, col = cell
    used = set()

    # Numbers already used in the row
    for c in range(9):
        if puzzle[row][c] != 0:
            used.add(puzzle[row][c])

    # Numbers already used in the column
    for r in range(9):
        if puzzle[r][col] != 0:
            used.add(puzzle[r][col])

    # Numbers already used in the 3x3 box
    start_row = (row // 3) * 3
    start_col = (col // 3) * 3
    for r in range(start_row, start_row + 3):
        for c in range(start_col, start_col + 3):
            if puzzle[r][c] != 0:
                used.add(puzzle[r][c])

    return set(range(1, 10)) - used


def build_sudoku_csp(puzzle):
    """Function that builds the CSP inputs (variables, domains, constraints) from the given sudoku puzzle"""
    validate_puzzle(puzzle)

    variables = []
    domains = {}
    neighbors_only_variables = {} # only contain cells with variables, no fixed number
    
    # Variables = all empty cells
    for i in range(9):
        for j in range(9):
            if puzzle[i][j] == 0:
                cell = (i, j)
                variables.append(cell)

    variable_set = set(variables)

    # Domains and constraints for each variable
    for cell in variables:
        all_neighbors = get_neighbors(cell)

        # Keep only variable-variable constraints for backtracking/FC
        neighbors_only_variables[cell] = {
            neighbor for neighbor in all_neighbors if neighbor in variable_set
        }

        # Initial legal values of the cell
        domains[cell] = get_domain(puzzle, cell)

    constraints = neighbors_only_variables

    return variables, domains, constraints, puzzle

def solve_puzzle(puzzle):
    print("*" * 7, "Original puzzle", "*" * 7)
    variables, domains, constraints, board = build_sudoku_csp(puzzle)
    csp = CSP(variables, domains, constraints, board)
    print(csp.board_to_string(puzzle))

    print("\n" + "*" * 7, "Solution", "*" * 7)
    sol, viz = csp.solve()

    solution = [row[:] for row in puzzle]
    if sol is not None:
        for (i, j), value in sol.items():
            solution[i][j] = value

        print(csp.board_to_string(solution))
        csp.visualize()
    else:
        print("Solution does not exist")
        csp.visualize()


template = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [0, 0, 0, 0, 0, 3, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 6],
    [0, 0, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 8],
    [0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 4, 0, 0]
]

unsolvable = [
    [1, 2, 3, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 4, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 4],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
]

empty = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
]

al_escargot = [
    [1, 0, 0, 0, 0, 7, 0, 9, 0],
    [0, 3, 0, 0, 2, 0, 0, 0, 8],
    [0, 0, 9, 6, 0, 0, 5, 0, 0],
    [0, 0, 5, 3, 0, 0, 9, 0, 0],
    [0, 1, 0, 0, 8, 0, 0, 0, 2],
    [6, 0, 0, 0, 0, 4, 0, 0, 0],
    [3, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 4, 0, 0, 0, 0, 0, 0, 7],
    [0, 0, 7, 0, 0, 0, 3, 0, 0]
]

royle = [
    [0, 0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 2, 3],
    [0, 0, 4, 0, 0, 5, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 3, 0, 6, 0, 0],
    [0, 0, 7, 0, 0, 0, 5, 8, 0],
    [0, 0, 0, 0, 6, 7, 0, 0, 0],
    [0, 1, 0, 0, 0, 4, 0, 0, 0],
    [5, 2, 0, 0, 0, 0, 0, 0, 0]
]
bowmans_bingo = [
    [0, 0, 6, 0, 0, 0, 4, 0, 0],
    [0, 0, 0, 0, 5, 0, 0, 7, 0],
    [0, 7, 0, 1, 0, 0, 0, 3, 0],
    [8, 0, 0, 0, 7, 9, 0, 0, 6],
    [0, 6, 0, 3, 0, 1, 0, 5, 0],
    [7, 0, 0, 6, 2, 0, 0, 0, 4],
    [0, 9, 0, 0, 0, 7, 0, 2, 0],
    [0, 3, 0, 0, 6, 0, 0, 0, 0],
    [0, 0, 8, 0, 0, 0, 9, 0, 0]
]

solve_puzzle(bowmans_bingo)

