import numpy as np
import matplotlib.pyplot as plt


def min_max_norm(val, min_val, max_val, new_min, new_max):
    return (val - min_val) * (new_max - new_min) / (max_val - min_val) + new_min

class Chromosome:
    def __init__(self, length, array=None):
        """
        If array is None, initialize with a random binary vector.
        Otherwise, copy the given array.
        """
        if array is None:
            self.array = np.random.randint(0, 2, size=length, dtype=int)
        else:
            self.array = np.array(array, dtype=int).copy()

    def decode(self, lower_bound, upper_bound, aoi):
        """
        Decode chromosome bits from [lower_bound, upper_bound)
        into a real number inside the area of interest (aoi).
        """
        segment = self.array[lower_bound:upper_bound]

        # Convert binary segment to integer
        bit_string = ''.join(str(bit) for bit in segment)
        int_value = int(bit_string, 2) if len(segment) > 0 else 0

        # Normalize integer to the target interval
        max_int = 2 ** len(segment) - 1
        return min_max_norm(int_value, 0, max_int, aoi[0], aoi[1])

    def mutation(self, probability):
        """
        With the given probability, flip one randomly selected bit.
        """
        if np.random.rand() < probability:
            idx = np.random.randint(0, len(self.array))
            self.array[idx] = 1 - self.array[idx]

    def crossover(self, other):
        """
        Perform one-point crossover with another chromosome.
        Return two offspring.
        """
        point = np.random.randint(1, len(self.array))
        child1_array = np.concatenate((self.array[:point], other.array[point:]))
        child2_array = np.concatenate((other.array[:point], self.array[point:]))

        return Chromosome(len(self.array), child1_array), Chromosome(len(self.array), child2_array)


# Group D: Styblinski-Tang function
# Universal version: works for any number of arguments
def objective_function(*args):
    x = np.asarray(args, dtype=float)
    return 0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x, axis=0)


class GeneticAlgorithm:
    def __init__(self, chromosome_length, obj_func_num_args, objective_function, aoi,
                 population_size=100, tournament_size=2, mutation_probability=0.05,
                 crossover_probability=0.8, num_steps=50):
        assert chromosome_length % obj_func_num_args == 0, \
            "Number of bits for each argument should be equal"
        assert tournament_size <= population_size, \
            "Tournament size cannot be larger than population size"

        self.chromosome_length = chromosome_length
        self.obj_func_num_args = obj_func_num_args
        self.bits_per_arg = int(chromosome_length / obj_func_num_args)
        self.objective_function = objective_function
        self.aoi = aoi
        self.population_size = population_size
        self.tournament_size = tournament_size
        self.mutation_probability = mutation_probability
        self.crossover_probability = crossover_probability
        self.num_steps = num_steps

        self.population = []


    def eval_objective_func(self, chromosome):
        """
        Decode the full chromosome into function arguments
        and return the objective function value.
        """
        decoded_args = []

        for i in range(self.obj_func_num_args):
            lower_bound = i * self.bits_per_arg
            upper_bound = (i + 1) * self.bits_per_arg
            decoded_value = chromosome.decode(lower_bound, upper_bound, self.aoi)
            decoded_args.append(decoded_value)

        return self.objective_function(*decoded_args)

    def tournament_selection(self):
        """
        Run tournament selection over the current population.
        Return selected parents.
        """
        selected_parents = []

        for _ in range(self.population_size):
            candidate_indices = np.random.choice(
                len(self.population),
                size=self.tournament_size,
                replace=False
            )
            candidates = [self.population[idx] for idx in candidate_indices]
            winner = min(candidates, key=self.eval_objective_func)

            # Copy the winner to avoid accidental modification
            selected_parents.append(
                Chromosome(self.chromosome_length, winner.array)
            )

        return selected_parents

    def reproduce(self, parents):
        """
        Generate a new population.
        With probability crossover_probability, perform crossover;
        otherwise pass parents directly to the next generation.
        Mutation is applied to each offspring.
        """
        new_population = []
        np.random.shuffle(parents)

        for i in range(0, len(parents), 2):
            parent1 = parents[i]
            parent2 = parents[(i + 1) % len(parents)]

            if np.random.rand() < self.crossover_probability:
                child1, child2 = parent1.crossover(parent2)
            else:
                child1 = Chromosome(self.chromosome_length, parent1.array)
                child2 = Chromosome(self.chromosome_length, parent2.array)

            child1.mutation(self.mutation_probability)
            child2.mutation(self.mutation_probability)

            new_population.extend([child1, child2])

        return new_population[:self.population_size]

    def plot_func(self, trace):
        """
        Generate a contour plot of the objective function
        and overlay the trace of the best individual.
        """
        if self.obj_func_num_args != 2:
            raise ValueError("Contour plot is only available for 2D functions.")

        x = np.linspace(self.aoi[0], self.aoi[1], 300)
        y = np.linspace(self.aoi[0], self.aoi[1], 300)
        X, Y = np.meshgrid(x, y)
        Z = self.objective_function(X, Y)

        trace_arr = np.array(trace)  # columns: x1, x2, f(x)

        plt.figure(figsize=(8, 6))
        contours = plt.contour(X, Y, Z, levels=30)
        plt.clabel(contours, inline=True, fontsize=8)

        # Path of the best individual
        plt.plot(trace_arr[:, 0], trace_arr[:, 1], linewidth=1.5, label="Best trace")

        # Dark -> light red as generations progress
        plt.scatter(
            trace_arr[:, 0],
            trace_arr[:, 1],
            c=np.linspace(1.0, 0.2, len(trace_arr)),
            cmap="Reds",
            edgecolors="black",
            s=40
        )

        # Mark start and end
        plt.scatter(trace_arr[0, 0], trace_arr[0, 1], marker='s', s=90, label="Start")
        plt.scatter(trace_arr[-1, 0], trace_arr[-1, 1], marker='*', s=140, label="End")

        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.title("Styblinski-Tang function: best individual trace")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def run(self):
        """
        Execute the full GA for num_steps generations.
        Record the decoded variable values and objective value
        for the best individual in each generation.
        """
        self.population = [
            Chromosome(self.chromosome_length)
            for _ in range(self.population_size)
        ]

        trace = []
        best_overall_args = None
        best_overall_value = float("inf")
        best_index = None

        for step in range(self.num_steps):
            scores = [self.eval_objective_func(ch) for ch in self.population]

            best_idx = int(np.argmin(scores))
            best_chromosome = self.population[best_idx]
            best_value = scores[best_idx]

            decoded_args = []
            for i in range(self.obj_func_num_args):
                lower_bound = i * self.bits_per_arg
                upper_bound = (i + 1) * self.bits_per_arg
                decoded_value = best_chromosome.decode(lower_bound, upper_bound, self.aoi)
                decoded_args.append(decoded_value)

            # Store x values + objective value for the best individual
            trace.append(decoded_args + [best_value])

            if best_value < best_overall_value:
                best_index = step
                best_overall_value = best_value
                best_overall_args = decoded_args.copy()

            parents = self.tournament_selection()
            self.population = self.reproduce(parents)

        #self.plot_func(trace)

        #print("Best solution found:", best_overall_args)
        #print("Best objective value:", best_overall_value)

        return best_overall_args, best_overall_value, best_index, trace

def run_multiple(ga, num_runs=10):
    # Run the genetic algorithm 10 times to observe variability in results
    results = []
    for run in range(num_runs):
        best_args, best_value, best_index, trace = ga.run()
        print(f"Run {run + 1}:")
        print(f"Best solution: {best_args}")
        print(f"Best objective value: {best_value}")
        print(f"Best found at generation: {best_index}\n")
        results.append((best_args, best_value, best_index, trace))
    mean_value = np.mean([res[1] for res in results])
    print(f"\nMean best objective value over {num_runs} runs: {mean_value}")
    standard_deviation = np.std([res[1] for res in results])
    print(f"Standard deviation of best objective values over {num_runs} runs: {standard_deviation}")
    avg_gen = np.mean([res[2] for res in results])
    print(f"Average generation of best solution over {num_runs} runs: {avg_gen}")
    best_run_idx = np.argmin([res[1] for res in results])
    print(f"Best run index: {best_run_idx + 1}")
    ga.plot_func(results[best_run_idx][3])

print("Testing different mutation probabilities...")
print("\n=== Mutation probability = 0.05 ===")
ga = GeneticAlgorithm(
    chromosome_length=32,
    obj_func_num_args=2,
    objective_function=objective_function,
    aoi=[-5, 5],
    population_size=100,
    tournament_size=2,
    mutation_probability=0.05,
    crossover_probability=0.8,
    num_steps=50
)
run_multiple(ga)
print("\n=== Mutation probability = 0.1 ===")
ga = GeneticAlgorithm(
    chromosome_length=32,
    obj_func_num_args=2,
    objective_function=objective_function,
    aoi=[-5, 5],
    population_size=100,
    tournament_size=2,
    mutation_probability=0.1,
    crossover_probability=0.8,
    num_steps=50
)
run_multiple(ga)