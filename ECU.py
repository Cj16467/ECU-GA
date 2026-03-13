import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns


ECUs = [
    "Powertrain ECU", "Braking ECU", "Steering ECU",
    "Infotainment ECU", "Telematics ECU", "Lighting ECU"
]

scores = {
    "Powertrain ECU": 9.3,
    "Braking ECU": 7.1,
    "Steering ECU": 9.7,
    "Infotainment ECU": 3.8,
    "Telematics ECU": 9.3,
    "Lighting ECU": 3.5
}

# Convert ECU list to a list of scores
fitness_values = np.array([scores[e] for e in ECUs])


# ---------------------------------------
# Fitness function (sum of selected ECUs)
# ---------------------------------------
def fitness(solution):
    return sum(fitness_values[solution])



# GA functions: selection, crossover, mutation
def selection(pop, scores):
    idx = np.argsort(scores)[-2:]  # top 2
    return pop[idx[0]], pop[idx[1]]


def crossover(p1, p2, rate):
    if random.random() < rate:
        point = random.randint(1, len(p1)-1)
        child = np.concatenate((p1[:point], p2[point:]))
        return child
    return p1.copy()


def mutation(child, rate):
    for i in range(len(child)):
        if random.random() < rate:
            child[i] = 1 - child[i]  # flip bit
    return child



# GA runner (returns best fitness)
def run_ga(mutation_rate, crossover_rate, pop_size=20, generations=50):
    dimension = len(ECUs)

    # initialize population
    pop = np.random.randint(2, size=(pop_size, dimension))

    best_overall = 0
    best_list = []
    avg_list = []
    selection_hist = np.zeros(len(ECUs))

    for _ in range(generations):
        scores_pop = np.array([fitness(ind) for ind in pop])

        best_overall = max(best_overall, np.max(scores_pop))
        best_list.append(np.max(scores_pop))
        avg_list.append(np.mean(scores_pop))

        p1, p2 = selection(pop, scores_pop)

        selection_hist += p1  # count how often each ECU is selected

        new_pop = []
        for _ in range(pop_size):
            child = crossover(p1, p2, crossover_rate)
            child = mutation(child, mutation_rate)
            new_pop.append(child)

        pop = np.array(new_pop)

    return best_overall, best_list, avg_list, selection_hist



# Run all heatmaps
mutation_values = [0.01, 0.05, 0.1]
crossover_values = [0.6, 0.8, 1.0]

heat_mut = np.zeros((len(crossover_values), len(mutation_values)))
heat_cross = np.zeros((len(mutation_values), len(crossover_values)))

# Mutation heatmaps (rows = crossover, cols = mutation)
for i, c in enumerate(crossover_values):
    for j, m in enumerate(mutation_values):
        best, _, _, _ = run_ga(m, c)
        heat_mut[i][j] = best

# Crossover heatmaps (rows = mutation, cols = crossover)
for i, m in enumerate(mutation_values):
    for j, c in enumerate(crossover_values):
        best, _, _, _ = run_ga(m, c)
        heat_cross[i][j] = best



# Plot heatmaps
plt.figure(figsize=(12,6))
sns.heatmap(heat_mut, annot=True, xticklabels=mutation_values,
            yticklabels=crossover_values, cmap="viridis")
plt.title("Heatmap: Best Fitness vs Mutation Rate")
plt.xlabel("Mutation Rate")
plt.ylabel("Crossover Rate")
plt.show()

plt.figure(figsize=(12,6))
sns.heatmap(heat_cross, annot=True, xticklabels=crossover_values,
            yticklabels=mutation_values, cmap="magma")
plt.title("Heatmap: Best Fitness vs Crossover Rate")
plt.xlabel("Crossover Rate")
plt.ylabel("Mutation Rate")
plt.show()



# RUN ONCE for original 3 graphs
best, best_list, avg_list, hist = run_ga(0.05, 0.8)

# 1) Convergence curve
plt.plot(best_list)
plt.title("Convergence Curve")
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.show()

# 2) Histogram of ECU selection
plt.bar(ECUs, hist)
plt.title("ECU Selection Frequency")
plt.xticks(rotation=45)
plt.ylabel("Times Selected")
plt.show()

# 3) Average vs Best Fitness
plt.plot(best_list, label="Best")
plt.plot(avg_list, label="Average")
plt.title("Average vs Best Fitness")
plt.legend()
plt.show()
