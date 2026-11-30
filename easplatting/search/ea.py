import copy

import numpy as np

from easplatting.pruning.fitness import Individual


def evolutionary_algorithm(
    fitness_function=None,
    total_generations=100,
    num_parents=10,
    num_children=10,
    genome_length=3,
    mutation_size=0.1,
    tournament_size=4,
    num_tournament_winners=2,
    crossover_rate=0.0,
    self_adaptive=False,
    final_mutation_size=None,
):

    # initialize record keeping
    solution = None  # best individual so far
    solution_fitness = -99999999
    fitness_over_time = np.zeros(total_generations)
    solutions_over_time = np.zeros((total_generations, genome_length))

    # what's kept as fraction
    kept_over_time = np.zeros(total_generations)

    psnr_over_time = np.zeros(total_generations)
    diversity_over_time = np.zeros(total_generations)

    # the initialization procedure
    population = []
    for i in range(num_parents):
        population.append(Individual(fitness_function, genome_length))
        population[i].mutation_size = mutation_size

    # get population fitness
    for i in range(len(population)):
        population[i].eval_fitness()

    for generation_num in range(total_generations):
        # the modification procedure
        new_children = []
        while len(new_children) < num_children:
            # inheritance
            parent1 = np.random.choice(population)
            child1 = copy.copy(parent1)  # shallow: mutation assigns a new genome array

            # uniform crossover: each gene comes from one of two parents
            if crossover_rate > 0 and np.random.rand() < crossover_rate:
                parent2 = np.random.choice(population)
                from_parent2 = np.random.rand(genome_length) < 0.5
                child1.genome = np.where(from_parent2, parent2.genome, parent1.genome)
                child1.mutation_size = np.sqrt(
                    parent1.mutation_size * parent2.mutation_size
                )

            # self adaptation: the step size is inherited and mutates too
            if self_adaptive:
                child1.mutation_size = np.clip(
                    child1.mutation_size
                    * np.exp(np.random.randn() / np.sqrt(genome_length)),
                    0.001,
                    0.5,
                )

            # decay: the step size shrinks smoothly to its final value
            if final_mutation_size is not None:
                progress = generation_num / max(total_generations - 1, 1)
                shrink = (final_mutation_size / mutation_size) ** progress
                child1.mutation_size = mutation_size * shrink

            # mutation
            child1.genome = np.clip(
                child1.genome
                + (np.random.rand(genome_length) * 2 - 1) * child1.mutation_size,
                0,
                1,
            )
            new_children.append(child1)

        # the assessment procedure
        for i in range(len(new_children)):
            new_children[i].eval_fitness()

        # selection procedure
        population += new_children
        population = sorted(
            population, key=lambda individual: individual.fitness, reverse=True
        )

        # tournament selection
        new_population = []
        new_population.append(population[0])
        while len(new_population) < num_parents:
            tournament = np.random.choice(
                population, size=tournament_size, replace=False
            )
            tournament = sorted(
                tournament, key=lambda individual: individual.fitness, reverse=True
            )
            new_population.extend(tournament[:num_tournament_winners])
        population = new_population[:num_parents]

        # record keeping
        if population[0].fitness > solution_fitness:
            solution = population[0]
            solution_fitness = solution.fitness
        fitness_over_time[generation_num] = solution_fitness
        solutions_over_time[generation_num] = solution.genome
        kept_over_time[generation_num] = solution.kept
        psnr_over_time[generation_num] = solution.psnr

        # diversity - average std of gene
        diversity_over_time[generation_num] = np.mean(
            np.std([individual.genome for individual in population], axis=0)
        )

    return (
        fitness_over_time,
        solutions_over_time,
        kept_over_time,
        psnr_over_time,
        diversity_over_time,
    )
