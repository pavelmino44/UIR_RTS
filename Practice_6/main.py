"""Практическая работа № 6. Максимизация отрицательной функции Химмельблау.

Один файл содержит алгоритм, серию экспериментов и все рисунки отчёта.

Установка: python -m pip install numpy matplotlib
Запуск всего отчёта: python main.py
Показать те же рисунки в окнах: python main.py --show
Только стандартный запуск: python main.py --mode single
Только серия экспериментов: python main.py --mode experiments
Перестроить графики без расчётов: python main.py --replot --show

Рядом со скриптом создаются images/ и results/. Для отчёта используются
стандартные параметры: seed=42 для рисунков 1–2, seed=0 для рисунка 3,
240 запусков с seed 0…4 для рисунка 4. Дополнительные скрипты не нужны.
Требования: Python >= 3.9, NumPy >= 1.23, Matplotlib >= 3.5.
"""

import argparse
import csv
from collections import defaultdict
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


BOUNDS = (-5.0, 5.0)
POPULATION_SIZE = 100
MAX_GENERATIONS = 100
NO_IMPROVE_LIMIT = 20
CROSSOVER_PROB = 0.9
MUTATION_PROB_START = 0.2
MUTATION_PROB_END = 0.01
SIGMA = 0.5
ELITE_RATE = 0.05


def fitness(x, y):
    return -((x**2 + y - 11)**2) - ((x + y**2 - 7)**2)


def arithmetic_crossover(parent1, parent2):
    alpha = np.random.uniform(0.2, 0.8)
    child = alpha * parent1 + (1 - alpha) * parent2
    return child


def get_elite(population, fitness_values):
    elite_count = max(1, int(len(population) * ELITE_RATE))
    elite_indices = np.argsort(fitness_values)[-elite_count:]
    return population[elite_indices].copy()


# Уточнённые координаты нужны для корректного расчёта малых расстояний.
# Их можно проверить подстановкой в два уравнения внутри fitness.
KNOWN_MAXIMA = np.array([
    [3.0, 2.0],
    [-2.805118086952745, 3.131312518250573],
    [-3.779310253377747, -3.283185991286170],
    [3.584428340330492, -1.848126526964403],
])


def create_population(size):
    """Вещественное кодирование: массив размера (size, 2)."""
    return np.random.uniform(*BOUNDS, size=(size, 2))


def _fitness_chunk(population):
    """Отдельная функция верхнего уровня доступна дочерним процессам."""
    return fitness(population[:, 0], population[:, 1])


def evaluate_population(population, pool=None):
    """Векторная либо многопроцессорная оценка целевой функции."""
    if pool is None:
        return _fitness_chunk(population)
    chunks = [c for c in np.array_split(population, pool._processes) if len(c)]
    return np.concatenate(pool.map(_fitness_chunk, chunks))


def tournament_selection(population, fitness_values, tournament_size=3):
    indices = np.random.choice(len(population), tournament_size, replace=False)
    winner = indices[np.argmax(fitness_values[indices])]
    return population[winner].copy()


def roulette_probabilities(fitness_values):
    """Сдвиг отрицательных значений в положительную область."""
    shifted = fitness_values - np.min(fitness_values)
    scale = np.max(shifted)
    if scale == 0:
        return np.full(len(shifted), 1.0 / len(shifted))
    weights = shifted / scale + 1e-12
    return weights / np.sum(weights)


def roulette_selection(population, fitness_values, probabilities=None):
    if probabilities is None:
        probabilities = roulette_probabilities(fitness_values)
    index = np.random.choice(len(population), p=probabilities)
    return population[index].copy()


def blx_alpha_crossover(parent1, parent2, alpha=0.5):
    low = np.minimum(parent1, parent2)
    high = np.maximum(parent1, parent2)
    span = high - low
    return np.random.uniform(low - alpha * span, high + alpha * span)


def gaussian_mutation(individual, probability, sigma):
    """Независимая вероятность мутации для каждой из двух координат."""
    child = individual.copy()
    mask = np.random.random(2) < probability
    child[mask] += np.random.normal(0.0, sigma, size=np.count_nonzero(mask))
    return child


def repair_bounds(individual):
    outside = bool(np.any((individual < BOUNDS[0]) | (individual > BOUNDS[1])))
    return np.clip(individual, *BOUNDS), outside


def penalize_fitness(values, boundary_flags):
    """Ухудшение на 10%: для отрицательного f это 1.1*f, а не 0.9*f."""
    return np.where(boundary_flags, values - 0.1 * np.abs(values), values)


def population_diversity(population):
    """Среднее евклидово расстояние по всем неупорядоченным парам i < j."""
    i, j = np.triu_indices(len(population), k=1)
    return float(np.mean(np.linalg.norm(population[i] - population[j], axis=1)))


def mutation_probability(generation, max_generations):
    progress = generation / max(1, max_generations - 1)
    return MUTATION_PROB_START + progress * (MUTATION_PROB_END - MUTATION_PROB_START)


def nearest_maximum(point):
    distances = np.linalg.norm(KNOWN_MAXIMA - point, axis=1)
    index = int(np.argmin(distances))
    return index, float(distances[index])


def run_genetic_algorithm(selection_type='tournament', crossover_type='blx', *,
                          population_size=POPULATION_SIZE,
                          max_generations=MAX_GENERATIONS,
                          crossover_prob=CROSSOVER_PROB, seed=42,
                          adaptive=False, diversity_threshold=0.5,
                          sigma_multiplier=2.0, target_tolerance=1e-8,
                          workers=1, return_details=False):
    """По умолчанию возвращает пять значений, как заготовка методички.

    generation=0 соответствует исходной оценённой популяции. Вероятность
    мутации в строке истории используется при создании следующего поколения.
    Ранний выход возможен по точности или 20 поколениям без улучшения >1e-12.
    """
    if selection_type not in ('tournament', 'roulette'):
        raise ValueError('Неизвестный метод селекции')
    if crossover_type not in ('arithmetic', 'blx'):
        raise ValueError('Неизвестный метод кроссовера')
    if population_size < 3 or max_generations < 1 or workers < 1:
        raise ValueError('Нужно population_size >= 3, max_generations >= 1, workers >= 1')
    if not 0 <= crossover_prob <= 1:
        raise ValueError('Вероятность кроссовера должна лежать в [0, 1]')
    if diversity_threshold < 0 or sigma_multiplier < 1 or target_tolerance < 0:
        raise ValueError('Неверные параметры адаптации или точности')

    np.random.seed(seed)
    start = time.perf_counter()
    population = create_population(population_size)
    boundary_flags = np.zeros(population_size, dtype=bool)
    best_history = []
    avg_history = []
    history = []
    best_individual = None
    best_value = -np.inf
    best_raw_value = -np.inf
    significant_best = -np.inf
    no_improve = 0
    evaluations = 0
    stop_reason = 'max_generations'
    pool = mp.get_context('spawn').Pool(workers) if workers > 1 else None
    try:
        for generation in range(max_generations):
            raw_values = evaluate_population(population, pool)
            evaluations += len(population)
            fitness_values = penalize_fitness(raw_values, boundary_flags)
            best_index = int(np.argmax(fitness_values))
            current_best = float(fitness_values[best_index])
            if current_best > best_value:
                best_value = current_best
                best_raw_value = float(raw_values[best_index])
                best_individual = population[best_index].copy()
            if best_value > significant_best + 1e-12:
                significant_best = best_value
                no_improve = 0
            else:
                no_improve += 1

            diversity = population_diversity(population)
            probability = mutation_probability(generation, max_generations)
            # При низком разнообразии sigma=1.0, иначе исходное sigma=0.5.
            # Это переключение без накопления множителя от поколения к поколению.
            sigma = SIGMA * sigma_multiplier if adaptive and diversity < diversity_threshold else SIGMA
            best_history.append(current_best)
            avg_history.append(float(np.mean(fitness_values)))
            history.append(dict(generation=generation, max_fitness=current_best,
                                avg_fitness=avg_history[-1], mutation_prob=probability,
                                diversity=diversity, sigma=sigma,
                                boundary_count=int(np.sum(boundary_flags))))

            if best_value >= -target_tolerance:
                stop_reason = 'target_tolerance'
                break
            if no_improve >= NO_IMPROVE_LIMIT:
                stop_reason = 'no_improvement'
                break
            if generation == max_generations - 1:
                break  # Последняя популяция действительно оценена и есть в истории.

            elite = get_elite(population, fitness_values)
            elite_indices = np.argsort(fitness_values)[-len(elite):]
            next_population = list(elite)
            next_flags = list(boundary_flags[elite_indices])
            probabilities = roulette_probabilities(fitness_values) if selection_type == 'roulette' else None
            while len(next_population) < population_size:
                if selection_type == 'tournament':
                    parent1 = tournament_selection(population, fitness_values)
                    parent2 = tournament_selection(population, fitness_values)
                else:
                    parent1 = roulette_selection(population, fitness_values, probabilities)
                    parent2 = roulette_selection(population, fitness_values, probabilities)
                if np.random.random() < crossover_prob:
                    child = (arithmetic_crossover(parent1, parent2)
                             if crossover_type == 'arithmetic'
                             else blx_alpha_crossover(parent1, parent2))
                else:
                    child = parent1.copy()
                child, crossed = repair_bounds(child)
                child = gaussian_mutation(child, probability, sigma)
                child, mutated_outside = repair_bounds(child)
                next_population.append(child)
                next_flags.append(crossed or mutated_outside)
            population = np.asarray(next_population)
            boundary_flags = np.asarray(next_flags, dtype=bool)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    elapsed = time.perf_counter() - start
    maximum_index, distance = nearest_maximum(best_individual)
    details = dict(seed=seed, population_size=population_size,
                   crossover_prob=crossover_prob, selection=selection_type,
                   crossover=crossover_type, adaptive=adaptive, workers=workers,
                   best_x=float(best_individual[0]), best_y=float(best_individual[1]),
                   best_fitness=best_value, raw_fitness=best_raw_value,
                   nearest_maximum=maximum_index + 1, distance=distance,
                   generations=len(history), transitions=len(history) - 1,
                   evaluations=evaluations, elapsed_seconds=elapsed,
                   stop_reason=stop_reason, success=distance <= 1e-3)
    if return_details:
        return details, history, population
    return best_individual, best_value, best_history, avg_history, population


def configure_plotting():
    """Единый стиль для сохранённых рисунков и интерактивных окон."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 12,
        'axes.titlesize': 13, 'legend.fontsize': 10,
        'axes.labelsize': 12, 'savefig.dpi': 240,
    })


def plot_fitness_history(best_history, avg_history, generations=None):
    """Рисунок 1 отчёта: две вертикальные панели. Возвращает Figure."""
    if generations is None:
        generations = np.arange(len(best_history))
    best = np.asarray(best_history, dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(8, 7.2), layout='constrained')
    axes[0].plot(generations, best, label='Максимальный fitness', lw=2)
    axes[0].plot(generations, avg_history, label='Средний fitness', lw=2)
    axes[0].set(xlabel='Номер поколения g', ylabel='Fitness',
                title='Динамика оценок популяции')
    axes[0].legend(loc='lower right')
    axes[1].semilogy(generations, np.maximum(-best, 1e-16), lw=2,
                    label='Разрыв до максимума: −Fmax')
    axes[1].axhline(1e-8, color='tab:red', ls='--', label='Порог остановки 10⁻⁸')
    axes[1].set(xlabel='Номер поколения g', ylabel='−Fmax',
                title='Точность лучшего решения')
    axes[1].legend()
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def plot_final_population(population, best_point=None):
    """Рисунок 2 отчёта: контуры, популяция и четыре известных максимума."""
    axis = np.linspace(*BOUNDS, 500)
    x, y = np.meshgrid(axis, axis)
    fig, ax = plt.subplots(figsize=(7.8, 7), layout='constrained')
    contours = ax.contour(
        x, y, fitness(x, y), levels=[-1000, -500, -200, -100, -50, -10, -1],
        colors='#65839a', linewidths=1.1)
    ax.clabel(contours, fontsize=9, inline=True)
    ax.scatter(population[:, 0], population[:, 1], s=20, alpha=0.55,
               color='tab:blue', label='Последняя популяция')
    ax.scatter(KNOWN_MAXIMA[:, 0], KNOWN_MAXIMA[:, 1], marker='*', s=170,
               color='tab:red', label='Известные максимумы', zorder=4)
    if best_point is not None:
        ax.scatter(*best_point, marker='x', s=120, lw=2, color='black',
                   label='Найденное решение', zorder=5)
    for i, (a, b) in enumerate(KNOWN_MAXIMA, 1):
        ax.annotate(f'M{i}', (a, b), xytext=(7, 8),
                    textcoords='offset points', fontsize=11)
    ax.set(xlabel='x', ylabel='y', xlim=BOUNDS, ylim=BOUNDS, aspect='equal')
    ax.legend(loc='upper left', framealpha=0.95)
    ax.grid(True, alpha=0.15)
    return fig


def plot_mutation_adaptation(histories_by_mode):
    """Рисунок 3: fitness, разнообразие и sigma для одинакового seed.

    histories_by_mode — словарь {False: обычная история, True: адаптивная}.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8, 8.5), layout='constrained')
    for adaptive, label, color in (
            (False, 'Обычная мутация', 'tab:blue'),
            (True, 'Адаптивная мутация', 'tab:orange')):
        history = histories_by_mode[adaptive]
        generations = [int(row['generation']) for row in history]
        best = np.asarray([float(row['max_fitness']) for row in history])
        axes[0].semilogy(generations, np.maximum(-best, 1e-16),
                        label=label, color=color, lw=2)
        axes[1].plot(generations, [float(row['diversity']) for row in history],
                     label=label, color=color, lw=2)
        axes[2].step(generations, [float(row['sigma']) for row in history],
                     where='post', label=label, color=color, lw=2)
    axes[0].set(ylabel='−Fmax')
    axes[0].legend()
    axes[1].axhline(0.5, ls='--', color='tab:red', label='Порог D = 0.5')
    axes[1].set(ylabel='Разнообразие D')
    axes[1].legend()
    axes[2].set(ylabel='σ', xlabel='Номер поколения g', ylim=(0.4, 1.1))
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def plot_mutation_comparison(rows):
    """Рисунок 4: распределения результатов всех 240 экспериментов."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout='constrained')
    for ax, metric, ylabel in zip(
            axes, ['distance', 'generations'],
            ['Расстояние до ближайшего максимума', 'Число оценённых популяций G']):
        data = [[float(row[metric]) for row in rows if row['adaptive'] == mode]
                for mode in (False, True)]
        boxes = ax.boxplot(
            data, patch_artist=True,
            flierprops={'markersize': 3, 'markeredgecolor': '#555555'})
        # Подписи отдельно: совместимо с версиями до появления tick_labels.
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Обычная', 'Адаптивная'])
        for box, color in zip(boxes['boxes'], ['#acd3ef', '#f9cc9d']):
            box.set_facecolor(color)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Режим мутации')
        ax.grid(True, alpha=0.25)
        if metric == 'distance':
            ax.set_yscale('log')
    return fig


def save_figure(figure, path, show=False):
    """Один и тот же объект сохраняется в PNG и, при --show, показывается."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    if not show:
        plt.close(figure)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_results(details, history, population, output_dir, images_dir, show=False):
    """Сохраняет данные стандартного запуска и рисунки 1 и 2 отчёта."""
    output_dir = Path(output_dir)
    images_dir = Path(images_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'result.json').write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding='utf-8')
    write_csv(output_dir / 'history.csv', history)
    write_csv(output_dir / 'population.csv',
              [dict(x=float(x), y=float(y)) for x, y in population])
    figure = plot_fitness_history(
        [h['max_fitness'] for h in history], [h['avg_fitness'] for h in history],
        [h['generation'] for h in history])
    save_figure(figure, images_dir / 'fitness_history.png', show)
    figure = plot_final_population(population, (details['best_x'], details['best_y']))
    save_figure(figure, images_dir / 'final_population.png', show)


def summarize(rows):
    """Средние и выборочные стандартные отклонения по повторным запускам."""
    groups = defaultdict(list)
    keys = ('population_size', 'crossover_prob', 'selection', 'crossover', 'adaptive')
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    summary = []
    for key, group in groups.items():
        row = dict(zip(keys, key))
        row['runs'] = len(group)
        row['success_rate'] = float(np.mean([r['success'] for r in group]))
        row['best_fitness'] = max(r['best_fitness'] for r in group)
        for metric in ('best_fitness', 'distance', 'generations',
                       'elapsed_seconds', 'evaluations'):
            values = [r[metric] for r in group]
            row[f'{metric}_mean'] = float(np.mean(values))
            row[f'{metric}_std'] = (float(np.std(values, ddof=1))
                                    if len(values) > 1 else 0.0)
        summary.append(row)
    return summary


def select_adaptation_histories(rows, histories, seed):
    """Выбирает пару из серии: N=100, pc=0.9, турнир, BLX, один seed."""
    selected = {}
    for adaptive in (False, True):
        run = next(row for row in rows
                   if row['population_size'] == 100
                   and row['crossover_prob'] == 0.9
                   and row['selection'] == 'tournament'
                   and row['crossover'] == 'blx'
                   and row['seed'] == seed
                   and row['adaptive'] == adaptive)
        selected[adaptive] = [h for h in histories if h['run_id'] == run['run_id']]
    return selected


def run_experiments(output_dir, images_dir, repeats=5, first_seed=0,
                    workers=1, show=False):
    """Выполняет 24 настройки × 2 режима × repeats и строит рисунки 3 и 4."""
    if repeats < 1:
        raise ValueError('Число повторов должно быть положительным')
    output_dir = Path(output_dir)
    images_dir = Path(images_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, histories = [], []
    settings = list(product(
        (50, 100, 200), (0.7, 0.9), ('tournament', 'roulette'),
        ('arithmetic', 'blx'), (False, True)))
    for index, (size, probability, selection, crossover, adaptive) in enumerate(settings):
        for seed in range(first_seed, first_seed + repeats):
            details, history, _ = run_genetic_algorithm(
                selection, crossover, population_size=size, crossover_prob=probability,
                adaptive=adaptive, seed=seed, workers=workers, return_details=True)
            details['run_id'] = len(rows) + 1
            rows.append(details)
            histories.extend(dict(run_id=details['run_id'], **h) for h in history)
        print(f'{index + 1}/{len(settings)}: N={size}, pc={probability}, '
              f'{selection}, {crossover}, adaptive={adaptive}', flush=True)
    summary = summarize(rows)
    write_csv(output_dir / 'runs.csv', rows)
    write_csv(output_dir / 'summary.csv', summary)
    write_csv(output_dir / 'all_histories.csv', histories)
    metadata = dict(
        repeats=repeats, seeds=list(range(first_seed, first_seed + repeats)),
        runs=len(rows), parameter_combinations=24, mutation_modes=2,
        workers=workers, success_distance=1e-3, target_fitness_gap=1e-8,
        max_generations=MAX_GENERATIONS, no_improve_limit=NO_IMPROVE_LIMIT,
        diversity_threshold=0.5, adaptive_sigma_multiplier=2.0,
        adaptation_example_seed=first_seed,
        numpy_version=np.__version__, matplotlib_version=plt.matplotlib.__version__)
    (output_dir / 'metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    selected = select_adaptation_histories(rows, histories, first_seed)
    save_figure(plot_mutation_adaptation(selected),
                images_dir / 'mutation_adaptation.png', show)
    save_figure(plot_mutation_comparison(rows),
                images_dir / 'mutation_comparison.png', show)
    print(f'Готово: {len(rows)} запусков, {len(summary)} строк сводки.', flush=True)
    return rows, histories, summary


def read_csv(path):
    """Читает CSV программы с восстановлением чисел и логических значений."""
    with Path(path).open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key, value in row.items():
            if value in ('True', 'False'):
                row[key] = value == 'True'
            else:
                try:
                    row[key] = json.loads(value)
                except json.JSONDecodeError:
                    pass
    return rows


def replot_results(root, mode='all', show=False):
    """Восстанавливает рисунки из CSV/JSON, не запуская алгоритм заново."""
    root = Path(root)
    single_dir = root / 'results' / 'single'
    experiments_dir = root / 'results' / 'experiments'
    images_dir = root / 'images'
    required = []
    if mode in ('all', 'single'):
        required += [single_dir / name for name in
                     ('result.json', 'history.csv', 'population.csv')]
    if mode in ('all', 'experiments'):
        required += [experiments_dir / name for name in
                     ('runs.csv', 'all_histories.csv', 'metadata.json')]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            'Для --replot не найдены сохранённые результаты:\n' + '\n'.join(missing))
    if mode in ('all', 'single'):
        details = json.loads((single_dir / 'result.json').read_text(encoding='utf-8'))
        history = read_csv(single_dir / 'history.csv')
        population = np.asarray([[r['x'], r['y']]
                                 for r in read_csv(single_dir / 'population.csv')])
        save_figure(plot_fitness_history(
            [r['max_fitness'] for r in history],
            [r['avg_fitness'] for r in history],
            [r['generation'] for r in history]),
            images_dir / 'fitness_history.png', show)
        save_figure(plot_final_population(
            population, (details['best_x'], details['best_y'])),
            images_dir / 'final_population.png', show)
    if mode in ('all', 'experiments'):
        rows = read_csv(experiments_dir / 'runs.csv')
        histories = read_csv(experiments_dir / 'all_histories.csv')
        metadata = json.loads(
            (experiments_dir / 'metadata.json').read_text(encoding='utf-8'))
        seed = metadata.get('adaptation_example_seed', metadata.get('seeds', [0])[0])
        selected = select_adaptation_histories(rows, histories, seed)
        save_figure(plot_mutation_adaptation(selected),
                    images_dir / 'mutation_adaptation.png', show)
        save_figure(plot_mutation_comparison(rows),
                    images_dir / 'mutation_comparison.png', show)
    print('Графики построены по сохранённым данным; расчёты не повторялись.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['all', 'single', 'experiments'], default='all',
                        help='all: весь отчёт; single: рисунки 1–2; experiments: рисунки 3–4')
    parser.add_argument('--selection', choices=['tournament', 'roulette'], default='tournament')
    parser.add_argument('--crossover', choices=['arithmetic', 'blx'], default='blx')
    parser.add_argument('--population', type=int, default=POPULATION_SIZE)
    parser.add_argument('--generations', type=int, default=MAX_GENERATIONS)
    parser.add_argument('--crossover-prob', type=float, default=CROSSOVER_PROB)
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed отдельного стандартного запуска')
    parser.add_argument('--adaptive', action='store_true', help='Адаптация в отдельном запуске')
    parser.add_argument('--repeats', type=int, default=5,
                        help='Повторы каждой настройки в сравнительной серии')
    parser.add_argument('--experiment-seed', type=int, default=0,
                        help='Первый seed серии; также seed рисунка адаптации')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent,
                        help='Папка, внутри которой создаются results и images')
    parser.add_argument('--show', action='store_true', help='Также открыть те же графики в окнах')
    parser.add_argument('--replot', action='store_true',
                        help='Построить графики из results без повторных расчётов')
    args = parser.parse_args()
    if args.repeats < 1 or args.workers < 1 or args.seed < 0 or args.experiment_seed < 0:
        parser.error('Число повторов/процессов должно быть >= 1, seed должен быть >= 0')
    if not args.show:
        plt.switch_backend('Agg')
    configure_plotting()
    root = args.output.resolve()
    images_dir = root / 'images'
    if args.replot:
        try:
            replot_results(root, args.mode, args.show)
        except FileNotFoundError as error:
            parser.error(str(error))
    if not args.replot and args.mode in ('all', 'single'):
        details, history, population = run_genetic_algorithm(
            args.selection, args.crossover, population_size=args.population,
            max_generations=args.generations, crossover_prob=args.crossover_prob,
            seed=args.seed, adaptive=args.adaptive, workers=args.workers,
            return_details=True)
        save_results(details, history, population, root / 'results' / 'single',
                     images_dir, args.show)
        print(json.dumps(details, indent=2, ensure_ascii=False), flush=True)
    if not args.replot and args.mode in ('all', 'experiments'):
        run_experiments(root / 'results' / 'experiments', images_dir,
                        args.repeats, args.experiment_seed, args.workers, args.show)
    print(f'Результаты: {root / "results"}', flush=True)
    print(f'Рисунки: {images_dir}', flush=True)
    if args.show:
        plt.show()


if __name__ == '__main__':
    mp.freeze_support()
    main()
