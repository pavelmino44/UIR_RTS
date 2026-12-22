"""Практическое занятие № 7. Обратная кинематика 7R-манипулятора.

Зависимости: numpy, matplotlib. Запуск симуляции: python main.py.
Все режимы: python main.py --help.
Длины и координаты задаются в метрах, углы в вычислениях — в радианах.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox


METHOD_NAMES = {
    "transpose": "Трансп. Якобиан",
    "pinv": "Псевдообратная",
    "fabrik": "FABRIK + ориентация",
}
METHOD_COLORS = dict(zip(METHOD_NAMES, ("tab:blue", "tab:orange", "tab:green")))
DEFAULT_LENGTHS = (.37, .31, .28, .24, .20, .15, .12)
START = np.deg2rad([18, -30, 25, 40, -32, 24, 17])
ORIENTATION_WEIGHT = 0.35
SIMULATION_TOLERANCE = 3e-4


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def orientation_difference(target, current):
    """Вектор поворота log(R_target R_current.T) в мировой системе."""
    delta = target @ current.T
    sine_axis = np.array([
        delta[2, 1] - delta[1, 2],
        delta[0, 2] - delta[2, 0],
        delta[1, 0] - delta[0, 1],
    ]) / 2
    sine = np.linalg.norm(sine_axis)
    cosine = np.clip((np.trace(delta) - 1) / 2, -1, 1)
    angle = np.arctan2(sine, cosine)
    if cosine > 0 and sine < 1e-10:
        return sine_axis
    if cosine < 0 and sine < 1e-6:
        _, axes = np.linalg.eigh((delta + delta.T) / 2)
        axis = axes[:, -1]
        if np.dot(axis, sine_axis) < 0:
            axis = -axis
        return angle * axis
    return (angle / sine) * sine_axis


def rotation_from_vector(vector):
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3) + skew(vector)
    axis_matrix = skew(vector / angle)
    return (np.eye(3) + np.sin(angle) * axis_matrix
            + (1 - np.cos(angle)) * (axis_matrix @ axis_matrix))


def unit(vector, fallback):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-12 else fallback


@dataclass
class Sphere:
    center: np.ndarray
    radius: float


@dataclass
class IKResult:
    angles: np.ndarray
    position_error: float
    orientation_error: float
    iterations: int
    elapsed: float
    success: bool
    status: str
    errors: np.ndarray
    steps: np.ndarray
    collision_rejections: int = 0


class RobotManipulator:
    """Семь вращательных сочленений, классическая конвенция DH."""

    def __init__(self, lengths=DEFAULT_LENGTHS):
        self.lengths = np.array(lengths, dtype=float, copy=True)
        if self.lengths.shape != (7,) or not np.all(
            np.isfinite(self.lengths) & (self.lengths >= .1) & (self.lengths <= 1.)
        ):
            raise ValueError("Нужно семь длин в диапазоне от 0,1 до 1,0 м.")
        self.num_joints = 7
        twists = np.deg2rad([90, -90, 90, -90, 90, -90, 0])
        self.dh_params = np.column_stack((self.lengths, twists, np.zeros((7, 2))))
        self.joint_limits = np.deg2rad([
            [-170, 170], [-120, 120], [-170, 170], [-135, 135],
            [-170, 170], [-120, 120], [-175, 175],
        ])
        self.link_radius = .025
        self.cos_alpha = np.cos(twists)
        self.sin_alpha = np.sin(twists)
        self.left_links, self.right_links = np.triu_indices(7, k=1)
        neighbors = self.right_links == self.left_links + 1
        # У соседних звеньев общий шарнир. Сравниваем части звеньев
        # за пределами его окрестности радиусом 3 радиуса звена.
        joint_zone = 3 * self.link_radius
        self.left_trim = np.where(neighbors, joint_zone / self.lengths[self.left_links], 0.)
        self.right_trim = np.where(neighbors, joint_zone / self.lengths[self.right_links], 0.)
        self.lever_bounds = np.cumsum(self.lengths[::-1])[::-1]
        # Для расстояния между звеньями повороты общих предков не важны.
        cumulative = np.r_[0., np.cumsum(self.lengths)]
        joints = np.arange(7)
        self.pair_levers = np.where(
            (joints > self.left_links[:, None]) & (joints <= self.right_links[:, None]),
            cumulative[self.right_links[:, None] + 1] - cumulative[joints], 0.,
        )

    @staticmethod
    def dh_transform(a, cos_alpha, sin_alpha, d, theta):
        ct, st = np.cos(theta), np.sin(theta)
        return np.array([
            [ct, -st * cos_alpha, st * sin_alpha, a * ct],
            [st, ct * cos_alpha, -ct * sin_alpha, a * st],
            [0., sin_alpha, cos_alpha, d],
            [0., 0., 0., 1.],
        ])

    def forward_kinematics(self, angles):
        transforms = np.empty((8, 4, 4))
        transforms[0] = np.eye(4)
        for i, (a, _, d, theta_base) in enumerate(self.dh_params):
            transform = self.dh_transform(
                a, self.cos_alpha[i], self.sin_alpha[i], d, theta_base + angles[i]
            )
            transforms[i + 1] = transforms[i] @ transform
        return transforms[-1], transforms[:, :3, 3], transforms

    def get_position_orientation(self, angles):
        end, _, _ = self.forward_kinematics(angles)
        return end[:3, 3], end[:3, :3]

    def apply_joint_limits(self, angles):
        return np.clip(angles, self.joint_limits[:, 0], self.joint_limits[:, 1])

    def jacobian(self, angles, transforms=None):
        """Jv_i = z_(i-1) × (p_end - p_(i-1)), Jw_i = z_(i-1)."""
        if transforms is None:
            _, _, transforms = self.forward_kinematics(angles)
        axes = transforms[:-1, :3, 2]
        arms = transforms[-1, :3, 3] - transforms[:-1, :3, 3]
        return np.vstack((np.cross(axes, arms).T, axes.T))

    def self_clearances(self, points):
        """Зазоры между капсулами всех пар звеньев, в метрах."""
        left, right = self.left_links, self.right_links
        a = points[left]
        b = points[left + 1] + self.left_trim[:, None] * (a - points[left + 1])
        d = points[right + 1]
        c = points[right] + self.right_trim[:, None] * (d - points[right])
        u, v, w = b - a, d - c, a - c
        uu = np.einsum("ij,ij->i", u, u)
        vv = np.einsum("ij,ij->i", v, v)
        uv = np.einsum("ij,ij->i", u, v)
        uw = np.einsum("ij,ij->i", u, w)
        vw = np.einsum("ij,ij->i", v, w)

        # Минимум на границе квадрата параметров: конец одного
        # отрезка и его проекция на другой отрезок.
        t0 = np.clip(vw / vv, 0, 1)
        t1 = np.clip((vw + uv) / vv, 0, 1)
        s0 = np.clip(-uw / uu, 0, 1)
        s1 = np.clip((uv - uw) / uu, 0, 1)
        vectors = np.stack((w - t0[:, None] * v, w + u - t1[:, None] * v,
                            w + s0[:, None] * u, w + s1[:, None] * u - v))
        boundary = np.min(np.einsum("kij,kij->ki", vectors, vectors), axis=0)

        # Внутренний минимум существует для непараллельных осевых прямых.
        cross = np.cross(u, v)
        determinant = np.einsum("ij,ij->i", cross, cross)
        nonparallel = determinant > 1e-14 * uu * vv
        denominator = np.where(nonparallel, determinant, 1.)
        s = (uv * vw - vv * uw) / denominator
        t = (uu * vw - uv * uw) / denominator
        interior = nonparallel & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
        offset = w + s[:, None] * u - t[:, None] * v
        squared = np.where(interior, np.einsum("ij,ij->i", offset, offset), boundary)
        return np.sqrt(np.minimum(squared, boundary)) - 2 * self.link_radius

    def clearance(self, points, obstacles):
        """Минимальный зазор между капсулами звеньев и сферами."""
        start = points[:-1]
        edges = points[1:] - start
        squared_lengths = np.sum(edges * edges, axis=1)
        clearance = np.inf
        for sphere in obstacles:
            relative = sphere.center - start
            fraction = np.clip(np.sum(relative * edges, axis=1) / squared_lengths, 0, 1)
            closest = start + fraction[:, None] * edges
            distance = np.min(np.linalg.norm(closest - sphere.center, axis=1))
            clearance = min(clearance, distance - sphere.radius - self.link_radius)
        return clearance

    def motion_is_clear(self, before, after, obstacles=(), start_points=None):
        """Проверяет весь переход в углах, включая пространство между кадрами."""
        if (np.any(before < self.joint_limits[:, 0]) or np.any(before > self.joint_limits[:, 1])
                or np.any(after < self.joint_limits[:, 0]) or np.any(after > self.joint_limits[:, 1])):
            return False

        def gaps(points):
            return self.self_clearances(points), self.clearance(points, obstacles)

        def certified(clearances, travel):
            own, external = clearances
            return (np.all(own > self.pair_levers @ travel)
                    and external > np.dot(self.lever_bounds, travel))

        def check_interval(left, right, depth):
            middle = (left + right) / 2
            _, points, _ = self.forward_kinematics(middle)
            middle_gaps = gaps(points)
            if certified(middle_gaps, np.abs(right - left) / 2):
                return True
            if np.any(middle_gaps[0] <= 0) or middle_gaps[1] <= 0 or depth == 0:
                return False
            return (check_interval(left, middle, depth - 1)
                    and check_interval(middle, right, depth - 1))

        if start_points is None:
            start_points = self.forward_kinematics(before)[1]
        initial_gaps = gaps(start_points)
        if np.any(initial_gaps[0] <= 0) or initial_gaps[1] <= 0:
            return False
        if certified(initial_gaps, np.abs(after - before)):
            return True
        return check_interval(before, after, 12)

    def fabrik_sweep(self, target_pos, target_orient, positions):
        """Обратный геометрический проход и прямой проход с осями 7R."""
        points = positions.copy()
        points[-1] = target_pos
        last_direction = (target_orient[:, 0] if target_orient is not None
                          else unit(target_pos - points[-2], positions[-1] - positions[-2]))
        points[-2] = points[-1] - self.lengths[-1] * unit(
            last_direction, np.array([1., 0., 0.])
        )
        for i in range(5, -1, -1):
            fallback = (positions[i] - positions[i + 1]) / self.lengths[i]
            direction = unit(points[i] - points[i + 1], fallback)
            points[i] = points[i + 1] + self.lengths[i] * direction

        # Во время прямого прохода каждый сустав может повернуться только
        # вокруг своей оси z. Фактическая точка получается из DH-преобразования.
        fitted = np.empty(7)
        transform = np.eye(4)
        for i, (length, _, d, theta_base) in enumerate(self.dh_params):
            direction = transform[:3, :3].T @ (points[i + 1] - transform[:3, 3])
            if i == 6 and target_orient is not None:
                direction = transform[:3, :3].T @ target_orient[:, 0]
            if np.linalg.norm(direction[:2]) < 1e-12:
                direction = transform[:3, :3].T @ (positions[i + 1] - positions[i])
            angle = np.arctan2(direction[1], direction[0]) - theta_base
            fitted[i] = np.clip(angle, *self.joint_limits[i])
            transform = transform @ self.dh_transform(
                length, self.cos_alpha[i], self.sin_alpha[i], d, theta_base + fitted[i]
            )
        return fitted

    def solve(self, method, target_pos, target_orient=None, initial_angles=None, *,
              max_iter=500, tolerance=1e-4, orientation_tolerance=None,
              learning_rate=1.0, damping=.03, obstacles=()):
        """Общий критерий остановки для всех трёх методов."""
        if method not in METHOD_NAMES:
            raise ValueError(f"Неизвестный метод {method!r}")
        if (max_iter < 0 or tolerance <= 0 or learning_rate <= 0 or damping < 0
                or (orientation_tolerance is not None and orientation_tolerance <= 0)):
            raise ValueError("Проверьте параметры решателя.")
        target_pos = np.asarray(target_pos, dtype=float)
        if target_pos.shape != (3,) or not np.all(np.isfinite(target_pos)):
            raise ValueError("Цель должна содержать три конечные координаты.")
        if target_orient is not None:
            target_orient = np.asarray(target_orient, dtype=float)
            if (target_orient.shape != (3, 3) or not np.all(np.isfinite(target_orient))
                    or not np.allclose(target_orient.T @ target_orient, np.eye(3), atol=1e-8)
                    or not np.isclose(np.linalg.det(target_orient), 1.)):
                raise ValueError("Ориентация должна быть матрицей поворота 3 × 3.")
        orient_tol = tolerance if orientation_tolerance is None else orientation_tolerance
        initial = np.zeros(7) if initial_angles is None else np.asarray(initial_angles)
        if initial.shape != (7,) or not np.all(np.isfinite(initial)):
            raise ValueError("Начальная конфигурация должна содержать семь углов.")
        q = self.apply_joint_limits(initial)
        started = perf_counter()
        history, steps = [], []
        rejected = 0

        def evaluate(angles):
            end, points, transforms = self.forward_kinematics(angles)
            position = target_pos - end[:3, 3]
            rotation = (orientation_difference(target_orient, end[:3, :3])
                        if target_orient is not None else np.zeros(3))
            error = (np.r_[position, ORIENTATION_WEIGHT * rotation]
                     if target_orient is not None else position)
            return error, points, transforms, np.linalg.norm(position), np.linalg.norm(rotation)

        def weighted_jacobian(angles, pose):
            j = self.jacobian(angles, pose[2])
            if target_orient is None:
                return j[:3]
            j[3:] *= ORIENTATION_WEIGHT
            return j

        def pseudo_step(angles, pose, regularization):
            j = weighted_jacobian(angles, pose)
            u, singular, vt = np.linalg.svd(j, full_matrices=False)
            if regularization:
                gains = singular / (singular ** 2 + regularization ** 2)
            else:
                cutoff = np.finfo(float).eps * max(j.shape) * singular[0]
                gains = np.divide(1., singular, out=np.zeros_like(singular),
                                  where=singular > cutoff)
            return vt.T @ (gains * (u.T @ pose[0]))

        def improve(angles, pose, direction):
            nonlocal rejected
            peak = np.max(np.abs(direction))
            if peak < 1e-13:
                return None
            direction = direction * min(1., .35 / peak)
            cost = np.dot(pose[0], pose[0])
            for fraction in (1., .5, .25, .125, .0625, .03125, .015625):
                candidate = self.apply_joint_limits(angles + fraction * direction)
                trial = evaluate(candidate)
                if np.dot(trial[0], trial[0]) >= cost - 1e-21:
                    continue
                if not self.motion_is_clear(angles, candidate, obstacles, start_points=pose[1]):
                    rejected += 1
                    continue
                return candidate, trial
            return None

        pose = evaluate(q)
        history.append(pose[3:])
        if np.any(self.self_clearances(pose[1]) <= 0):
            status = "самопересечение в начальной конфигурации"
        elif self.clearance(pose[1], obstacles) <= 0:
            status = "препятствие в начальной конфигурации"
        elif np.linalg.norm(target_pos) > self.lengths.sum() + tolerance:
            status = "цель вне радиуса досягаемости"
        else:
            status = "достигнут лимит итераций"
            for _ in range(max_iter):
                if pose[3] <= tolerance and pose[4] <= orient_tol:
                    break
                previous = q.copy()
                previous_rejections = rejected
                if method == "transpose":
                    j = weighted_jacobian(q, pose)
                    gradient = j.T @ pose[0]
                    mapped = j @ gradient
                    denominator = np.dot(mapped, mapped)
                    scale = (np.dot(gradient, gradient) / denominator
                             if denominator > 1e-28 else 0.)
                    trial = improve(q, pose, learning_rate * scale * gradient)
                elif method == "pinv":
                    trial = improve(q, pose, pseudo_step(q, pose, damping))
                else:
                    fitted = self.fabrik_sweep(target_pos, target_orient, pose[1])
                    trial = improve(q, pose, fitted - q)
                    # Локальный шаг компенсирует потерю точности при проекции
                    # геометрического решения на оси суставов и уточняет ориентацию.
                    seed, seed_pose = trial if trial is not None else (q, pose)
                    refined = improve(seed, seed_pose, pseudo_step(seed, seed_pose, .04))
                    if refined is not None:
                        trial = refined
                if trial is None:
                    status = ("шаг заблокирован проверкой коллизий" if rejected > previous_rejections
                              else "локальная остановка")
                    break
                q, pose = trial
                steps.append(np.linalg.norm(q - previous))
                history.append(pose[3:])

            if pose[3] <= tolerance and pose[4] <= orient_tol:
                status = "цель достигнута"

        return IKResult(q, pose[3], pose[4], len(steps), perf_counter() - started,
                        status == "цель достигнута", status, np.asarray(history),
                        np.asarray(steps), rejected)


def plan_trajectory(robot, method, start, target_pos, target_orient, intermediate,
                    obstacles=(), tolerance=3e-4):
    """Линейные позиции и интерполяция поворота по кратчайшей дуге SO(3)."""
    start_pos, start_orient = robot.get_position_orientation(start)
    rotation = (orientation_difference(target_orient, start_orient)
                if target_orient is not None else None)
    fractions = np.linspace(0, 1, intermediate + 2)
    desired = start_pos + fractions[:, None] * (target_pos - start_pos)
    angles = [np.asarray(start, dtype=float)]
    results = []
    failed_at = None
    if not robot.motion_is_clear(angles[0], angles[0], obstacles):
        return desired, np.asarray(angles), results, 0
    for i, fraction in enumerate(fractions[1:], 1):
        orient = (rotation_from_vector(fraction * rotation) @ start_orient
                  if rotation is not None else None)
        result = robot.solve(method, desired[i], orient, angles[-1],
                             tolerance=tolerance, max_iter=1200, obstacles=obstacles)
        results.append(result)
        if not result.success or not robot.motion_is_clear(angles[-1], result.angles, obstacles):
            failed_at = i
            break
        angles.append(result.angles)
    return desired, np.asarray(angles), results, failed_at


def plan_simulation(robot, method, start, goal, orientation=None, obstacles=()):
    """Готовит и проверяет полное движение до запуска анимации."""
    tol = SIMULATION_TOLERANCE
    if np.linalg.norm(goal) > robot.lengths.sum() + tol:
        return None, None, "Цель вне радиуса досягаемости"
    if any(np.linalg.norm(goal - sphere.center) + tol <= sphere.radius + robot.link_radius
           for sphere in obstacles):
        return None, None, "Цель заблокирована сферой. Переместите цель или уберите препятствие"

    desired, angles, results, failed = plan_trajectory(
        robot, method, start, goal, orientation, intermediate=9, obstacles=obstacles, tolerance=tol
    )
    if failed is None:
        return desired, angles, "Движение по прямой"
    if failed == 0:
        return None, None, "Начальная конфигурация нарушает ограничения"

    # Если промежуточная поза недоступна на прямой, ищем допустимую
    # конечную конфигурацию тем же методом и строим путь в углах суставов.
    bend = np.deg2rad([0., -40., 35., 55., -30., 20., 0.])
    heading = np.arctan2(goal[1], goal[0])
    toward_goal = bend + np.array([heading, 0., 0., 0., 0., 0., 0.])
    seeds = (start, results[-1].angles, START, toward_goal,
             toward_goal - 2 * bend)
    best = results[-1]
    best_error = np.hypot(best.position_error, ORIENTATION_WEIGHT * best.orientation_error)
    blocked_path = False
    collision_rejections = sum(result.collision_rejections for result in results)
    for seed in seeds:
        result = robot.solve(method, goal, orientation, seed,
                             max_iter=5000 if method == "transpose" else 600,
                             tolerance=tol, obstacles=obstacles)
        collision_rejections += result.collision_rejections
        if result.success:
            if robot.motion_is_clear(start, result.angles, obstacles):
                prefix = angles[:1]
            elif robot.motion_is_clear(angles[-1], result.angles, obstacles):
                prefix = angles
            else:
                blocked_path = True
                continue
            time_points = np.linspace(0, 1, 11)
            progress = time_points ** 2 * (3 - 2 * time_points)
            tail = prefix[-1] + progress[1:, None] * (result.angles - prefix[-1])
            route = np.vstack((prefix, tail))
            positions = np.array([robot.get_position_orientation(q)[0] for q in route])
            return positions, np.asarray(route), "Движение по траектории суставов"
        error = np.hypot(result.position_error, ORIENTATION_WEIGHT * result.orientation_error)
        if error < best_error:
            best = result
            best_error = error

    if blocked_path:
        return None, None, "Цель найдена, но переход заблокирован проверкой коллизий"
    message = ("Допустимый путь не найден после проверки коллизий" if collision_rejections
               else "Решение не найдено")
    message += f"   |   ошибка положения {best.position_error:.3g} м"
    if orientation is not None:
        message += f"   |   ошибка ориентации {best.orientation_error:.3g} рад"
    return None, None, message


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark_methods(robot, samples):
    rng = np.random.default_rng(7)
    targets = []
    while len(targets) < samples:
        goal = START + rng.uniform(-.63, .63, 7)
        end, points, _ = robot.forward_kinematics(goal)
        if np.all(robot.self_clearances(points) > 0):
            targets.append((end[:3, 3], end[:3, :3]))
    perturbed_starts = []
    while len(perturbed_starts) < samples:
        start = robot.apply_joint_limits(START + rng.normal(0, .35, 7))
        if np.all(robot.self_clearances(robot.forward_kinematics(start)[1]) > 0):
            perturbed_starts.append(start)
    raw, summary = [], []
    for case_name, starts in (("fixed", [START] * samples), ("perturbed", perturbed_starts)):
        for method in METHOD_NAMES:
            results = []
            for index, ((pos, orient), start) in enumerate(zip(targets, starts), 1):
                result = robot.solve(method, pos, orient, start)
                results.append(result)
                raw.append(dict(case=case_name, method=method, target=index,
                                x_m=pos[0], y_m=pos[1], z_m=pos[2], success=result.success,
                                time_ms=1000 * result.elapsed, iterations=result.iterations,
                                position_error_m=result.position_error,
                                orientation_error_rad=result.orientation_error,
                                min_self_clearance_m=np.min(robot.self_clearances(
                                    robot.forward_kinematics(result.angles)[1])),
                                collision_rejections=result.collision_rejections, status=result.status))
            summary.append(dict(
                case=case_name, method=method, samples=len(results),
                success_pct=100 * np.mean([r.success for r in results]),
                mean_time_ms=1000 * np.mean([r.elapsed for r in results]),
                mean_iterations=np.mean([r.iterations for r in results]),
                mean_position_error_m=np.mean([r.position_error for r in results]),
                std_position_error_m=np.std([r.position_error for r in results]),
                mean_orientation_error_rad=np.mean([r.orientation_error for r in results]),
                mean_history_bytes=np.mean([r.errors.nbytes + r.steps.nbytes for r in results]),
            ))
    return summary, raw


def run_experiments(robot, output, samples):
    summary, raw = benchmark_methods(robot, samples)
    write_csv(output / "benchmark.csv", summary)
    write_csv(output / "benchmark_cases.csv", raw)

    target = robot.get_position_orientation(START + np.array([.35, -.31, .29, -.4, .21, -.19, .28]))
    parameters = []
    for method in METHOD_NAMES:
        cases = [
            ("baseline", START, 500, 1e-4, 1., .03),
            ("zero_start", np.zeros(7), 500, 1e-4, 1., .03),
            ("fewer_iterations", START, 20, 1e-4, 1., .03),
            ("looser_tolerance", START, 500, 1e-3, 1., .03),
        ]
        if method == "transpose":
            cases.append(("learning_rate", START, 500, 1e-4, .5, .03))
        elif method == "pinv":
            cases.append(("damping", START, 500, 1e-4, 1., .12))
        for label, start, cap, tol, rate, damp in cases:
            result = robot.solve(method, *target, start, max_iter=cap, tolerance=tol,
                                 learning_rate=rate, damping=damp)
            parameters.append(dict(
                method=method, case=label, start="zero" if label == "zero_start" else "common",
                max_iter=cap, tolerance_m_and_rad=tol,
                learning_rate=rate if method == "transpose" else "",
                damping=damp if method == "pinv" else "", success=result.success,
                time_ms=1000 * result.elapsed, iterations=result.iterations,
                position_error_m=result.position_error, orientation_error_rad=result.orientation_error,
            ))
    write_csv(output / "parameters.csv", parameters)
    return summary


def study_singularity(robot, output=None):
    goal = np.array([.06, -.07, .04, .08, -.04, -.04, .02])
    target = robot.get_position_orientation(goal)
    rows, histories = [], {}
    for case, start in (("singular", np.zeros(7)), ("near_singular", goal * .03)):
        singular = np.linalg.svd(robot.jacobian(start), compute_uv=False)
        rank = np.linalg.matrix_rank(robot.jacobian(start))
        histories[case] = {}
        for damping in (0., .003, .03, .12):
            result = robot.solve("pinv", *target, start, tolerance=1e-5,
                                 max_iter=250, damping=damping)
            rows.append(dict(
                start=case, rank=rank, smallest_singular_value=singular[-1], damping=damping,
                success=result.success, iterations=result.iterations, time_ms=1000 * result.elapsed,
                peak_joint_step_rad=max(result.steps, default=0.),
                position_error_m=result.position_error, orientation_error_rad=result.orientation_error,
            ))
            histories[case][damping] = result
    if output is not None:
        write_csv(output / "singularity.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    titles = ("Сингулярный старт", "Старт около сингулярности")
    labels = ("Ошибка положения, м", "Ошибка ориентации, рад")
    for row, (title, results) in enumerate(zip(titles, histories.values())):
        for column, axis in enumerate(axes[row]):
            for damping, result in results.items():
                axis.semilogy(np.maximum(result.errors[:, column], 1e-16),
                              label=f"λ = {damping:g}")
            axis.axhline(1e-5, color=".45", linestyle="--", linewidth=1, label="Допуск")
            axis.set(title=title, xlabel="Итерация", ylabel=labels[column])
            axis.set_xscale("symlog", linthresh=10)
            axis.set_xlim(left=0)
            axis.grid(alpha=.3)
            axis.legend(fontsize=8)
    fig.suptitle("Влияние регуляризации псевдообратной матрицы Якобиана")
    if output is not None:
        fig.savefig(output / "singularity.png", dpi=150)
        plt.close(fig)
    return fig


class RobotVisualizer:
    def __init__(self, robot):
        self.robot = robot

    def draw(self, axis, angles, target, target_orient=None, obstacles=(), path=None,
             color="tab:blue"):
        _, points, _ = self.robot.forward_kinematics(angles)
        axis.plot(*points.T, "o-", color=color, linewidth=2, markersize=4)
        axis.scatter(*target, c="tab:red", marker="x", s=65)
        if target_orient is not None:
            actual_pos, actual_orient = self.robot.get_position_orientation(angles)
            for position, rotation, length, tint in (
                (target, target_orient, .17, "tab:red"), (actual_pos, actual_orient, .12, color)
            ):
                axis.quiver(*position, *rotation, length=length, color=tint)
        if path is not None:
            axis.plot(*path.T, "o--", color=".45", linewidth=1, markersize=3)
        longitudes, latitudes = np.mgrid[0:2 * np.pi:21j, 0:np.pi:13j]
        surface = np.array([np.cos(longitudes) * np.sin(latitudes),
                            np.sin(longitudes) * np.sin(latitudes),
                            np.cos(latitudes)])
        for sphere in obstacles:
            coordinates = sphere.center[:, None, None] + sphere.radius * surface
            axis.plot_surface(*coordinates, color="tab:purple", alpha=.65, linewidth=0)
        reach = max(self.robot.lengths.sum(), np.max(np.abs(target)),
                    max((np.max(np.abs(s.center)) + s.radius for s in obstacles), default=0.))
        axis.set(xlabel="X, м", ylabel="Y, м", zlabel="Z, м",
                 xlim=(-reach, reach), ylim=(-reach, reach), zlim=(-reach, reach))
        axis.set_box_aspect((1, 1, 1), zoom=.83)
        for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate_axis.set_major_locator(MaxNLocator(4))
            coordinate_axis.labelpad = 4

    def save_demo(self, target_pos, target_orient, results, output, index):
        fig = plt.figure(figsize=(12, 8), layout="constrained")
        grid = fig.add_gridspec(2, 1, height_ratios=(1.2, 1))
        configurations = grid[0].subgridspec(1, 3)
        convergence = grid[1].subgridspec(1, 2)
        for i, (method, result) in enumerate(results.items()):
            axis = fig.add_subplot(configurations[i], projection="3d")
            self.draw(axis, result.angles, target_pos, target_orient,
                      color=METHOD_COLORS[method])
            axis.set_title(f"{METHOD_NAMES[method]}\nОшибка {result.position_error:.2e} м")
        axes = [fig.add_subplot(convergence[i]) for i in range(2)]
        self.draw_convergence(axes, results, tolerance=1e-4)
        fig.suptitle(f"Цель {index}   ({', '.join(f'{v:.3f}' for v in target_pos)}) м")
        fig.savefig(output / f"demo_{index}.png", dpi=150)
        plt.close(fig)

    @staticmethod
    def draw_convergence(axes, results, tolerance):
        labels = ("Ошибка положения, м", "Ошибка ориентации, рад")
        for i, axis in enumerate(axes):
            for method, result in results.items():
                outcome = "цель достигнута" if result.success else "цель не достигнута"
                axis.semilogy(np.maximum(result.errors[:, i], 1e-16),
                              color=METHOD_COLORS[method], marker=".", markevery=[-1],
                              label=f"{METHOD_NAMES[method]} · {result.iterations} ит. · {outcome}")
            axis.axhline(tolerance, color=".45", linewidth=1, linestyle="--", label="Допуск")
            axis.set(xlabel="Итерация", ylabel=labels[i])
            axis.set_xscale("symlog", linthresh=10)
            axis.set_xlim(left=0)
            axis.grid(alpha=.3)
            axis.legend(fontsize=8)

    def model_panel(self, angles, apply_lengths):
        fig = plt.figure(figsize=(12, 7))
        fig.suptitle("Модель 7R и кинематика для текущих углов")
        dh_axis = fig.add_axes([.035, .52, .55, .38])
        transform_axis = fig.add_axes([.62, .52, .35, .38])
        jacobian_axis = fig.add_axes([.035, .08, .55, .36])
        fig.text(.63, .42, "Длины звеньев, м · от 0,10 до 1,00", weight="bold")
        notice = fig.text(.63, .085, "", fontsize=9, wrap=True)

        def table(axis, title, values, columns=None, row_labels=None):
            axis.clear()
            axis.set_axis_off()
            axis.set_title(title, fontsize=11, loc="left")
            return axis.table(cellText=values, colLabels=columns, rowLabels=row_labels,
                              cellLoc="right", bbox=[.08 if row_labels else 0., 0.,
                                                    .92 if row_labels else 1., .94])

        def render():
            transform, _, transforms = self.robot.forward_kinematics(angles)
            jacobian = self.robot.jacobian(angles, transforms)
            dh_rows = [
                (str(i), f"{a:.3f}", f"{np.rad2deg(alpha):.0f}", f"{d:.2f}",
                 f"{np.rad2deg(offset):.0f}", f"{np.rad2deg(q):.1f}",
                 f"{np.rad2deg(low):.0f}…{np.rad2deg(high):.0f}")
                for i, ((a, alpha, d, offset), q, (low, high)) in enumerate(
                    zip(self.robot.dh_params, angles, self.robot.joint_limits), 1
                )
            ]
            table(dh_axis, "Параметры Денавита–Хартенберга", dh_rows,
                  ("Сустав", "a, м", "α, °", "d, м", "θ , °", "θ, °", "Пределы, °"))
            table(transform_axis, "Прямая кинематика · итоговая матрица 4 × 4",
                  [[f"{value:.4f}" for value in row] for row in transform])
            table(jacobian_axis, "Аналитический Якобиан 6 × 7",
                  [[f"{value:.4f}" for value in row] for row in jacobian],
                  [f"q{i}" for i in range(1, 8)],
                  tuple(f"${symbol}_{axis}$" for symbol in ("v", r"\omega") for axis in "xyz"))
            fig.canvas.draw_idle()

        fields = [
            TextBox(fig.add_axes([.66 + (i // 4) * .17, .35 - (i % 4) * .055, .115, .039]),
                    f"L{i + 1} ", initial=f"{length:g}")
            for i, length in enumerate(self.robot.lengths)
        ]
        apply_button = Button(fig.add_axes([.63, .125, .30, .047]), "Применить длины")

        def apply(_):
            try:
                lengths = [float(field.text.strip().replace(",", ".")) for field in fields]
            except ValueError:
                notice.set_text("Введите числовую длину для каждого звена.")
                fig.canvas.draw_idle()
                return
            applied, message = apply_lengths(lengths)
            notice.set_text(message)
            if applied:
                render()
            else:
                fig.canvas.draw_idle()

        apply_button.on_clicked(apply)
        render()
        fig.show()
        return fig, fields, apply_button

    def show_benchmark(self):
        samples = 12
        summary, _ = benchmark_methods(self.robot, samples)
        fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
        fig.suptitle(f"Пакетный тест · {samples} одинаковых целей для каждого метода")
        axis.set_axis_off()
        cells = [
            ("Общий" if row["case"] == "fixed" else "Со смещением", METHOD_NAMES[row["method"]],
             f"{row['success_pct']:.1f}", f"{row['mean_time_ms']:.2f}",
             f"{row['mean_iterations']:.1f}", f"{row['mean_position_error_m']:.2e}",
             f"{row['mean_orientation_error_rad']:.2e}")
            for row in summary
        ]
        result_table = axis.table(
            cellText=cells, cellLoc="center", loc="center",
            colLabels=("Старт", "Метод", "Успех, %", "Время, мс", "Итерации",
                       "Ошибка, м", "Ошибка, рад"),
            colWidths=[.15, .23, .105, .11, .11, .145, .15],
        )
        result_table.scale(1, 1.65)
        axis.text(.5, .08, "Показаны средние по всем целям. Допуск 0,0001 м и рад, лимит 500 итераций.",
                  ha="center", transform=axis.transAxes, fontsize=9)
        fig.show()

    def interactive(self):
        target, _ = self.robot.get_position_orientation(
            START + np.array([.2, -.24, .2, -.3, .15, -.1, .2])
        )
        current = START.copy()
        locked_pose = None
        last_comparison = None
        model_window = None
        obstacles = []
        fig = plt.figure(figsize=(12, 7))
        fig.subplots_adjust(left=.22, bottom=.25, right=.76, top=.92)
        axis = fig.add_subplot(projection="3d")
        reach = self.robot.lengths.sum()
        sliders = [
            Slider(fig.add_axes([.26, .175 - i * .051, .46, .025]),
                   name, -reach, reach, valinit=target[i], valfmt="%.3f")
            for i, name in enumerate(("X, м", "Y, м", "Z, м"))
        ]
        fig.text(.49, .215, "Координаты цели", ha="center", fontsize=10)
        fig.text(.115, .753, "Поворот цели, °", ha="center", fontsize=10)
        rotation_sliders = [
            Slider(fig.add_axes([.059, .702 - i * .041, .115, .019]),
                   label, -180., 180., valinit=0., valstep=1., valfmt="%.0f")
            for i, label in enumerate(("X", "Y", "Z"))
        ]
        for slider in rotation_sliders:
            slider.set_active(False)
        radio = RadioButtons(fig.add_axes([.02, .38, .20, .20]),
                             list(METHOD_NAMES.values()), active=1)
        lock_orientation = CheckButtons(fig.add_axes([.02, .31, .20, .055]),
                                        ["Фиксировать поворот"], [False])
        play = Button(fig.add_axes([.02, .26, .20, .055]), "Запустить движение")
        convergence = Button(fig.add_axes([.02, .19, .20, .055]), "Графики сходимости")
        fig.text(.88, .88, "Сферические препятствия", ha="center", fontsize=11, weight="bold")
        obstacle_count = fig.text(.88, .83, "", ha="center", fontsize=10)
        center_sliders = [
            Slider(fig.add_axes([.81, .74 - i * .064, .14, .025]),
                   label, -reach, reach, valinit=target[i], valfmt="%.2f")
            for i, label in enumerate(("X, м", "Y, м", "Z, м"))
        ]
        radius_slider = Slider(fig.add_axes([.81, .548, .14, .025]), "R, м",
                               .01, reach / 3, valinit=.08, valfmt="%.2f")
        at_goal = Button(fig.add_axes([.79, .46, .18, .05]), "Координаты цели")
        add_obstacle = Button(fig.add_axes([.79, .39, .18, .05]), "Добавить сферу")
        remove_obstacle = Button(fig.add_axes([.79, .32, .18, .05]), "Убрать последнюю")
        model = Button(fig.add_axes([.20, .012, .19, .045]), "Модель DH и Якобиан")
        benchmark = Button(fig.add_axes([.405, .012, .19, .045]), "Пакетный тест")
        singularity = Button(fig.add_axes([.61, .012, .19, .045]), "Регуляризация")
        status = fig.text(.5, .96, "", ha="center")
        angle_table = fig.text(.025, .92, "", va="top", fontsize=8, family="monospace")
        limits = np.rad2deg(self.robot.joint_limits)
        names = {label: method for method, label in METHOD_NAMES.items()}
        timer = fig.canvas.new_timer(interval=75)

        def draw_state(q, goal, goal_orientation, method, message, path=None):
            camera = axis.elev, axis.azim
            axis.clear()
            axis.view_init(*camera)
            self.draw(axis, q, goal, goal_orientation, obstacles=obstacles,
                      path=path, color=METHOD_COLORS[method])
            rows = [
                f"{i:>2} {value:>6.1f}  {low:>+4.0f}…{high:+.0f}"
                for i, (value, (low, high)) in enumerate(zip(np.rad2deg(q), limits), 1)
            ]
            angle_table.set_text("\n".join([" №  Угол °   Пределы °", *rows]))
            obstacle_count.set_text(f"В сцене: {len(obstacles)}")
            status.set_text(message)
            fig.canvas.draw_idle()

        def selection():
            goal = np.array([slider.val for slider in sliders])
            orientation = None
            if locked_pose is not None:
                angles_xyz = np.deg2rad([slider.val for slider in rotation_sliders])
                x, y, z = (rotation_from_vector(vector) for vector in np.diag(angles_xyz))
                orientation = z @ y @ x @ locked_pose
            return goal, orientation, names[radio.value_selected]

        def matches_comparison(goal, goal_orientation):
            return (last_comparison is not None
                    and np.array_equal(last_comparison[0], goal)
                    and np.array_equal(last_comparison[1], goal_orientation))

        def refresh(_=None):
            timer.stop()
            goal, goal_orientation, method = selection()
            draw_state(current, goal, goal_orientation, method,
                       "Выберите цель и нажмите «Запустить движение»")

        def change_orientation_lock(_):
            nonlocal locked_pose
            locked_pose = (self.robot.get_position_orientation(current)[1]
                           if lock_orientation.get_status()[0] else None)
            for slider in rotation_sliders:
                slider.set_active(locked_pose is not None)
            refresh()

        def place_at_goal(_):
            goal, _, _ = selection()
            for control, value in zip(center_sliders, goal):
                control.set_val(value)

        def change_obstacles(adding):
            nonlocal last_comparison
            timer.stop()
            goal, goal_orientation, method = selection()
            if adding:
                sphere = Sphere(np.array([control.val for control in center_sliders]),
                                radius_slider.val)
                _, points, _ = self.robot.forward_kinematics(current)
                if self.robot.clearance(points, (sphere,)) <= 0:
                    message = "Сфера пересекает робота в его текущей позе. Измените центр или радиус"
                else:
                    obstacles.append(sphere)
                    last_comparison = None
                    message = "Сфера добавлена. Запустите движение для проверки траектории"
            elif obstacles:
                obstacles.pop()
                last_comparison = None
                message = "Последняя сфера удалена"
            else:
                message = "В сцене пока нет препятствий"
            draw_state(current, goal, goal_orientation, method, message)

        def start_motion(_):
            nonlocal last_comparison
            timer.stop()
            goal, goal_orientation, method = selection()
            start = current.copy()
            status.set_text("Расчёт траектории…")
            fig.canvas.draw()
            desired, angles, message = plan_simulation(
                self.robot, method, start, goal, goal_orientation, obstacles
            )
            if (not matches_comparison(goal, goal_orientation)
                    or (angles is not None and np.linalg.norm(angles[-1] - start) > 1e-10)):
                last_comparison = (goal, goal_orientation, start)
            if angles is None:
                draw_state(current, goal, goal_orientation, method, message)
                return
            frames = iter(motion_frames(angles))

            def advance():
                frame = next(frames, None)
                if frame is None:
                    actual_pos, actual_orientation = self.robot.get_position_orientation(current)
                    error = np.linalg.norm(goal - actual_pos)
                    status_text = f"Цель достигнута   |   ошибка {error:.3g} м"
                    if goal_orientation is not None:
                        difference = orientation_difference(goal_orientation, actual_orientation)
                        status_text += f"   |   {np.linalg.norm(difference):.3g} рад"
                    draw_state(current, goal, goal_orientation, method, status_text, desired)
                    return False
                q, index = frame
                current[:] = q
                progress = f"{message}   |   точка {index + 1} из {len(desired)}"
                draw_state(current, goal, goal_orientation, method, progress, desired)
                return True

            timer.callbacks.clear()
            timer.add_callback(advance)
            advance()
            timer.start()

        def show_convergence(_):
            goal, goal_orientation, _ = selection()
            start = (last_comparison[2] if matches_comparison(goal, goal_orientation)
                     else current.copy())
            results = {
                method: self.robot.solve(method, goal, goal_orientation, start,
                                         tolerance=SIMULATION_TOLERANCE, max_iter=500,
                                         obstacles=obstacles)
                for method in METHOD_NAMES
            }
            count = 1 if goal_orientation is None else 2
            graph, axes = plt.subplots(1, count, figsize=(6.3 * count, 4.5),
                                       squeeze=False, layout="constrained")
            self.draw_convergence(axes[0], results, SIMULATION_TOLERANCE)
            coordinates = ", ".join(f"{value:.3f}" for value in goal)
            graph.suptitle(f"Сходимость трёх методов   |   цель ({coordinates}) м")
            graph.show()

        def apply_lengths(lengths):
            nonlocal last_comparison
            try:
                updated_robot = RobotManipulator(lengths)
            except ValueError as error:
                return False, str(error)
            if not updated_robot.motion_is_clear(current, current, obstacles):
                return False, "При этих длинах текущая поза приводит к коллизии."
            timer.stop()
            self.robot = updated_robot
            last_comparison = None
            new_reach = updated_robot.lengths.sum()
            for control in sliders + center_sliders:
                extent = max(new_reach, abs(control.val))
                control.valmin, control.valmax = -extent, extent
                control.ax.set_xlim(control.valmin, control.valmax)
            radius_slider.valmax = max(new_reach / 3, radius_slider.val)
            radius_slider.ax.set_xlim(radius_slider.valmin, radius_slider.valmax)
            goal, goal_orientation, method = selection()
            draw_state(current, goal, goal_orientation, method, "Новые длины применены к модели")
            return True, "Длины применены."

        def open_model(_):
            nonlocal model_window
            timer.stop()
            if model_window is not None:
                plt.close(model_window[0])
            model_window = self.model_panel(current, apply_lengths)

        def open_benchmark(_):
            status.set_text("Выполняется пакетный тест…")
            fig.canvas.draw()
            self.show_benchmark()
            status.set_text("Пакетный тест завершён")
            fig.canvas.draw_idle()

        for slider in sliders + rotation_sliders:
            slider.on_changed(refresh)
        radio.on_clicked(refresh)
        lock_orientation.on_clicked(change_orientation_lock)
        play.on_clicked(start_motion)
        convergence.on_clicked(show_convergence)
        at_goal.on_clicked(place_at_goal)
        add_obstacle.on_clicked(lambda _: change_obstacles(True))
        remove_obstacle.on_clicked(lambda _: change_obstacles(False))
        model.on_clicked(open_model)
        benchmark.on_clicked(open_benchmark)
        singularity.on_clicked(lambda _: study_singularity(self.robot).show())
        fig.canvas.mpl_connect("close_event", lambda _: timer.stop())
        refresh()
        plt.show()

    def animate(self, desired, angles, obstacles=(), *, save_path=None, show=False):
        fig = plt.figure(figsize=(7, 6), layout="constrained")
        axis = fig.add_subplot(projection="3d")
        frames = list(motion_frames(angles))

        def update(frame):
            q, index = frames[frame]
            axis.clear()
            self.draw(axis, q, desired[index], obstacles=obstacles, path=desired)
            axis.set_title(f"Траектория   |   точка {index + 1} из {len(desired)}")

        animation = FuncAnimation(fig, update, frames=len(frames), interval=75, repeat=True)
        if save_path is not None:
            animation.save(save_path, writer=PillowWriter(fps=13))
        if show:
            plt.show()
        plt.close(fig)


def motion_frames(angles):
    yield angles[0], 0
    for i, (left, right) in enumerate(zip(angles, angles[1:]), 1):
        for fraction in (.25, .5, .75, 1.):
            yield left + (right - left) * fraction, i


def run_trajectory(robot, visualizer, output, show=False, save_animation=False):
    goal_q = START + np.array([.55, .28, -.45, -.28, .50, .26, -.38])
    target = robot.get_position_orientation(goal_q)
    desired, angles, _, failed = plan_trajectory(robot, "pinv", START, *target, 9)
    obstacles = ()
    if failed is None:
        # Ищем сферу на одном из звеньев посередине свободной траектории.
        # Начальная и конечная конфигурации свободного прогона остаются доступными.
        _, points, _ = robot.forward_kinematics(angles[len(angles) // 2])
        endpoints = [robot.forward_kinematics(q)[1] for q in (angles[0], angles[-1])]
        for i in range(6, 0, -1):
            sphere = Sphere((points[i] + points[i + 1]) / 2, .045)
            if all(robot.clearance(end, (sphere,)) > .015 for end in endpoints):
                obstacles = (sphere,)
                break

    rows = []
    for method in METHOD_NAMES:
        scenarios = [(count, ()) for count in (4, 9, 19)]
        if obstacles:
            scenarios.append((9, obstacles))
        for count, spheres in scenarios:
            goals, path, results, failed_at = plan_trajectory(
                robot, method, START, *target, count, spheres
            )
            if method == "pinv" and count == 9:
                name = "trajectory_obstacle" if spheres else "trajectory"
                actual = np.array([robot.get_position_orientation(q)[0] for q in path])
                fig = plt.figure(figsize=(7, 6), layout="constrained")
                axis = fig.add_subplot(projection="3d")
                visualizer.draw(axis, path[-1], goals[-1], obstacles=spheres, path=goals)
                axis.plot(*actual.T, color="tab:green", linewidth=2)
                axis.set_title("Траектория с препятствием" if spheres else "Свободная траектория")
                fig.savefig(output / f"{name}.png", dpi=150)
                plt.close(fig)
                if save_animation or show:
                    visualizer.animate(goals, path, spheres, show=show and not spheres,
                                       save_path=output / f"{name}.gif" if save_animation else None)
            errors = [result.position_error for result in results]
            differences = np.diff(path, axis=0)
            acceleration = np.diff(differences, axis=0)
            failure_reason = ""
            if failed_at == 0:
                failure_reason = "начальная конфигурация в коллизии"
            elif failed_at is not None:
                failure_reason = (results[-1].status if not results[-1].success
                                  else "коллизия на переходе")
            rows.append(dict(
                method=method, intermediate_points=count, obstacle=bool(spheres),
                requested_segments=count + 1, completed_segments=len(path) - 1,
                max_position_error_m=max(errors, default=0.),
                mean_position_error_m=np.mean(errors) if errors else 0.,
                peak_joint_change_deg=np.rad2deg(max(np.linalg.norm(differences, axis=1), default=0.)),
                rms_second_difference_deg=np.rad2deg(
                    np.sqrt(np.mean(np.sum(acceleration ** 2, axis=1)))
                ) if len(acceleration) else "",
                failed_at=failed_at if failed_at is not None else "",
                failure_reason=failure_reason,
                rejected_steps=sum(r.collision_rejections for r in results),
            ))
    write_csv(output / "trajectory.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "demo", "benchmark", "interactive", "trajectory", "model"),
                        help="режим запуска, без параметров открывается симуляция")
    parser.add_argument("--output", type=Path, default=Path("results"),
                        help="папка для графиков, таблиц и анимаций")
    parser.add_argument("--samples", type=int, default=12, help="число целей в пакетном тесте")
    parser.add_argument("--lengths", nargs=7, type=float, metavar="L", default=DEFAULT_LENGTHS,
                        help="семь длин звеньев в метрах")
    parser.add_argument("--show", action="store_true", help="открыть окно анимации")
    parser.add_argument("--gif", action="store_true", help="сохранить анимации траекторий")
    args = parser.parse_args()
    mode = args.mode or ("all" if args.show or args.gif else "interactive")
    if args.samples < 1:
        parser.error("--samples должно быть положительным")
    try:
        robot = RobotManipulator(args.lengths)
    except ValueError as error:
        parser.error(str(error))
    if mode == "model":
        print("Сустав    a, м    α, °     d, м    θ , °     Пределы θ, °")
        for i, ((a, alpha, d, offset), (low, high)) in enumerate(
            zip(robot.dh_params, np.rad2deg(robot.joint_limits)), 1
        ):
            print(f"{i:>4}     {a:>5.2f}   {np.rad2deg(alpha):>5.0f}    {d:>5.2f}   "
                  f"{np.rad2deg(offset):>5.0f}       [{low:+.0f}, {high:+.0f}]")
        return
    visualizer = RobotVisualizer(robot)
    if mode == "interactive":
        visualizer.interactive()
        return

    args.output.mkdir(parents=True, exist_ok=True)
    if mode in ("all", "demo"):
        demo_offsets = [
            [.32, -.26, .21, -.4, .31, -.23, .28],
            [-.28, .34, -.22, .27, -.31, .43, -.17],
        ]
        for i, offset in enumerate(demo_offsets, 1):
            target = robot.get_position_orientation(START + np.asarray(offset))
            results = {method: robot.solve(method, *target, START) for method in METHOD_NAMES}
            visualizer.save_demo(*target, results, args.output, i)
            for method, result in results.items():
                print(f"Цель {i} | {METHOD_NAMES[method]} | {result.status} | "
                      f"{result.iterations} ит. | {result.elapsed * 1000:.1f} мс | "
                      f"{result.position_error:.2e} м | {result.orientation_error:.2e} рад")
    if mode in ("all", "benchmark"):
        for row in run_experiments(robot, args.output, args.samples):
            print(f"{row['case']:9} | {METHOD_NAMES[row['method']]:19} | "
                  f"{row['success_pct']:5.1f}% | {row['mean_time_ms']:7.1f} мс | "
                  f"{row['mean_iterations']:6.1f} ит. | "
                  f"{row['mean_position_error_m']:.2e} м | "
                  f"{row['mean_orientation_error_rad']:.2e} рад")
        study_singularity(robot, args.output)
    if mode in ("all", "trajectory"):
        run_trajectory(robot, visualizer, args.output, args.show, args.gif)
    print(f"Результаты сохранены в {args.output.resolve()}")


if __name__ == "__main__":
    main()
