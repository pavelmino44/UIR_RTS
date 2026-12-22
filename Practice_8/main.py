"""
Практическая работа № 8. Построение пути с использованием нечёткой логики.

Робот движется на плоскости из точки A в точку B среди круглых препятствий.
Нечёткий регулятор (scikit-fuzzy) по расстояниям слева, спереди, справа и
направлению на цель задаёт угол поворота и скорость. Один файл содержит
модель среды, регулятор, сценарии, серию опытов и все рисунки отчёта.
"""
import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ---------------------------------------------------------------------------
# Параметры среды, робота и моделирования
# ---------------------------------------------------------------------------
FIELD_SIZE = (20.0, 20.0)       # размер поля, м
ROBOT_RADIUS = 0.3              # радиус робота, м
SENSOR_RANGE = 6.0              # дальность датчиков, м
DT = 0.1                        # шаг моделирования, с
T_MAX = 120.0                   # предельное время моделирования, с
GOAL_TOLERANCE = 0.4            # радиус достижения цели, м
TURN_GAIN = 2.0                 # коэффициент перевода угла поворота в ω, 1/с
MAX_SPEED = 1.0                 # максимальная скорость, м/с

# Сектора датчиков относительно курса: (центр, полуширина), град.
# Положительный угол — влево. В каждом секторе SENSOR_RAYS лучей.
SENSOR_SECTORS = {
    'left': (45.0, 35.0),
    'front': (0.0, 30.0),
    'right': (-45.0, 35.0),
}
SENSOR_RAYS = 21
SENSOR_RISE = 0.3   # коэффициент фильтра при росте показания (спад — без задержки)

# Базовые точки излома функций принадлежности расстояния, м
DIST_BASE = {
    'близко': (0.0, 0.0, 0.8, 2.0),
    'средне': (1.0, 2.5, 4.0),
    'далеко': (3.0, 4.5, 6.0, 6.0),
}

# Параметры адаптации (дополнительное задание)
ADAPT_RADIUS = 4.0       # радиус учёта препятствий для плотности, м
ADAPT_COUNT_REF = 4.0    # число препятствий, соответствующее плотности 1
ADAPT_FILTER = 0.05      # коэффициент экспоненциального сглаживания
SCALE_MIN = 0.8          # масштаб функций принадлежности в простой среде
SCALE_MAX = 1.4          # масштаб в сложной среде

DIST_UNIVERSE = np.arange(0.0, SENSOR_RANGE + 1e-9, 0.02)
BALANCE_UNIVERSE = np.arange(-SENSOR_RANGE, SENSOR_RANGE + 1e-9, 0.02)
ANGLE_UNIVERSE = np.arange(-180.0, 180.0 + 1e-9, 1.0)
TURN_UNIVERSE = np.arange(-45.0, 45.0 + 1e-9, 0.5)
SPEED_UNIVERSE = np.arange(0.0, MAX_SPEED + 1e-9, 0.01)


# ---------------------------------------------------------------------------
# Модель среды
# ---------------------------------------------------------------------------
@dataclass
class Obstacle:
    """Круглое препятствие; при ненулевой амплитуде движется по синусоиде."""
    x: float
    y: float
    radius: float
    amplitude: tuple = (0.0, 0.0)   # амплитуда колебаний по x и y, м
    period: float = 10.0            # период колебаний, с
    phase: float = 0.0              # начальная фаза, рад

    def center(self, t):
        s = np.sin(2.0 * np.pi * t / self.period + self.phase)
        return np.array([self.x + self.amplitude[0] * s,
                         self.y + self.amplitude[1] * s])

    @property
    def moving(self):
        return self.amplitude != (0.0, 0.0)


@dataclass
class Scenario:
    """Описание сценария: старт, цели по времени и список препятствий."""
    name: str
    title: str
    start: tuple
    heading: float                  # начальный курс, град
    goals: list                     # [(t_начала, (x, y)), ...]
    obstacles: list = field(default_factory=list)

    def goal(self, t):
        current = self.goals[0][1]
        for t_start, point in self.goals:
            if t >= t_start:
                current = point
        return np.asarray(current, dtype=float)


def static_scenario():
    obstacles = [Obstacle(5.0, 4.0, 1.2), Obstacle(4.0, 8.5, 1.0),
                 Obstacle(8.5, 7.0, 1.3), Obstacle(10.0, 11.0, 1.5),
                 Obstacle(6.5, 13.0, 1.0), Obstacle(13.5, 8.0, 1.0),
                 Obstacle(14.0, 14.0, 1.4), Obstacle(11.5, 16.5, 0.9),
                 Obstacle(16.5, 11.0, 1.0), Obstacle(17.0, 16.3, 0.8)]
    return Scenario('static', 'Статические препятствия', (1.5, 1.5), 45.0,
                    [(0.0, (18.5, 18.5))], obstacles)


def moving_scenario():
    obstacles = [Obstacle(5.0, 5.0, 0.9, (1.5, -1.5), 20.0, 0.0),
                 Obstacle(9.0, 9.0, 1.0, (-2.0, 2.0), 24.0, 1.0),
                 Obstacle(13.0, 13.0, 0.9, (2.0, -2.0), 22.0, 2.0),
                 Obstacle(16.0, 16.0, 0.8, (-1.5, 1.5), 18.0, 0.5),
                 Obstacle(7.0, 12.0, 1.0), Obstacle(12.0, 6.5, 1.0),
                 Obstacle(15.0, 9.5, 0.8, (0.0, 2.0), 20.0, 3.0)]
    return Scenario('moving', 'Движущиеся препятствия', (1.5, 1.5), 45.0,
                    [(0.0, (18.5, 18.5))], obstacles)


def goal_change_scenario():
    obstacles = [Obstacle(5.0, 5.0, 1.2), Obstacle(9.0, 8.0, 1.3),
                 Obstacle(6.0, 11.0, 1.0), Obstacle(12.0, 12.5, 1.4),
                 Obstacle(15.0, 9.0, 1.0), Obstacle(13.0, 4.5, 1.2),
                 Obstacle(16.5, 14.5, 0.9), Obstacle(10.5, 16.0, 1.0)]
    return Scenario('goal_change', 'Изменение положения цели', (1.5, 1.5),
                    45.0, [(0.0, (18.5, 18.5)), (12.0, (18.0, 2.0))],
                    obstacles)


def random_scenario(kind, seed, count=12):
    """Случайная среда для серии опытов: препятствия не перекрывают старт и цели."""
    rng = np.random.default_rng(seed)
    start, goal = np.array([1.5, 1.5]), np.array([18.5, 18.5])
    goals = [(0.0, tuple(goal))]
    if kind == 'goal_change':
        goals.append((12.0, (float(rng.uniform(14.0, 18.0)),
                             float(rng.uniform(2.0, 6.0)))))
    keep_clear = [start] + [np.asarray(g) for _, g in goals]
    obstacles = []
    while len(obstacles) < count:
        x, y = rng.uniform(3.0, 17.0, 2)
        r = rng.uniform(0.6, 1.4)
        p = np.array([x, y])
        if min(np.linalg.norm(p - q) for q in keep_clear) < r + 2.0:
            continue
        if any(np.hypot(x - o.x, y - o.y) < r + o.radius + 0.8 for o in obstacles):
            continue
        if kind == 'moving' and len(obstacles) % 2 == 0:
            amp = tuple(rng.uniform(-2.0, 2.0, 2))
            obstacles.append(Obstacle(x, y, r, amp, rng.uniform(18.0, 26.0),
                                      rng.uniform(0.0, 2.0 * np.pi)))
        else:
            obstacles.append(Obstacle(x, y, r))
    return Scenario(kind, kind, tuple(start), 45.0, goals, obstacles)


# ---------------------------------------------------------------------------
# Нечёткая система управления
# ---------------------------------------------------------------------------
def distance_terms(scale=1.0):
    """Точки излома термов расстояния с учётом масштаба адаптации."""
    top = SENSOR_RANGE
    a, b, c, d = DIST_BASE['близко']
    near = (a, b, min(c * scale, top - 0.3), min(d * scale, top - 0.2))
    a, b, c = DIST_BASE['средне']
    mid = (min(a * scale, top - 0.4), min(b * scale, top - 0.3),
           min(c * scale, top - 0.1))
    a, b, c, d = DIST_BASE['далеко']
    b2 = min(b * scale, top - 0.1)
    far = (min(a * scale, b2 - 0.1), b2, c, d)
    return {'близко': near, 'средне': mid, 'далеко': far}


def distance_mf(universe, scale=1.0):
    terms = distance_terms(scale)
    return {'близко': fuzz.trapmf(universe, terms['близко']),
            'средне': fuzz.trimf(universe, terms['средне']),
            'далеко': fuzz.trapmf(universe, terms['далеко'])}


def balance_mf(universe):
    """Разность боковых расстояний Δd = d_л − d_пр: отрицательная — теснее слева."""
    return {'теснее слева': fuzz.trapmf(universe, [-6.0, -6.0, -1.5, -0.2]),
            'равно': fuzz.trimf(universe, [-1.0, 0.0, 1.0]),
            'теснее справа': fuzz.trapmf(universe, [0.2, 1.5, 6.0, 6.0])}


def angle_mf(universe):
    """Направление на цель: положительный угол — цель слева."""
    return {'сильно справа': fuzz.trapmf(universe, [-180, -180, -90, -40]),
            'справа': fuzz.trimf(universe, [-90, -35, 0]),
            'прямо': fuzz.trimf(universe, [-20, 0, 20]),
            'слева': fuzz.trimf(universe, [0, 35, 90]),
            'сильно слева': fuzz.trapmf(universe, [40, 90, 180, 180])}


def turn_mf(universe):
    """Угол поворота: положительный — влево."""
    return {'резко вправо': fuzz.trapmf(universe, [-45, -45, -35, -20]),
            'вправо': fuzz.trimf(universe, [-30, -15, 0]),
            'прямо': fuzz.trimf(universe, [-8, 0, 8]),
            'влево': fuzz.trimf(universe, [0, 15, 30]),
            'резко влево': fuzz.trapmf(universe, [20, 35, 45, 45])}


def speed_mf(universe):
    return {'медленно': fuzz.trapmf(universe, [0.0, 0.0, 0.15, 0.4]),
            'средне': fuzz.trimf(universe, [0.25, 0.5, 0.75]),
            'быстро': fuzz.trapmf(universe, [0.6, 0.85, 1.0, 1.0])}


def build_rules(left, front, right, balance, goal, turn, speed):
    """База из 26 правил «ЕСЛИ ... ТО ...»: обход препятствий и движение к цели."""
    goal_left = goal['слева'] | goal['сильно слева'] | goal['прямо']
    goal_right = goal['справа'] | goal['сильно справа']
    front_open = ~front['близко']
    return [
        # Препятствие близко спереди
        ctrl.Rule(front['близко'] & left['далеко'] & ~right['далеко'],
                  (turn['резко влево'], speed['медленно']), label='R1'),
        ctrl.Rule(front['близко'] & right['далеко'] & ~left['далеко'],
                  (turn['резко вправо'], speed['медленно']), label='R2'),
        ctrl.Rule(front['близко'] & left['далеко'] & right['далеко'] & goal_left,
                  (turn['резко влево'], speed['медленно']), label='R3'),
        ctrl.Rule(front['близко'] & left['далеко'] & right['далеко'] & goal_right,
                  (turn['резко вправо'], speed['медленно']), label='R4'),
        ctrl.Rule(front['близко'] & left['средне'] & right['близко'],
                  (turn['резко влево'], speed['медленно']), label='R5'),
        ctrl.Rule(front['близко'] & left['близко'] & right['средне'],
                  (turn['резко вправо'], speed['медленно']), label='R6'),
        ctrl.Rule(front['близко'] & left['средне'] & right['средне'] & goal_left,
                  (turn['резко влево'], speed['медленно']), label='R7'),
        ctrl.Rule(front['близко'] & left['средне'] & right['средне'] & goal_right,
                  (turn['резко вправо'], speed['медленно']), label='R8'),
        ctrl.Rule(front['близко'] & left['близко'] & right['близко'] & balance['теснее слева'],
                  (turn['резко вправо'], speed['медленно']), label='R9'),
        ctrl.Rule(front['близко'] & left['близко'] & right['близко'] & balance['теснее справа'],
                  (turn['резко влево'], speed['медленно']), label='R10'),
        ctrl.Rule(front['близко'] & left['близко'] & right['близко'] & balance['равно'] & goal_left,
                  (turn['резко влево'], speed['медленно']), label='R11'),
        ctrl.Rule(front['близко'] & left['близко'] & right['близко'] & balance['равно'] & goal_right,
                  (turn['резко вправо'], speed['медленно']), label='R12'),
        # Препятствие близко сбоку при свободном направлении вперёд
        ctrl.Rule(front_open & left['близко'] & ~right['близко'],
                  (turn['вправо'], speed['средне']), label='R13'),
        ctrl.Rule(front_open & right['близко'] & ~left['близко'],
                  (turn['влево'], speed['средне']), label='R14'),
        # Узкий проход: препятствия близко с обеих сторон
        ctrl.Rule(front_open & left['близко'] & right['близко'] & balance['теснее слева'],
                  (turn['вправо'], speed['медленно']), label='R15'),
        ctrl.Rule(front_open & left['близко'] & right['близко'] & balance['теснее справа'],
                  (turn['влево'], speed['медленно']), label='R16'),
        ctrl.Rule(front_open & left['близко'] & right['близко'] & balance['равно'],
                  (turn['прямо'], speed['медленно']), label='R17'),
        # Препятствие на средней дистанции спереди
        ctrl.Rule(front['средне'] & left['далеко'] & ~right['далеко'],
                  (turn['влево'], speed['средне']), label='R18'),
        ctrl.Rule(front['средне'] & right['далеко'] & ~left['далеко'],
                  (turn['вправо'], speed['средне']), label='R19'),
        ctrl.Rule(front['средне'] & goal['прямо'],
                  (turn['прямо'], speed['средне']), label='R20'),
        # Движение к цели
        ctrl.Rule(front['далеко'] & ~left['близко'] & ~right['близко'] & goal['прямо'],
                  (turn['прямо'], speed['быстро']), label='R21'),
        ctrl.Rule(front_open & ~left['близко'] & goal['слева'],
                  (turn['влево'], speed['средне']), label='R22'),
        ctrl.Rule(front_open & ~right['близко'] & goal['справа'],
                  (turn['вправо'], speed['средне']), label='R23'),
        ctrl.Rule(front_open & ~left['близко'] & goal['сильно слева'],
                  (turn['резко влево'], speed['медленно']), label='R24'),
        ctrl.Rule(front_open & ~right['близко'] & goal['сильно справа'],
                  (turn['резко вправо'], speed['медленно']), label='R25'),
        ctrl.Rule(front['далеко'] & left['далеко'] & right['далеко'] & goal['прямо'],
                  (turn['прямо'], speed['быстро']), label='R26'),
    ]


class FuzzyNavigator:
    """Нечёткий регулятор: (d_л, d_п, d_пр, Δd, θ_ц) → (угол поворота, скорость)."""

    def __init__(self, adaptive=False):
        self.adaptive = adaptive
        self.scale = 1.0
        self.complexity = 0.0
        self.left = ctrl.Antecedent(DIST_UNIVERSE, 'left')
        self.front = ctrl.Antecedent(DIST_UNIVERSE, 'front')
        self.right = ctrl.Antecedent(DIST_UNIVERSE, 'right')
        self.balance = ctrl.Antecedent(BALANCE_UNIVERSE, 'balance')
        self.goal = ctrl.Antecedent(ANGLE_UNIVERSE, 'goal')
        self.turn = ctrl.Consequent(TURN_UNIVERSE, 'turn', defuzzify_method='centroid')
        self.speed = ctrl.Consequent(SPEED_UNIVERSE, 'speed', defuzzify_method='centroid')
        for variable in (self.left, self.front, self.right):
            for name, mf in distance_mf(DIST_UNIVERSE).items():
                variable[name] = mf
        for name, mf in balance_mf(BALANCE_UNIVERSE).items():
            self.balance[name] = mf
        for name, mf in angle_mf(ANGLE_UNIVERSE).items():
            self.goal[name] = mf
        for name, mf in turn_mf(TURN_UNIVERSE).items():
            self.turn[name] = mf
        for name, mf in speed_mf(SPEED_UNIVERSE).items():
            self.speed[name] = mf
        self.rules = build_rules(self.left, self.front, self.right, self.balance,
                                 self.goal, self.turn, self.speed)
        self.system = ctrl.ControlSystem(self.rules)
        # Кэш отключён: при адаптации функции принадлежности меняются.
        self.simulation = ctrl.ControlSystemSimulation(self.system, cache=False)
        self.failures = 0

    def set_scale(self, scale):
        """Изменяет функции принадлежности трёх входов расстояния."""
        scale = round(float(scale), 3)
        if scale == self.scale:
            return
        self.scale = scale
        for variable in (self.left, self.front, self.right):
            for name, mf in distance_mf(DIST_UNIVERSE, scale).items():
                variable[name].mf = mf

    def adapt(self, position, t, obstacles, distances):
        """Оценивает сложность среды и пересчитывает масштаб термов."""
        nearby = sum(1 for o in obstacles
                     if np.linalg.norm(o.center(t) - position) - o.radius < ADAPT_RADIUS)
        density = min(1.0, nearby / ADAPT_COUNT_REF)
        proximity = 1.0 - min(distances) / SENSOR_RANGE
        raw = 0.5 * density + 0.5 * proximity
        self.complexity += ADAPT_FILTER * (raw - self.complexity)
        self.set_scale(SCALE_MIN + (SCALE_MAX - SCALE_MIN) * self.complexity)

    def compute(self, d_left, d_front, d_right, goal_angle):
        """Возвращает чёткие значения угла поворота (град) и скорости (м/с)."""
        self.simulation.input['left'] = d_left
        self.simulation.input['front'] = d_front
        self.simulation.input['right'] = d_right
        self.simulation.input['balance'] = d_left - d_right
        self.simulation.input['goal'] = goal_angle
        try:
            self.simulation.compute()
            return (float(self.simulation.output['turn']),
                    float(self.simulation.output['speed']))
        except (ValueError, KeyError, AssertionError):
            # Ни одно правило не сработало: осторожное движение прямо.
            self.failures += 1
            return 0.0, 0.1


# ---------------------------------------------------------------------------
# Вспомогательные функции движения и восприятия
# ---------------------------------------------------------------------------
def wrap_angle(angle):
    """Приводит угол в градусах к диапазону [-180; 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def goal_direction(position, heading, goal):
    """Угол на цель относительно курса робота, град (положительный — слева)."""
    delta = goal - position
    return wrap_angle(np.degrees(np.arctan2(delta[1], delta[0])) - heading)


def ray_distance(origin, direction, centers, radii):
    """Расстояние вдоль луча до ближайшего препятствия или стенки поля."""
    best = SENSOR_RANGE + ROBOT_RADIUS
    for center, radius in zip(centers, radii):
        rel = center - origin
        b = rel @ direction
        c = rel @ rel - radius ** 2
        disc = b * b - c
        if disc < 0:
            continue
        t = b - np.sqrt(disc)
        if c < 0:
            t = 0.0
        if 0.0 <= t < best:
            best = t
    for axis, limit in ((0, 0.0), (0, FIELD_SIZE[0]), (1, 0.0), (1, FIELD_SIZE[1])):
        if abs(direction[axis]) > 1e-12:
            t = (limit - origin[axis]) / direction[axis]
            if 0.0 <= t < best:
                best = t
    return best


def sense_distances(position, heading, obstacles, t):
    """Показания трёх секторных датчиков от поверхности робота, м.

    Модель конусного датчика: дальность луча t_i ослабляется весом
    w_i = cos²(π u_i / 2), где u_i — относительное смещение луча от оси
    сектора. Препятствие на краю сектора «видно» как далёкое, поэтому
    показание меняется непрерывно при повороте робота.
    """
    centers = [o.center(t) for o in obstacles]
    radii = [o.radius for o in obstacles]
    u = np.linspace(-1.0, 1.0, SENSOR_RAYS)
    weights = np.cos(0.5 * np.pi * u) ** 2
    result = []
    for name in ('left', 'front', 'right'):
        center, half = SENSOR_SECTORS[name]
        values = []
        for ui, w in zip(u, weights):
            a = np.radians(heading + center + half * ui)
            d = ray_distance(position, np.array([np.cos(a), np.sin(a)]), centers, radii)
            d = float(np.clip(d - ROBOT_RADIUS, 0.0, SENSOR_RANGE))
            values.append(d + (SENSOR_RANGE - d) * (1.0 - w))
        result.append(float(min(values)))
    return result


def clearances(position, obstacles, t):
    """Зазоры между корпусом робота и препятствиями/стенками, м."""
    gaps = [np.linalg.norm(o.center(t) - position) - o.radius - ROBOT_RADIUS
            for o in obstacles]
    gaps += [position[0] - ROBOT_RADIUS, FIELD_SIZE[0] - position[0] - ROBOT_RADIUS,
             position[1] - ROBOT_RADIUS, FIELD_SIZE[1] - position[1] - ROBOT_RADIUS]
    return np.asarray(gaps)


def update_pose(position, heading, turn, speed, dt=DT):
    """Кинематика: ω = k·φ, затем шаг по курсу со скоростью v."""
    heading = wrap_angle(heading + TURN_GAIN * turn * dt)
    a = np.radians(heading)
    return position + speed * dt * np.array([np.cos(a), np.sin(a)]), heading


# ---------------------------------------------------------------------------
# Моделирование
# ---------------------------------------------------------------------------
def simulate(scenario, adaptive=False, dt=DT, t_max=T_MAX):
    """Основной цикл: датчики → нечёткий вывод → новое положение → траектория."""
    navigator = FuzzyNavigator(adaptive)
    position = np.asarray(scenario.start, dtype=float)
    heading = float(scenario.heading)
    log = []
    collisions, in_collision, blocked_steps = 0, False, 0
    reached, t = False, 0.0
    filtered = None
    start_time = time.perf_counter()
    steps = int(round(t_max / dt))
    for step in range(steps + 1):
        t = step * dt
        goal = scenario.goal(t)
        if np.linalg.norm(goal - position) <= GOAL_TOLERANCE:
            reached = True
        raw = sense_distances(position, heading, scenario.obstacles, t)
        # Фильтр датчиков: уменьшение расстояния принимается сразу,
        # рост — с запаздыванием, что подавляет дребезг на кромках препятствий.
        if filtered is None:
            filtered = raw
        filtered = [r if r < f else f + SENSOR_RISE * (r - f) for r, f in zip(raw, filtered)]
        distances = filtered
        angle = goal_direction(position, heading, goal)
        if adaptive:
            navigator.adapt(position, t, scenario.obstacles, distances)
        turn, speed = (0.0, 0.0) if reached else navigator.compute(*distances, angle)
        gaps_now = clearances(position, scenario.obstacles, t)
        log.append(dict(t=t, x=position[0], y=position[1], heading=heading,
                        d_left=distances[0], d_front=distances[1],
                        d_right=distances[2], goal_angle=angle, turn=turn,
                        speed=speed, goal_x=goal[0], goal_y=goal[1],
                        clearance=float(gaps_now.min()),
                        complexity=navigator.complexity, scale=navigator.scale,
                        collision=bool(gaps_now.min() < 0), contact=False))
        if reached or step == steps:
            break
        new_position, heading = update_pose(position, heading, turn, speed, dt)
        gaps_new = clearances(new_position, scenario.obstacles, t + dt)
        # Шаг внутрь препятствия запрещён; выход из пересечения разрешён.
        blocked = bool(np.any((gaps_new < 0) & (gaps_new < gaps_now)))
        if blocked:
            blocked_steps += 1
            gaps_new = clearances(position, scenario.obstacles, t + dt)
        else:
            position = new_position
        # Столкновение — касание с попыткой войти в препятствие или перекрытие.
        hit = blocked or bool(gaps_new.min() < 0)
        log[-1]['contact'] = hit
        if hit and not in_collision:
            collisions += 1
        in_collision = hit
    elapsed = time.perf_counter() - start_time
    metrics = compute_metrics(log, scenario, reached, collisions)
    metrics.update(adaptive=adaptive, blocked_steps=blocked_steps,
                   fuzzy_failures=navigator.failures, cpu_seconds=elapsed)
    return log, metrics


def compute_metrics(log, scenario, reached, collisions):
    """Длина пути, время, столкновения и показатели плавности."""
    xy = np.array([[r['x'], r['y']] for r in log])
    length = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    heading = np.array([r['heading'] for r in log])
    dtheta = np.abs(wrap_angle(np.diff(heading)))
    turns = np.array([r['turn'] for r in log[:-1]]) * TURN_GAIN   # ω, град/с
    domega = np.abs(np.diff(turns)) / DT if len(turns) > 1 else np.zeros(1)
    # Опорная длина: прямая A→B; при смене цели — путь до момента смены
    # плюс прямая от точки смены до новой цели.
    straight = float(np.linalg.norm(np.subtract(scenario.goals[0][1], scenario.start)))
    if len(scenario.goals) > 1:
        t_change = scenario.goals[-1][0]
        k = min(int(round(t_change / DT)), len(xy) - 1)
        before = float(np.sum(np.linalg.norm(np.diff(xy[:k + 1], axis=0), axis=1)))
        straight = before + float(np.linalg.norm(np.subtract(scenario.goals[-1][1], xy[k])))
    return dict(scenario=scenario.name, reached=reached,
                time=float(log[-1]['t']) if reached else None,
                length=length, straight=float(straight),
                collisions=collisions,
                total_turn=float(np.sum(dtheta)),
                mean_abs_omega=float(np.mean(np.abs(turns))) if len(turns) else 0.0,
                mean_abs_domega=float(np.mean(domega)),
                min_clearance=float(min(r['clearance'] for r in log)),
                steps=len(log))


# ---------------------------------------------------------------------------
# Визуализация
# ---------------------------------------------------------------------------
def configure_plotting():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.titlesize': 13, 'legend.fontsize': 10,
                         'axes.labelsize': 12, 'savefig.dpi': 200})


def plot_membership_functions():
    """Рисунок: функции принадлежности всех входов и выходов."""
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.2), layout='constrained')
    panels = [(axes[0, 0], DIST_UNIVERSE, distance_mf(DIST_UNIVERSE),
               'Расстояние до препятствия d, м', 'Входы d_л, d_п, d_пр'),
              (axes[0, 1], BALANCE_UNIVERSE, balance_mf(BALANCE_UNIVERSE),
               'Разность боковых расстояний Δd, м', 'Вход Δd = d_л − d_пр'),
              (axes[1, 0], ANGLE_UNIVERSE, angle_mf(ANGLE_UNIVERSE),
               'Направление на цель θ_ц, град', 'Вход θ_ц'),
              (axes[1, 1], TURN_UNIVERSE, turn_mf(TURN_UNIVERSE),
               'Угол поворота φ, град', 'Выход φ'),
              (axes[2, 0], SPEED_UNIVERSE, speed_mf(SPEED_UNIVERSE),
               'Скорость v, м/с', 'Выход v')]
    axes[2, 1].set_visible(False)
    for ax, universe, terms, xlabel, title in panels:
        for name, mf in terms.items():
            ax.plot(universe, mf, lw=2, label=name)
        ax.set(xlabel=xlabel, ylabel='μ', title=title, ylim=(-0.03, 1.08))
        ax.grid(True, alpha=0.3)
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9.5)
    return fig


def plot_adapted_distance_mf():
    """Рисунок: термы расстояния при минимальном, базовом и максимальном масштабе."""
    fig, ax = plt.subplots(figsize=(8, 4.2), layout='constrained')
    colors = {'близко': 'tab:red', 'средне': 'tab:orange', 'далеко': 'tab:green'}
    for scale, style in ((SCALE_MIN, ':'), (1.0, '-'), (SCALE_MAX, '--')):
        for name, mf in distance_mf(DIST_UNIVERSE, scale).items():
            ax.plot(DIST_UNIVERSE, mf, style, color=colors[name], lw=1.8,
                    label=f'{name}, s = {scale:.1f}')
    ax.set(xlabel='Расстояние d, м', ylabel='μ', ylim=(-0.03, 1.08))
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    return fig


def plot_control_surface():
    """Рисунок: поверхности φ(d_п, θ_ц) и v(d_п, θ_ц) при свободных боках."""
    navigator = FuzzyNavigator()
    d_values = np.linspace(0.0, 6.0, 31)
    a_values = np.linspace(-180.0, 180.0, 37)
    turn = np.zeros((len(a_values), len(d_values)))
    speed = np.zeros_like(turn)
    for i, a in enumerate(a_values):
        for j, d in enumerate(d_values):
            turn[i, j], speed[i, j] = navigator.compute(6.0, d, 6.0, a)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    for ax, data, title, cmap in ((axes[0], turn, 'Угол поворота φ, град', 'coolwarm'),
                                   (axes[1], speed, 'Скорость v, м/с', 'viridis')):
        mesh = ax.pcolormesh(d_values, a_values, data, shading='auto', cmap=cmap)
        fig.colorbar(mesh, ax=ax)
        ax.set(xlabel='d_п, м', ylabel='θ_ц, град', title=title)
    return fig


def draw_obstacles(ax, scenario, t=0.0, alpha=0.85, color='#7f8c99'):
    for o in scenario.obstacles:
        ax.add_patch(plt.Circle(o.center(t), o.radius, color=color, alpha=alpha, lw=0))


def plot_trajectory(scenario, logs, labels):
    """Траектории робота: старт, цель(и), препятствия; для подвижных — их пути."""
    fig, ax = plt.subplots(figsize=(7.6, 7.2), layout='constrained')
    moving = [o for o in scenario.obstacles if o.moving]
    colors = ['tab:blue', 'tab:orange']
    if moving:
        main_log = logs[0]
        snap_times = np.linspace(0.0, main_log[-1]['t'], 4)
        for o in scenario.obstacles:
            if not o.moving:
                ax.add_patch(plt.Circle((o.x, o.y), o.radius, color='#7f8c99', alpha=0.85))
                continue
            tt = np.linspace(0, o.period, 100)
            path = np.array([o.center(v) for v in tt])
            ax.plot(path[:, 0], path[:, 1], color='#7f8c99', ls=':', lw=1)
            for k, ts in enumerate(snap_times):
                ax.add_patch(plt.Circle(o.center(ts), o.radius, color='#7f8c99',
                                        alpha=0.15 + 0.22 * k, lw=0))
        index = [int(np.argmin([abs(r['t'] - ts) for r in main_log])) for ts in snap_times]
        for k, i in enumerate(index):
            r = main_log[i]
            ax.plot(r['x'], r['y'], 'o', ms=7, color='tab:blue', mec='white',
                    alpha=0.35 + 0.2 * k, zorder=6)
            ax.annotate(f"t={r['t']:.0f} с", (r['x'], r['y']), xytext=(6, -12),
                        textcoords='offset points', fontsize=9)
    else:
        draw_obstacles(ax, scenario)
    contact_shown = False
    for log, label, color in zip(logs, labels, colors):
        xy = np.array([[r['x'], r['y']] for r in log])
        ax.plot(xy[:, 0], xy[:, 1], lw=2, color=color, label=label, zorder=5)
        flags = [r['contact'] for r in log]
        starts = [i for i, f in enumerate(flags) if f and (i == 0 or not flags[i - 1])]
        for i in starts:
            ax.plot(*xy[i], 'X', ms=11, color=color, mec='black', mew=1, zorder=9,
                    label=None if contact_shown else 'Столкновение')
            contact_shown = True
    ax.plot(*scenario.start, 's', ms=10, color='tab:green', label='Старт A', zorder=7)
    for k, (t_start, g) in enumerate(scenario.goals):
        marker_label = 'Цель B' if len(scenario.goals) == 1 else (
            f'Цель B{k + 1} (с t = {t_start:.0f} с)')
        ax.plot(*g, '*', ms=17, color='tab:red' if k == len(scenario.goals) - 1
                else '#e6a0a0', label=marker_label, zorder=7)
    if len(scenario.goals) > 1:
        t_change = scenario.goals[1][0]
        for log, color in zip(logs, colors):
            r = min(log, key=lambda row: abs(row['t'] - t_change))
            ax.plot(r['x'], r['y'], 'D', ms=7, color=color, mec='black', zorder=8)
        ax.plot([], [], 'D', ms=7, color='white', mec='black', label='Момент смены цели')
    ax.set(xlim=(0, FIELD_SIZE[0]), ylim=(0, FIELD_SIZE[1]), aspect='equal',
           xlabel='x, м', ylabel='y, м')
    ax.grid(True, alpha=0.2)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.95)
    return fig


def plot_signals(log, title=None):
    """Рисунок: показания датчиков, угол поворота и скорость во времени."""
    t = [r['t'] for r in log]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True, layout='constrained')
    for key, label in (('d_left', 'd_л'), ('d_front', 'd_п'), ('d_right', 'd_пр')):
        axes[0].plot(t, [r[key] for r in log], lw=1.5, label=label)
    axes[0].set(ylabel='Расстояние, м')
    axes[0].legend(ncol=3, loc='lower right')
    axes[1].plot(t, [r['turn'] for r in log], lw=1.5, color='tab:purple', label='φ')
    axes[1].plot(t, [r['goal_angle'] / 4 for r in log], lw=1, ls='--',
                 color='tab:gray', label='θ_ц / 4')
    axes[1].set(ylabel='Угол, град')
    axes[1].legend(loc='upper right')
    axes[2].plot(t, [r['speed'] for r in log], lw=1.5, color='tab:green')
    axes[2].set(ylabel='v, м/с', xlabel='Время t, с')
    for ax in axes:
        ax.grid(True, alpha=0.3)
    if title:
        axes[0].set_title(title)
    return fig


def plot_adaptation(log_fixed, log_adaptive):
    """Рисунок: сложность среды, масштаб термов и скорость двух регуляторов."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True, layout='constrained')
    ta = [r['t'] for r in log_adaptive]
    axes[0].plot(ta, [r['complexity'] for r in log_adaptive], lw=1.8, color='tab:red')
    axes[0].set(ylabel='Сложность C')
    axes[1].plot(ta, [r['scale'] for r in log_adaptive], lw=1.8, color='tab:brown')
    axes[1].axhline(1.0, ls='--', color='gray', lw=1)
    axes[1].set(ylabel='Масштаб s')
    axes[2].plot([r['t'] for r in log_fixed], [r['speed'] for r in log_fixed],
                 lw=1.5, label='Без адаптации')
    axes[2].plot(ta, [r['speed'] for r in log_adaptive], lw=1.5, label='С адаптацией')
    axes[2].set(ylabel='v, м/с', xlabel='Время t, с')
    axes[2].legend(loc='lower right')
    for ax in axes:
        ax.grid(True, alpha=0.3)
    return fig


def plot_series(rows):
    """Рисунок: сравнение регуляторов в серии случайных сред."""
    kinds = ['static', 'moving', 'goal_change']
    names = ['Статические', 'Движущиеся', 'Смена\nцели']
    metrics = [('length', 'Длина пути, м'), ('mean_abs_domega', '|dω/dt|, град/с²'),
               ('min_clearance', 'Мин. зазор, м')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout='constrained')
    width = 0.36
    x = np.arange(len(kinds))
    for ax, (key, label) in zip(axes, metrics):
        for k, (adaptive, name, color) in enumerate(((False, 'Без адаптации', '#7fb3d5'),
                                                      (True, 'С адаптацией', '#f5b77a'))):
            data = [[r[key] for r in rows if r['scenario'] == kind
                     and r['adaptive'] == adaptive and r[key] is not None]
                    for kind in kinds]
            means = [np.mean(d) for d in data]
            stds = [np.std(d, ddof=1) if len(d) > 1 else 0 for d in data]
            ax.bar(x + (k - 0.5) * width, means, width, yerr=stds, capsize=3,
                   color=color, label=name, edgecolor='#555555', lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel(label)
        ax.grid(True, axis='y', alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=2)
    return fig


def save_figure(figure, path, show=False):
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


# ---------------------------------------------------------------------------
# Сценарии и серия опытов
# ---------------------------------------------------------------------------
def run_scenarios(output_dir, images_dir, show=False):
    """Три основных сценария, каждый без адаптации и с адаптацией."""
    results = []
    logs_by_name = {}
    for scenario in (static_scenario(), moving_scenario(), goal_change_scenario()):
        logs = []
        for adaptive in (False, True):
            log, metrics = simulate(scenario, adaptive)
            logs.append(log)
            results.append(metrics)
            write_csv(Path(output_dir) / f'{scenario.name}_{"adaptive" if adaptive else "fixed"}.csv', log)
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
        logs_by_name[scenario.name] = logs
        save_figure(plot_trajectory(scenario, logs, ['Без адаптации', 'С адаптацией']),
                    Path(images_dir) / f'trajectory_{scenario.name}.png', show)
    save_figure(plot_signals(logs_by_name['static'][0]),
                Path(images_dir) / 'signals_static.png', show)
    save_figure(plot_adaptation(*logs_by_name['static']),
                Path(images_dir) / 'adaptation_static.png', show)
    write_csv(Path(output_dir) / 'scenario_metrics.csv', results)
    return results


def run_series(output_dir, images_dir, repeats=10, show=False):
    """Серия случайных сред: каждый тип × repeats × два регулятора."""
    rows = []
    for kind in ('static', 'moving', 'goal_change'):
        for seed in range(repeats):
            scenario = random_scenario(kind, seed)
            for adaptive in (False, True):
                _, metrics = simulate(scenario, adaptive)
                metrics['seed'] = seed
                rows.append(metrics)
            print(f'серия: {kind}, seed={seed}', flush=True)
    write_csv(Path(output_dir) / 'series_runs.csv', rows)
    summary = []
    for kind in ('static', 'moving', 'goal_change'):
        for adaptive in (False, True):
            group = [r for r in rows if r['scenario'] == kind and r['adaptive'] == adaptive]
            times = [r['time'] for r in group if r['time'] is not None]
            summary.append(dict(
                scenario=kind, adaptive=adaptive, runs=len(group),
                reached=sum(r['reached'] for r in group),
                length_mean=float(np.mean([r['length'] for r in group])),
                time_mean=float(np.mean(times)) if times else None,
                collisions_total=int(sum(r['collisions'] for r in group)),
                runs_with_collisions=int(sum(r['collisions'] > 0 for r in group)),
                total_turn_mean=float(np.mean([r['total_turn'] for r in group])),
                domega_mean=float(np.mean([r['mean_abs_domega'] for r in group])),
                clearance_mean=float(np.mean([r['min_clearance'] for r in group]))))
    write_csv(Path(output_dir) / 'series_summary.csv', summary)
    save_figure(plot_series(rows), Path(images_dir) / 'series_comparison.png', show)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['all', 'scenarios', 'series', 'mf'],
                        default='all', help='all: весь отчёт; scenarios: три сценария; '
                        'series: серия случайных сред; mf: графики функций принадлежности')
    parser.add_argument('--repeats', type=int, default=10,
                        help='Число случайных сред каждого типа в серии')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent,
                        help='Папка, внутри которой создаются results и images')
    parser.add_argument('--show', action='store_true', help='Показать графики в окнах')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('Число повторов должно быть >= 1')
    if not args.show:
        plt.switch_backend('Agg')
    configure_plotting()
    root = args.output.resolve()
    results_dir, images_dir = root / 'results', root / 'images'
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ('all', 'mf'):
        save_figure(plot_membership_functions(), images_dir / 'membership.png', args.show)
        save_figure(plot_adapted_distance_mf(), images_dir / 'membership_adaptive.png', args.show)
        save_figure(plot_control_surface(), images_dir / 'control_surface.png', args.show)
    if args.mode in ('all', 'scenarios'):
        run_scenarios(results_dir, images_dir, args.show)
    if args.mode in ('all', 'series'):
        run_series(results_dir, images_dir, args.repeats, args.show)
    print(f'Результаты: {results_dir}\nРисунки: {images_dir}', flush=True)
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
