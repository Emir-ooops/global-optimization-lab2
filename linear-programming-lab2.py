import numpy as np
import time
import math
import matplotlib.pyplot as plt

# -----------------------------
# 1) Безопасная компиляция f(x) из строки
# -----------------------------
def make_function(expr: str):
    """
    expr: строка вида "x + sin(pi*x)" или "x**2 + 3*sin(x)"
    Возвращает функцию f(x), работающую с float или numpy-массивом.
    """
    allowed = {
        # переменные/константы
        "x": None,
        "pi": np.pi,
        "e": np.e,
        # функции numpy
        "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
        "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
        "exp": np.exp, "log": np.log, "log10": np.log10,
        "sqrt": np.sqrt, "abs": np.abs,
        "minimum": np.minimum, "maximum": np.maximum,
        "floor": np.floor, "ceil": np.ceil
    }

    code = compile(expr, "<expr>", "eval")

    def f(x):
        # подставим x в окружение
        env = dict(allowed)
        env["x"] = x
        return eval(code, {"__builtins__": {}}, env)

    return f

# -----------------------------
# 2) Оценка константы Липшица (если L не задан)
# -----------------------------
def estimate_L(f, a, b, n=2000, safety=1.2):
    """
    Грубая оценка L по сетке: max |f(x_i)-f(x_{i-1})|/dx.
    safety > 1 делает запас, чтобы "точно" было липшицево.
    """
    xs = np.linspace(a, b, n)
    ys = f(xs)
    dx = xs[1] - xs[0]
    slopes = np.abs(np.diff(ys)) / dx
    L = safety * float(np.max(slopes))
    # на всякий случай
    if L <= 1e-12:
        L = 1.0
    return L

# -----------------------------
# 3) Пиявский–Шуберт (глобальная оптимизация на отрезке)
# -----------------------------
def piyavskii_shubert(f, a, b, eps=1e-2, L=None, L_safety=1.2, max_iter=2000):
    """
    Возвращает:
    best_x, best_f, iterations, elapsed, history, L_used
    history: список словарей для визуализации (точки, ломаная, границы)
    """
    t0 = time.perf_counter()

    # оценим L, если не задан
    if L is None:
        L = estimate_L(f, a, b, n=2000, safety=L_safety)

    # стартовые точки
    xs = [float(a), float(b)]
    fs = [float(f(a)), float(f(b))]

    def sort_by_x(xs, fs):
        idx = np.argsort(xs)
        xs2 = [xs[i] for i in idx]
        fs2 = [fs[i] for i in idx]
        return xs2, fs2

    xs, fs = sort_by_x(xs, fs)

    best_idx = int(np.argmin(fs))
    best_x = xs[best_idx]
    best_f = fs[best_idx]

    history = []

    for it in range(1, max_iter + 1):
        xs, fs = sort_by_x(xs, fs)

        # найдём интервал с минимальной нижней оценкой m
        m_best = float("inf")
        x_new = None

        for i in range(len(xs) - 1):
            xL, xR = xs[i], xs[i + 1]
            fL, fR = fs[i], fs[i + 1]

            # точка минимума нижней оценки на [xL, xR]
            xstar = 0.5 * (xL + xR) - (fR - fL) / (2.0 * L)

            # ограничим в пределах интервала (на всякий)
            if xstar < xL: xstar = xL
            if xstar > xR: xstar = xR

            # нижняя оценка в минимуме на интервале
            m = 0.5 * (fL + fR) - 0.5 * L * (xR - xL)

            if m < m_best:
                m_best = m
                x_new = xstar

        # критерий остановки: разрыв между лучшим значением и лучшей нижней оценкой
        gap = best_f - m_best
        history.append({
            "it": it,
            "xs": xs.copy(),
            "fs": fs.copy(),
            "best_x": best_x,
            "best_f": best_f,
            "m_best": m_best,
            "gap": gap
        })

        if gap <= eps:
            break

        # добавим новую точку (если уже есть — чуть сдвинем)
        fx_new = float(f(x_new))

        # анти-дубликаты
        if any(abs(x_new - xx) < 1e-15 for xx in xs):
            # сдвиг на очень маленькую величину
            x_new = float(np.nextafter(x_new, b))
            fx_new = float(f(x_new))

        xs.append(float(x_new))
        fs.append(float(fx_new))

        # обновим лучший
        if fx_new < best_f:
            best_f = fx_new
            best_x = x_new

    elapsed = time.perf_counter() - t0
    return best_x, best_f, it, elapsed, history, L

# -----------------------------
# 4) Визуализация: функция + точки + "нижняя ломаная"
# -----------------------------
def plot_result(f, a, b, history, L, title="Global optimization (Piyavskii–Shubert)", grid=2000):
    last = history[-1]
    xs = np.array(last["xs"])
    fs = np.array(last["fs"])
    best_x = last["best_x"]
    best_f = last["best_f"]

    # график функции
    X = np.linspace(a, b, grid)
    Y = f(X)

    plt.figure(figsize=(11, 6))
    plt.plot(X, Y, label="f(x)")

    # точки выборки
    plt.scatter(xs, fs, s=25, label="Sampled points")

    # отметим найденный минимум
    plt.scatter([best_x], [best_f], s=80, marker="*", label=f"Best ≈ ({best_x:.6g}, {best_f:.6g})")

    # построим нижнюю ломаную g(x)=max_i (f_i - L|x-x_i|)
    # (рисуем по плотной сетке)
    cones = []
    for xi, fi in zip(xs, fs):
        cones.append(fi - L * np.abs(X - xi))
    G = np.max(np.vstack(cones), axis=0)
    plt.plot(X, G, linestyle="--", label="Lower bound g(x)")

    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("value")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

# -----------------------------
# 5) Демонстрация на тестовой функции (Растригин 1D)
# -----------------------------
# Растригин 1D: f(x)=10 + x^2 - 10*cos(2*pi*x) (много локальных минимумов)
expr = "10 + x**2 - 10*cos(2*pi*x)"
f = make_function(expr)

a, b = -5.12, 5.12
eps = 0.01

best_x, best_f, iters, elapsed, hist, L_used = piyavskii_shubert(f, a, b, eps=eps, L=None, max_iter=5000)

print("Function:", expr)
print("Interval:", (a, b))
print("eps:", eps)
print("L used:", L_used)
print("best_x:", best_x)
print("best_f:", best_f)
print("iterations:", iters)
print("time (s):", elapsed)

plot_result(f, a, b, hist, L_used, title=f"Rastrigin 1D, eps={eps}, iters={iters}")
