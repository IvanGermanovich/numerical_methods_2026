"""Лабораторна робота №10. Методи розв'язання задачі Коші для звичайних диференціальних рівнянь.

Задача Коші: y' = y - x^2 + 1, y(0) = 0.5, x ∈ [0; 2].
Аналітичний розв'язок: y(x) = (x + 1)^2 - 0.5 e^x.

Ч.1. Метод прогнозу і корекції Адамса другого порядку.
Ч.2. Метод Рунге–Кутта четвертого порядку.
"""
import math
import os

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
A, B = 0.0, 2.0
Y0 = 0.5
H_ADAMS = 0.1
H_RK = 1e-2
EPS_CORR = 1e-12      # точність ітерацій на етапі корекції
TOL_ADAMS = 1e-5      # задана точність для автоматичного вибору кроку (Адамс)
TOL_RK = 1e-10        # задана точність для автоматичного вибору кроку (Рунге–Кутта)


def out(name):
    return os.path.join(BASE_DIR, name)


def f(x, y):
    """Права частина рівняння y' = f(x, y)."""
    return y - x * x + 1


def exact(x):
    """Аналітичний розв'язок задачі Коші."""
    return (x + 1) ** 2 - 0.5 * math.exp(x)


# -------------------------------------------------
# Метод Рунге–Кутта четвертого порядку
# -------------------------------------------------
def rk4_step(x, y, h):
    k1 = f(x, y)
    k2 = f(x + h / 2, y + h * k1 / 2)
    k3 = f(x + h / 2, y + h * k2 / 2)
    k4 = f(x + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4(h, a=A, b=B, y0=Y0):
    """Розв'язок методом Рунге–Кутта 4-го порядку з постійним кроком h."""
    n = int(round((b - a) / h))
    xs = [a + i * h for i in range(n + 1)]
    ys = [y0]
    for i in range(n):
        ys.append(rk4_step(xs[i], ys[i], h))
    return np.array(xs), np.array(ys)


def runge_error(h):
    """Локальна похибка за Рунге: φ_n = 16/15 (y_n^(h/2) - y_n^(h)) у вузлах сітки з кроком h."""
    xs, y_h = rk4(h)
    _, y_h2 = rk4(h / 2)
    return xs, 16 / 15 * (y_h2[::2] - y_h)


def rk4_auto(tol, h0=0.1, a=A, b=B, y0=Y0):
    """Автоматичний вибір кроку: порівнюємо один крок h і два кроки h/2.

    Якщо 16/15|y(h/2) - y(h)| > tol — крок зменшуємо вдвічі; якщо < tol/k (k = 2^(s+1) = 32) — збільшуємо вдвічі.
    """
    xs, ys, hs = [a], [y0], []
    x, y, h = a, y0, h0
    while x < b - 1e-12:
        h = min(h, b - x)
        y_big = rk4_step(x, y, h)
        y_half = rk4_step(x + h / 2, rk4_step(x, y, h / 2), h / 2)
        err = 16 / 15 * abs(y_half - y_big)
        if err > tol:
            h /= 2
            continue
        x, y = x + h, y_half
        xs.append(x)
        ys.append(y)
        hs.append(h)
        if err < tol / 32:
            h *= 2
    return np.array(xs), np.array(ys), np.array(hs)


# -------------------------------------------------
# Метод прогнозу і корекції Адамса 2-го порядку
# -------------------------------------------------
def adams_pc(h, a=A, b=B, y0=Y0, eps=EPS_CORR):
    """Прогноз: y_пр = y_n + h/2 (3f_n - f_{n-1}); корекція: y^(i+1) = y_n + h/2 (f(x_{n+1}, y^(i)) + f_n).

    Перший вузол y_1 обчислюється методом Рунге–Кутта. Повертає вузли, розв'язок, прогноз,
    оцінку похибки (y_кор - y_пр) і кількість ітерацій корекції.
    """
    n = int(round((b - a) / h))
    xs = np.array([a + i * h for i in range(n + 1)])
    ys = np.zeros(n + 1)
    yp = np.full(n + 1, np.nan)
    iters = np.zeros(n + 1, dtype=int)
    ys[0] = y0
    ys[1] = rk4_step(xs[0], ys[0], h)
    for i in range(1, n):
        fn, fn1 = f(xs[i], ys[i]), f(xs[i - 1], ys[i - 1])
        y_pr = ys[i] + h / 2 * (3 * fn - fn1)
        y_c = y_pr
        for k in range(1, 100):
            y_new = ys[i] + h / 2 * (f(xs[i + 1], y_c) + fn)
            done = abs(y_new - y_c) <= eps
            y_c = y_new
            if done:
                break
        yp[i + 1] = y_pr
        ys[i + 1] = y_c
        iters[i + 1] = k
    return xs, ys, yp, iters


def adams_auto(tol, h0=0.1, a=A, b=B, y0=Y0):
    """Автоматичний вибір кроку для методу Адамса.

    Локальна похибка кроку оцінюється як |R_кор| = |y_кор - y_пр| / 6. Якщо вона > tol — крок зменшуємо
    вдвічі, якщо < tol/k (k = 2^(s+1) = 8) — збільшуємо вдвічі. Після зміни кроку попередній вузол на
    новій сітці обчислюється одним кроком Рунге–Кутта назад (стартова процедура).
    """
    xs, ys, hs = [a], [y0], []
    h = h0
    x_prev, y_prev = a, y0
    x, y = a + h, rk4_step(a, y0, h)
    xs.append(x)
    ys.append(y)
    hs.append(h)
    while x < b - 1e-12:
        h_try = min(h, b - x)
        if abs(h_try - h) > 1e-15:  # останній крок коротший — перебудовуємо попередній вузол
            x_prev, y_prev = x - h_try, rk4_step(x, y, -h_try)
            h = h_try
        fn, fn1 = f(x, y), f(x_prev, y_prev)
        y_pr = y + h / 2 * (3 * fn - fn1)
        y_c = y_pr
        for _ in range(100):
            y_new = y + h / 2 * (f(x + h, y_c) + fn)
            done = abs(y_new - y_c) <= EPS_CORR
            y_c = y_new
            if done:
                break
        err = abs(y_c - y_pr) / 6
        if err > tol:
            h /= 2
            x_prev, y_prev = x - h, rk4_step(x, y, -h)
            continue
        x_prev, y_prev = x, y
        x, y = x + h, y_c
        xs.append(x)
        ys.append(y)
        hs.append(h)
        if err < tol / 8 and x < b - 1e-12:
            h *= 2
            x_prev, y_prev = x - h, rk4_step(x, y, -h)
    return np.array(xs), np.array(ys), np.array(hs)


def main():
    print("1. Задача Коші: y' = y - x^2 + 1, y(0) = 0.5, x ∈ [0; 2]")
    print("   Аналітичний розв'язок: y(x) = (x + 1)^2 - 0.5 e^x;  y(2) =", f"{exact(2):.12f}")

    # ---------------- Ч.1. Адамс ----------------
    xs, ys, yp, iters = adams_pc(H_ADAMS)
    phi = ys - np.array([exact(x) for x in xs])
    est = (ys - yp) / 6  # оцінка похибки кроку корекції через (y_кор - y_пр)
    print(f"\nЧ.1. Метод прогнозу і корекції Адамса 2-го порядку, h = {H_ADAMS} (y_1 — методом Рунге–Кутта):")
    print("    x   |   y_n (Адамс)   |   y(x_n) точне   |  φ_n = y_n - y(x_n) | (y_кор - y_пр)/6 | ітерацій корекції")
    for i in range(0, len(xs), 2):
        e_str = f"{est[i]: .3e}" if not np.isnan(est[i]) else "      —   "
        print(f"   {xs[i]:4.1f} | {ys[i]:15.10f} | {exact(xs[i]):15.10f} | {phi[i]: .3e}          | {e_str}       | {iters[i]}")
    print(f"   max|φ_n| = {np.max(np.abs(phi)):.3e}")
    print("   Залежність похибки від кроку (Адамс):")
    adams_h = []
    for h in (0.2, 0.1, 0.05, 0.025, 0.0125):
        x_, y_, _, _ = adams_pc(h)
        err = np.max(np.abs(y_ - np.array([exact(v) for v in x_])))
        adams_h.append((h, err))
        print(f"     h = {h:<7g}: max|φ_n| = {err:.3e}")
    for (h1, e1), (h2, e2) in zip(adams_h, adams_h[1:]):
        print(f"     {h1:g} -> {h2:g}: похибка зменшилась у {e1 / e2:.2f} раза")

    xa, ya, ha = adams_auto(TOL_ADAMS)
    err_a = np.max(np.abs(ya - np.array([exact(x) for x in xa])))
    print(f"\n   Автоматичний вибір кроку (задана локальна точність {TOL_ADAMS:g}): кроків = {len(ha)}, "
          f"h від {ha.min():.5g} до {ha.max():.5g}, max|φ_n| = {err_a:.3e}")

    # ---------------- Ч.2. Рунге–Кутта ----------------
    xr, yr = rk4(H_RK)
    phi_r = yr - np.array([exact(x) for x in xr])
    _, phi_runge = runge_error(H_RK)
    print(f"\nЧ.2. Метод Рунге–Кутта 4-го порядку, h = {H_RK:g}:")
    print("    x   |   y_n (РК4)      |   y(x_n) точне   |  φ_n = y_n - y(x_n) | φ_n за Рунге")
    for i in range(0, len(xr), 20):
        print(f"   {xr[i]:4.1f} | {yr[i]:16.12f} | {exact(xr[i]):16.12f} | {phi_r[i]: .3e}          | {phi_runge[i]: .3e}")
    print(f"   max|φ_n| = {np.max(np.abs(phi_r)):.3e}, max|φ_n за Рунге| = {np.max(np.abs(phi_runge)):.3e}")
    print("   Залежність похибки від кроку (РК4):")
    rk_h = []
    for h in (0.2, 0.1, 0.05, 0.02, 0.01, 0.005):
        x_, y_ = rk4(h)
        err = np.max(np.abs(y_ - np.array([exact(v) for v in x_])))
        rk_h.append((h, err))
        print(f"     h = {h:<6g}: max|φ_n| = {err:.3e}")
    for (h1, e1), (h2, e2) in zip(rk_h, rk_h[1:]):
        print(f"     {h1:g} -> {h2:g}: похибка зменшилась у {e1 / e2:.1f} раза (теоретично (h1/h2)^4 = {(h1 / h2) ** 4:.1f})")

    xk, yk, hk = rk4_auto(TOL_RK)
    err_k = np.max(np.abs(yk - np.array([exact(x) for x in xk])))
    print(f"\n   Автоматичний вибір кроку (задана локальна точність {TOL_RK:g}): кроків = {len(hk)}, "
          f"h від {hk.min():.5g} до {hk.max():.5g}, max|φ_n| = {err_k:.3e}")
    h_needed = H_RK * (TOL_RK / np.max(np.abs(phi_runge))) ** 0.25
    print(f"   Оцінка необхідного постійного кроку для точності {TOL_RK:g}: h ≈ {h_needed:.4f}")

    with open(out("solution.txt"), "w", encoding="utf-8") as fh:
        fh.write("# x y_RK4(h=0.01) y_exact phi_n phi_Runge\n")
        for x, y, p, r in zip(xr, yr, phi_r, phi_runge):
            fh.write(f"{x:.2f} {y:.15f} {exact(x):.15f} {p:.6e} {r:.6e}\n")

    # ---------------- Графіки ----------------
    xx = np.linspace(A, B, 300)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    ax.plot(xx, [exact(x) for x in xx], "k", lw=2.5, alpha=0.4, label="точний розв'язок")
    ax.plot(xs, ys, "o", ms=4, label=f"Адамс, h = {H_ADAMS}")
    ax.plot(xr[::10], yr[::10], "s", ms=3, label=f"Рунге–Кутта, h = {H_RK:g}")
    ax.set_title("Розв'язок задачі Коші")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.legend()
    ax = axes[0, 1]
    ax.plot(xs, np.abs(phi), "o-", ms=3, label="|φ_n| = |y_n − y(x_n)|")
    ax.plot(xs, np.abs(est), "s--", ms=3, label="|y_кор − y_пр| / 6")
    ax.set_yscale("log")
    ax.set_title(f"Ч.1. Адамс, h = {H_ADAMS}: похибка")
    ax.set_xlabel("x")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    ax = axes[1, 0]
    ax.plot(xr, np.abs(phi_r), label="|φ_n| (через точний розв'язок)")
    ax.plot(xr, np.abs(phi_runge), "--", label="|φ_n| за Рунге 16/15(y^(h/2) − y^h)")
    ax.set_yscale("log")
    ax.set_title(f"Ч.2. Рунге–Кутта, h = {H_RK:g}: похибка")
    ax.set_xlabel("x")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    ax = axes[1, 1]
    ax.loglog([p[0] for p in adams_h], [p[1] for p in adams_h], "o-", label="Адамс (порядок 2)")
    ax.loglog([p[0] for p in rk_h], [p[1] for p in rk_h], "s-", label="Рунге–Кутта (порядок 4)")
    ax.set_title("Максимальна похибка залежно від кроку h")
    ax.set_xlabel("h")
    ax.set_ylabel("max|φ_n|")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out("errors.png"), dpi=120)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.step(xa[1:], ha, where="pre")
    ax1.set_title(f"Ч.1. Адамс: автоматичний крок h(x), точність {TOL_ADAMS:g}")
    ax1.set_xlabel("x")
    ax1.set_ylabel("h")
    ax1.grid(True)
    ax2.step(xk[1:], hk, where="pre")
    ax2.set_title(f"Ч.2. Рунге–Кутта: автоматичний крок h(x), точність {TOL_RK:g}")
    ax2.set_xlabel("x")
    ax2.set_ylabel("h")
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig(out("step.png"), dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
