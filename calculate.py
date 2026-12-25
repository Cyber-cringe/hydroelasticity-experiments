"""Вычислительные эксперименты по задачам гидроупругости.

Запуск:
    python calculate.py
"""

import argparse
import csv
import math
import os
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "data" if ROOT.name == "Программа" else ROOT / "data"

# Параметры консольной полосы
LENGTH = 0.5
WIDTH = 0.05
WATER_DENSITY = 1000.0
THICKNESSES_MM = (2, 4, 6)
MATERIALS = (
    ("Сталь", 210e9, 7850.0),
    ("Алюминий", 70e9, 2700.0),
)

# Параметры плавающей ледяной пластины (изгибно-гравитационные волны)
ICE_MODULUS = 5.0e9
ICE_POISSON = 0.33
ICE_THICKNESS = 1.0
ICE_DENSITY = 917.0
SEA_WATER_DENSITY = 1025.0
WATER_DEPTH = 50.0
GRAVITY = 9.81


def bisect(function, left, right, iterations=80):
    """Возвращает корень на отрезке со сменой знака методом деления пополам."""
    left_value = function(left)
    if left_value * function(right) >= 0:
        raise ValueError("На концах интервала требуются значения разных знаков")
    for _ in range(iterations):
        middle = (left + right) / 2
        value = function(middle)
        if value == 0:
            return middle
        if value * left_value > 0:
            left, left_value = middle, value
        else:
            right = middle
    return (left + right) / 2


def beam_equation(value):
    """Частотная функция консольной балки Эйлера–Бернулли: cosh(λ)cos(λ) + 1."""
    return math.cosh(value) * math.cos(value) + 1.0


def beam_roots():
    """Первые три положительных корня cosh(λ) cos(λ) + 1 = 0."""
    brackets = ((1.8, 1.9), (4.6, 4.8), (7.8, 7.9))
    return [bisect(beam_equation, left, right) for left, right in brackets]


def beam_root():
    """Первый положительный корень cosh(λ) cos(λ) + 1 = 0."""
    return beam_roots()[0]


def beam_mode(root, xi):
    """Нормированная собственная форма консольной балки на ξ = x/L ∈ [0, 1]."""
    sigma = -(math.cos(root) + math.cosh(root)) / (math.sin(root) + math.sinh(root))
    values = (
        np.cos(root * xi) - np.cosh(root * xi)
        + sigma * (np.sin(root * xi) - np.sinh(root * xi))
    )
    return values / np.max(np.abs(values))


def frequencies(
    root,
    modulus,
    density,
    thickness,
    fluid_density=WATER_DENSITY,
    width=WIDTH,
    length=LENGTH,
):
    """Частоты в воздухе и жидкости (Гц), отношение погонных масс и снижение (%).

    Модуль задаётся в паскалях, плотности — в кг/м³, геометрические размеры — в метрах.
    """
    area = width * thickness
    inertia = width * thickness**3 / 12.0
    structural_mass = density * area
    added_mass = fluid_density * math.pi * width**2 / 4.0
    ratio = added_mass / structural_mass
    air = (
        root**2
        / (2.0 * math.pi * length**2)
        * math.sqrt(modulus * inertia / structural_mass)
    )
    water = air / math.sqrt(1.0 + ratio)
    return air, ratio, water, 100.0 * (1.0 - water / air)


def fem_frequency_factors(element_count, modes=3):
    """Возвращает λ_n² для первых `modes` мод единичной консольной балки.

    Координата ξ = x/L безразмерна. Кубические элементы Эрмита имеют по две
    степени свободы на узел: прогиб и производную по ξ.
    """
    step = 1.0 / element_count
    stiffness = np.array(
        [
            [12.0, 6.0 * step, -12.0, 6.0 * step],
            [6.0 * step, 4.0 * step**2, -6.0 * step, 2.0 * step**2],
            [-12.0, -6.0 * step, 12.0, -6.0 * step],
            [6.0 * step, 2.0 * step**2, -6.0 * step, 4.0 * step**2],
        ]
    ) / step**3
    mass = (step / 420.0) * np.array(
        [
            [156.0, 22.0 * step, 54.0, -13.0 * step],
            [22.0 * step, 4.0 * step**2, 13.0 * step, -3.0 * step**2],
            [54.0, 13.0 * step, 156.0, -22.0 * step],
            [-13.0 * step, -3.0 * step**2, -22.0 * step, 4.0 * step**2],
        ]
    )
    size = 2 * (element_count + 1)
    global_stiffness = np.zeros((size, size))
    global_mass = np.zeros((size, size))
    for element in range(element_count):
        dofs = slice(2 * element, 2 * element + 4)
        global_stiffness[dofs, dofs] += stiffness
        global_mass[dofs, dofs] += mass

    cholesky = np.linalg.cholesky(global_mass[2:, 2:])
    transformed = np.linalg.solve(cholesky, global_stiffness[2:, 2:])
    transformed = np.linalg.solve(cholesky, transformed.T).T
    symmetric = (transformed + transformed.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(symmetric)[:modes]
    return [math.sqrt(val) for val in eigenvalues]


def fem_frequency_factor(element_count):
    """Возвращает λ₁² для первой моды единичной консольной балки."""
    return fem_frequency_factors(element_count, modes=1)[0]


def scholte_residual(speed, c_longitudinal, c_shear, density_solid, c_fluid, density_fluid):
    """Невязка дисперсионного уравнения волны Шолте R(c) = 0."""
    shear_ratio = (speed / c_shear) ** 2
    longitudinal_decay = math.sqrt(1.0 - (speed / c_longitudinal) ** 2)
    shear_decay = math.sqrt(1.0 - shear_ratio)
    fluid_decay = math.sqrt(1.0 - (speed / c_fluid) ** 2)
    rayleigh = (2.0 - shear_ratio) ** 2 - 4.0 * longitudinal_decay * shear_decay
    fluid_term = (
        (density_fluid / density_solid)
        * shear_ratio**2
        * longitudinal_decay
        / fluid_decay
    )
    return rayleigh + fluid_term


def scholte_speed(
    c_longitudinal=5900.0,
    c_shear=3200.0,
    density_solid=7800.0,
    c_fluid=1480.0,
    density_fluid=1000.0,
):
    """Скорость волны Шолте (м/с) и модуль невязки (пособие Лукьяненко, пример 2.3)."""
    residual = lambda c: scholte_residual(
        c, c_longitudinal, c_shear, density_solid, c_fluid, density_fluid
    )
    speed = bisect(residual, 1400.0, c_fluid - 1e-6, iterations=90)
    return speed, abs(residual(speed))


def rayleigh_speed(c_longitudinal=5900.0, c_shear=3200.0):
    """Скорость волны Рэлея на свободной границе упругого полупространства (м/с)."""
    def residual(c):
        s = (c / c_shear) ** 2
        return (2.0 - s) ** 2 - 4.0 * math.sqrt(1.0 - (c / c_longitudinal) ** 2) * math.sqrt(1.0 - s)

    return bisect(residual, 0.5 * c_shear, 0.99 * c_shear, iterations=90)


def flexural_gravity_dispersion(k):
    """Угловая частота ω, фазовая и групповая скорости изгибно-гравитационной волны."""
    flexural_rigidity = ICE_MODULUS * ICE_THICKNESS**3 / (12.0 * (1.0 - ICE_POISSON**2))
    tanh_kh = math.tanh(k * WATER_DEPTH)
    sech2_kh = 1.0 / math.cosh(k * WATER_DEPTH) ** 2
    num = (flexural_rigidity * k**4 + SEA_WATER_DENSITY * GRAVITY) * k * tanh_kh
    den = SEA_WATER_DENSITY + ICE_DENSITY * ICE_THICKNESS * k * tanh_kh
    omega = math.sqrt(num / den)

    # Аналитическое дифференцирование ω²(k) для групповой скорости c_gr = dω/dk
    d_kth = tanh_kh + k * WATER_DEPTH * sech2_kh
    d_num = (
        4.0 * flexural_rigidity * k**3 * k * tanh_kh
        + (flexural_rigidity * k**4 + SEA_WATER_DENSITY * GRAVITY) * d_kth
    )
    d_den = ICE_DENSITY * ICE_THICKNESS * d_kth
    d_omega2 = (d_num * den - num * d_den) / (den**2)
    c_ph = omega / k
    c_gr = d_omega2 / (2.0 * omega)
    c_grav = math.sqrt(GRAVITY * k * tanh_kh) / k
    return omega, c_ph, c_gr, c_grav


def save_csv(filename, header, rows):
    with (OUTPUT / filename).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def number(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def write_tex(filename, rows):
    text = "\n".join(" & ".join(row) + r" \\" for row in rows)
    (OUTPUT / filename).write_text(text + "\n\\bottomrule\n", encoding="utf-8")


def register_chart_font(font_path):
    windows_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf"
    candidates = (
        Path(font_path) if font_path else windows_font,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    )
    for candidate in candidates:
        if candidate.is_file():
            pdfmetrics.registerFont(TTFont("Chart", str(candidate)))
            return
    raise FileNotFoundError("Укажите путь к шрифту с кириллицей через параметр --font")


def chart(filename, series, x_label, y_label, x_ticks, y_ticks, log_xy=False):
    """Рисует векторный график в PDF."""
    width, height = 465, 266
    left, right, bottom, top = 62, 444, 44, 215
    pdf = canvas.Canvas(str(OUTPUT / filename), pagesize=(width, height), invariant=1)
    pdf.setTitle(y_label)
    pdf.setFont("Chart", 10)
    ink = HexColor("#19263C")
    grid = HexColor("#DCE3EC")

    if log_xy:
        x_min, x_max = math.log10(x_ticks[0]), math.log10(x_ticks[-1])
        y_min, y_max = math.log10(y_ticks[0]), math.log10(y_ticks[-1])
        x_pos = lambda v: left + (math.log10(v) - x_min) / (x_max - x_min) * (right - left)
        y_pos = lambda v: bottom + (math.log10(v) - y_min) / (y_max - y_min) * (top - bottom)
    else:
        x_min, x_max = x_ticks[0], x_ticks[-1]
        y_min, y_max = y_ticks[0], y_ticks[-1]
        x_pos = lambda v: left + (v - x_min) / (x_max - x_min) * (right - left)
        y_pos = lambda v: bottom + (v - y_min) / (y_max - y_min) * (top - bottom)

    for tick in y_ticks:
        y = y_pos(tick)
        pdf.setStrokeColor(grid)
        pdf.setLineWidth(0.5)
        pdf.line(left, y, right, y)
        pdf.setFillColor(ink)
        lbl = f"{tick:g}" if not log_xy else f"1e{int(round(math.log10(tick)))}"
        pdf.drawRightString(left - 8, y - 3, lbl.replace(".", ","))

    for tick in x_ticks:
        x = x_pos(tick)
        pdf.setStrokeColor(grid)
        pdf.setLineWidth(0.5)
        pdf.line(x, bottom, x, top)
        pdf.setFillColor(ink)
        pdf.drawCentredString(x, bottom - 17, f"{tick:g}".replace(".", ","))

    pdf.setStrokeColor(ink)
    pdf.setLineWidth(0.8)
    pdf.rect(left, bottom, right - left, top - bottom)
    pdf.drawCentredString((left + right) / 2, 10, x_label)
    pdf.drawString(left, 228, y_label)
    pdf.setFont("Chart", 9)

    for index, (label, color, dashed, xs, ys) in enumerate(series):
        pdf.setLineWidth(1.6)
        pdf.setStrokeColor(HexColor(color))
        pdf.setDash([5, 3] if dashed else [])
        path = pdf.beginPath()
        path.moveTo(x_pos(xs[0]), y_pos(ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(x_pos(x), y_pos(y))
        pdf.drawPath(path)
        legend_x = left + (index % 2) * 185
        legend_y = 253 - (index // 2) * 13
        pdf.line(legend_x, legend_y, legend_x + 22, legend_y)
        pdf.setDash()
        pdf.setFillColor(ink)
        pdf.drawString(legend_x + 28, legend_y - 3, label)

    pdf.showPage()
    pdf.save()


def main(font_path=None):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    register_chart_font(font_path)

    roots = beam_roots()
    root = roots[0]

    # 1. Серия из шести вариантов (сталь и алюминий, h = 2, 4, 6 мм)
    rows = []
    for material, modulus, density in MATERIALS:
        for thickness in THICKNESSES_MM:
            rows.append(
                (material, thickness, *frequencies(root, modulus, density, thickness / 1000.0))
            )

    save_csv(
        "frequencies.csv",
        ("material", "thickness_mm", "air_hz", "mass_ratio", "water_hz", "reduction_percent"),
        rows,
    )
    write_tex(
        "frequency-rows.tex",
        (
            (material, str(h), number(air, 2), number(ratio, 3), number(water, 2), number(loss, 1))
            for material, h, air, ratio, water, loss in rows
        ),
    )

    # 2. Зависимость от толщины h ∈ [1, 8] мм
    x_values = np.linspace(1.0, 8.0, 141)
    scan = []
    curves, reductions = [], []
    for (material, modulus, density), color in zip(MATERIALS, ("#245FA5", "#9D3728")):
        values = [frequencies(root, modulus, density, h / 1000.0) for h in x_values]
        air, ratio, water, loss = zip(*values)
        scan.extend(zip([material] * len(x_values), x_values, air, ratio, water, loss))
        curves.extend(
            (
                (f"{material}, воздух", color, True, x_values, air),
                (f"{material}, вода", color, False, x_values, water),
            )
        )
        reductions.append((material, color, material == "Алюминий", x_values, loss))
    save_csv(
        "thickness-scan.csv",
        ("material", "thickness_mm", "air_hz", "mass_ratio", "water_hz", "reduction_percent"),
        scan,
    )
    chart(
        "frequencies.pdf",
        curves,
        "Толщина h, мм",
        "Первая собственная частота, Гц",
        list(range(1, 9)),
        list(range(0, 31, 5)),
    )
    chart(
        "reduction.pdf",
        reductions,
        "Толщина h, мм",
        "Снижение первой частоты, %",
        list(range(1, 9)),
        list(range(0, 81, 20)),
    )

    # 3. Собственные формы консольной полосы (первые три моды)
    xi_grid = np.linspace(0.0, 1.0, 201)
    modes_data = [beam_mode(r, xi_grid) for r in roots]
    save_csv(
        "modes.csv",
        ("xi", "W1", "W2", "W3"),
        zip(xi_grid, modes_data[0], modes_data[1], modes_data[2]),
    )
    chart(
        "modes.pdf",
        [
            ("Мода 1 (λ₁ = 1,875)", "#245FA5", False, xi_grid, modes_data[0]),
            ("Мода 2 (λ₂ = 4,694)", "#9D3728", True, xi_grid, modes_data[1]),
            ("Мода 3 (λ₃ = 7,855)", "#2A7F54", False, xi_grid, modes_data[2]),
        ],
        "Безразмерная координата ξ = x/L",
        "Нормированный прогиб W_n(ξ)",
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        [-1.0, -0.5, 0.0, 0.5, 1.0],
    )

    # 4. Проверка сходимости МКЭ (первые три моды, N = 2, 4, 8, 16)
    exact_factors = [r**2 for r in roots]
    _, modulus, density = MATERIALS[0]
    steel_air, _, steel_water, _ = frequencies(root, modulus, density, 0.002)
    convergence = []
    convergence_all = []
    for elements in (2, 4, 8, 16):
        factors = fem_frequency_factors(elements, modes=3)
        errors = [abs(f / ex - 1.0) * 100.0 for f, ex in zip(factors, exact_factors)]
        scale = factors[0] / exact_factors[0]
        convergence.append(
            (elements, factors[0], steel_air * scale, steel_water * scale, errors[0])
        )
        convergence_all.append((elements, *errors))
    save_csv(
        "fem-convergence.csv",
        ("elements", "lambda_squared", "steel_2mm_air_hz", "steel_2mm_water_hz", "relative_error_percent"),
        convergence,
    )
    save_csv(
        "fem-convergence-modes.csv",
        ("elements", "err_mode1_pct", "err_mode2_pct", "err_mode3_pct"),
        convergence_all,
    )
    write_tex(
        "fem-rows.tex",
        (
            (str(elements), number(factor, 8), number(air, 6), number(water, 6), number(error, 6))
            for elements, factor, air, water, error in convergence
        ),
    )

    # 5. Волна Шолте (контрольный пример 2.3: сталь–вода и сравнение с алюминий–вода)
    speed, residual = scholte_speed()
    c_rayleigh = rayleigh_speed()
    c_grid = np.linspace(1476.0, 1479.85, 200)
    r_grid = [scholte_residual(c, 5900.0, 3200.0, 7800.0, 1480.0, 1000.0) for c in c_grid]
    save_csv("scholte-curve.csv", ("c_ms", "R_c"), zip(c_grid, r_grid))

    # 6. Изгибно-гравитационные волны
    k_grid = np.linspace(0.005, 0.16, 156)
    fg_rows = [(k, *flexural_gravity_dispersion(k)) for k in k_grid]
    save_csv("dispersion.csv", ("k", "omega", "c_ph", "c_gr", "c_grav"), fg_rows)

    # 7. Автоматические контрольные проверки
    air0, ratio0, water0, loss0 = frequencies(root, modulus, density, 0.002, fluid_density=0.0)
    if not (air0 == water0 and ratio0 == 0.0 and loss0 == 0.0):
        raise RuntimeError("Не выполнена проверка предельного перехода к вакууму")
    errors_m1 = [row[-1] for row in convergence]
    if not all(a > b for a, b in zip(errors_m1, errors_m1[1:])) or errors_m1[-1] >= 0.0001:
        raise RuntimeError("Не подтверждена сходимость первой частоты")
    for _, _, air, ratio, water, _ in rows:
        if not math.isclose((air / water) ** 2, 1.0 + ratio, rel_tol=1e-12):
            raise RuntimeError("Нарушена связь сухой и мокрой частот")
    if abs(speed - 1479.6) > 0.01 or residual > 1e-12:
        raise RuntimeError("Не воспроизведён контрольный пример для волны Шолте")

    summary = (
        f"Beam roots: {roots[0]:.12f}, {roots[1]:.12f}, {roots[2]:.12f}\n"
        f"Beam root residuals: {abs(beam_equation(roots[0])):.3e}, "
        f"{abs(beam_equation(roots[1])):.3e}, {abs(beam_equation(roots[2])):.3e}\n"
        f"Added mass in water (kg/m): {WATER_DENSITY * math.pi * WIDTH**2 / 4.0:.12f}\n"
        f"FEM mode 1 error (N=2..16), %: {', '.join(f'{e:.6f}' for e in errors_m1)}\n"
        f"FEM mode 1..3 errors (N=16), %: {convergence_all[-1][1]:.6f}, "
        f"{convergence_all[-1][2]:.6f}, {convergence_all[-1][3]:.6f}\n"
        f"Scholte speed steel-water (m/s): {speed:.9f} (Rayleigh: {c_rayleigh:.3f})\n"
        f"Scholte equation residual: {residual:.3e}\n"
        "Vacuum limit and analytical frequency-ratio checks: passed\n"
    )
    (OUTPUT / "verification.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", help="Путь к файлу TTF со шрифтом с кириллицей")
    main(parser.parse_args().font)
