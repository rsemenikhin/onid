import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


out_dir = Path("beam_search_outputs")
out_dir.mkdir(exist_ok=True)

d0 = 12
m = 6
t_max = 20
n_exp = 5000
seed = 42


def run_model(B, sigma_h):
    rng = np.random.default_rng(seed + int(100 * B + 1000 * sigma_h))

    solved = 0
    steps_ok = []
    expanded_all = []
    generated_all = []
    best_all = []

    for _ in range(n_exp):
        beam = np.array([d0], dtype=int)
        expanded = 0
        generated = 0
        best = d0

        for step in range(1, t_max + 1):
            expanded += len(beam)

            children = np.repeat(beam, m)
            children[::m] = np.maximum(children[::m] - 1, 0)
            generated += len(children)

            if sigma_h == 0:
                score = children.astype(float)
            else:
                score = children + rng.normal(0, sigma_h, len(children))

            k = min(B, len(children))
            ind = np.argpartition(score, k - 1)[:k]
            beam = np.sort(children[ind])
            best = min(best, int(beam[0]))

            if best == 0:
                solved += 1
                steps_ok.append(step)
                break

        expanded_all.append(expanded)
        generated_all.append(generated)
        best_all.append(best)

    return {
        "beam_width": B,
        "sigma_h": sigma_h,
        "success_rate": 100 * solved / n_exp,
        "avg_steps_success": np.mean(steps_ok) if steps_ok else float("nan"),
        "avg_expanded": np.mean(expanded_all),
        "avg_generated": np.mean(generated_all),
        "avg_best_distance": np.mean(best_all),
        "solved_runs": solved,
        "total_runs": n_exp,
    }


def theory_row(B):
    expanded = 1 + B * (d0 - 1)
    generated = m * expanded
    return {
        "beam_width": B,
        "success_theor": 100.0,
        "steps_theor": float(d0),
        "expanded_theor": float(expanded),
        "generated_theor": float(generated),
    }


def fmt(x):
    if isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if math.isnan(x):
        return "-"
    return f"{x:.2f}"


def print_table(title, headers, rows, lines):
    lines.append(title)
    print(title)

    rows = [[fmt(x) for x in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in rows:
        for i in range(len(row)):
            widths[i] = max(widths[i], len(row[i]))

    head = " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers)))
    sep = "-" * len(head)
    lines.extend([head, sep])
    print(head)
    print(sep)

    for row in rows:
        line = " | ".join(row[i].ljust(widths[i]) for i in range(len(row)))
        lines.append(line)
        print(line)

    lines.append("")
    print()


def get_font(size):
    for name in [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_plot(draw, box, x, y, title, x_label, color, y_max=None):
    left, top, width, height = box
    font_title = get_font(18)
    font_text = get_font(14)

    draw.text((left, top - 28), title, fill="black", font=font_title)
    draw.line((left, top + height, left + width, top + height), fill="black", width=2)
    draw.line((left, top, left, top + height), fill="black", width=2)

    x_min = min(x)
    x_max = max(x)
    y_min = 0
    if y_max is None:
        y_max = max(y) * 1.15
    if y_max <= 0:
        y_max = 1

    for i in range(6):
        y_val = y_max * (5 - i) / 5
        y_pos = top + height * i / 5
        draw.line((left, y_pos, left + width, y_pos), fill="#dddddd", width=1)
        draw.text((left - 38, y_pos - 8), fmt(y_val), fill="gray", font=font_text)

    points = []
    for xi, yi in zip(x, y):
        if x_max == x_min:
            px = left + width / 2
        else:
            px = left + width * (xi - x_min) / (x_max - x_min)
        py = top + height * (1 - (yi - y_min) / (y_max - y_min))
        points.append((px, py))

        label = fmt(xi)
        draw.line((px, top + height, px, top + height + 4), fill="black", width=1)
        draw.text((px - 8, top + height + 8), label, fill="gray", font=font_text)

    if len(points) > 1:
        draw.line(points, fill=color, width=3)
    for px, py in points:
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color, outline=color)

    draw.text((left + width // 2 - 45, top + height + 28), x_label, fill="black", font=font_text)


def make_figure(width_rows, sigma_rows):
    img = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(img)
    font_big = get_font(24)
    font_small = get_font(16)

    draw.text((50, 25), "Результаты имитационного моделирования лучевого поиска", fill="black", font=font_big)
    draw.text((50, 60), "Слева: влияние ширины луча при sigma_h = 1.2. Справа: влияние ошибки эвристики при B = 4.", fill="gray", font=font_small)

    draw_plot(
        draw,
        (80, 130, 560, 280),
        [row["beam_width"] for row in width_rows],
        [row["success_rate"] for row in width_rows],
        "Вероятность успеха, %",
        "Ширина луча B",
        "#1d4ed8",
        100,
    )
    draw_plot(
        draw,
        (760, 130, 560, 280),
        [row["beam_width"] for row in width_rows],
        [row["avg_expanded"] for row in width_rows],
        "Среднее число расширенных состояний",
        "Ширина луча B",
        "#059669",
    )
    draw_plot(
        draw,
        (80, 520, 560, 280),
        [row["sigma_h"] for row in sigma_rows],
        [row["success_rate"] for row in sigma_rows],
        "Влияние ошибки эвристики на успех",
        "sigma_h",
        "#dc2626",
        100,
    )
    draw_plot(
        draw,
        (760, 520, 560, 280),
        [row["sigma_h"] for row in sigma_rows],
        [row["avg_steps_success"] for row in sigma_rows],
        "Среднее число шагов до решения",
        "sigma_h",
        "#7c3aed",
    )

    img.save(out_dir / "beam_search_summary.png")


beam_vals = [1, 2, 4, 6]
sigma_vals = [0.0, 0.6, 1.0, 1.4]

width_rows = [run_model(B, 1.2) for B in beam_vals]
sigma_rows = [run_model(4, sigma_h) for sigma_h in sigma_vals]
verification_rows = []

for B in beam_vals:
    theor = theory_row(B)
    exp = run_model(B, 0.0)
    verification_rows.append(
        {
            "beam_width": B,
            "success_theor": theor["success_theor"],
            "success_exp": exp["success_rate"],
            "steps_theor": theor["steps_theor"],
            "steps_exp": exp["avg_steps_success"],
            "expanded_theor": theor["expanded_theor"],
            "expanded_exp": exp["avg_expanded"],
            "generated_theor": theor["generated_theor"],
            "generated_exp": exp["avg_generated"],
        }
    )

pd.DataFrame(width_rows).to_csv(out_dir / "beam_width_experiment.csv", index=False)
pd.DataFrame(sigma_rows).to_csv(out_dir / "heuristic_quality_experiment.csv", index=False)
pd.DataFrame(verification_rows).to_csv(out_dir / "verification_table.csv", index=False)

make_figure(width_rows, sigma_rows)

summary = {
    "params": {
        "initial_distance": d0,
        "branching_factor": m,
        "step_limit": t_max,
        "simulations": n_exp,
        "seed": seed,
    },
    "beam_width_experiment": width_rows,
    "heuristic_quality_experiment": sigma_rows,
    "verification": verification_rows,
}

with open(out_dir / "results_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

lines = []
line = "=" * 78
print(line)
print("ВЫЧИСЛИТЕЛЬНЫЙ ЭКСПЕРИМЕНТ: ИМИТАЦИОННАЯ МОДЕЛЬ ЛУЧЕВОГО ПОИСКА")
print(line)
lines.extend([line, "ВЫЧИСЛИТЕЛЬНЫЙ ЭКСПЕРИМЕНТ: ИМИТАЦИОННАЯ МОДЕЛЬ ЛУЧЕВОГО ПОИСКА", line])

info = f"Параметры модели: d0 = {d0}, m = {m}, T_max = {t_max}, M = {n_exp}, seed = {seed}"
print(info)
print()
lines.extend([info, ""])

print_table(
    "Эксперимент 1. Влияние ширины луча при sigma_h = 1.2",
    ["B", "sigma_h", "P_усп, %", "L_усп", "N_расш", "d_min"],
    [
        [row["beam_width"], row["sigma_h"], row["success_rate"], row["avg_steps_success"], row["avg_expanded"], row["avg_best_distance"]]
        for row in width_rows
    ],
    lines,
)

print_table(
    "Эксперимент 2. Влияние ошибки эвристики при B = 4",
    ["sigma_h", "P_усп, %", "L_усп", "N_расш", "d_min"],
    [
        [row["sigma_h"], row["success_rate"], row["avg_steps_success"], row["avg_expanded"], row["avg_best_distance"]]
        for row in sigma_rows
    ],
    lines,
)

print_table(
    "Верификация модели при sigma_h = 0",
    ["B", "P_теор, %", "P_эксп, %", "L_теор", "L_эксп", "N_теор", "N_эксп"],
    [
        [row["beam_width"], row["success_theor"], row["success_exp"], row["steps_theor"], row["steps_exp"], row["expanded_theor"], row["expanded_exp"]]
        for row in verification_rows
    ],
    lines,
)

tail = [
    "Графики сохранены: beam_search_outputs\\beam_search_summary.png",
    "Числовые результаты: beam_search_outputs\\results_summary.json",
]
for item in tail:
    print(item)
    lines.append(item)

with open(out_dir / "results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
