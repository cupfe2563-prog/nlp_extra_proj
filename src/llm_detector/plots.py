from __future__ import annotations

import hashlib
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image

from llm_detector.config import CC_REPORTS as REPORTS
from llm_detector.config import ROOT

FIGURES = ROOT / "reports/figures/prevalence"

COLORS = ["#0072B2", "#B35A00", "#555555"]


def save_figure(figure: Figure, name: str, description: str) -> dict:
    path = FIGURES / f"{name}.png"
    figure.savefig(path, dpi=300, facecolor="white", transparent=False)
    with Image.open(path) as image:
        size = list(image.size)
        dpi = list(image.info.get("dpi", []))
    plt.close(figure)
    return {
        "name": name,
        "files": [str(path.relative_to(ROOT))],
        "description": description,
        "png_pixels": size,
        "png_dpi": dpi,
    }


def format_axis(axis: Axes, title: str) -> None:
    axis.set(title=title, ylabel="Доля, %", ylim=(0, 100))
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)


def main() -> None:
    matplotlib.use("Agg")
    FIGURES.mkdir(parents=True, exist_ok=True)
    yearly = pd.read_csv(REPORTS / "year_lang.csv")
    sanity = pd.read_csv(REPORTS / "sanity_by_year.csv")
    scenarios = pd.read_csv(REPORTS / "estimates_all.csv")
    domains = pd.read_csv(REPORTS / "domain.csv")
    own_rates = pd.read_csv(REPORTS / "calibration_own_test.csv").set_index("lang")
    order = pd.read_csv(REPORTS / "domain_selection.csv").domain.tolist()
    manifest = []
    with plt.rc_context(
        {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none"}
    ):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
        for axis, lang in zip(axes, ["en", "ru"]):
            part = yearly[yearly.lang == lang].sort_values("year")
            axis.plot(
                part.year, part.raw_share * 100, "o-", color=COLORS[0], label="Положительные голоса"
            )
            axis.plot(
                part.year,
                part.corrected_share * 100,
                "s--",
                color=COLORS[1],
                label="Условная поправка",
            )
            axis.set_xticks(
                part.year,
                [f"{int(year)}\nn={int(n)}" for year, n in zip(part.year, part.n)],
                fontsize=8,
            )
            format_axis(axis, lang.upper())
        axes[0].legend(fontsize=9)
        figure.suptitle("Годовой срез: ранний контроль не пройден")
        manifest.append(
            save_figure(
                figure,
                "year_language",
                "EN и RU: доля положительных голосов и условная поправка по годам; n указан у каждого года. Ранние значения не близки к нулю.",
            )
        )
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
        for axis, lang in zip(axes, ["en", "ru"]):
            part = sanity[
                (sanity.lang == lang) & (sanity.scenario == "public_lang_length")
            ].sort_values("year")
            axis.plot(
                part.year, part.raw_share * 100, "o-", color=COLORS[0], label="Наблюдаемые голоса"
            )
            axis.plot(
                part.year,
                part.expected_all_human_positive_share * 100,
                "s--",
                color=COLORS[2],
                label="Ожидаемо при p=0",
            )
            axis.set_xticks(part.year.astype(int))
            format_axis(axis, f"{lang.upper()}, 2018–2021")
        axes[0].legend(fontsize=9)
        figure.suptitle("Sanity check: наблюдаемая частота выше ожидаемого FPR")
        manifest.append(
            save_figure(
                figure,
                "sanity_check",
                "В ранние годы наблюдаемая доля положительных голосов выше FPR, перенесённого с публичных внешних фолдов с учётом длины и языка.",
            )
        )
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharey=True)
        names = ["public_lang_length", "public_lang_only", "own_test_deployed"]
        labels = ["Публичная: язык + длина", "Публичная: язык", "Собственный тест"]
        for axis, lang in zip(axes, ["en", "ru"]):
            for name, label, color, marker in zip(names, labels, COLORS, ["o-", "s--", "^:"]):
                part = scenarios[
                    (scenarios.slice == "year_lang")
                    & (scenarios.lang == lang)
                    & (scenarios.scenario == name)
                ].sort_values("year")
                axis.plot(part.year, part.corrected_share * 100, marker, color=color, label=label)
            axis.set_xticks(yearly.year.unique().astype(int))
            format_axis(axis, lang.upper())
            gap = own_rates.loc[lang, "youden"]
            if gap <= 0.1 + 1e-12:
                axis.text(
                    0.03,
                    0.06,
                    f"Собственный тест: нет оценки\nTPR − FPR = {gap:.2f}",
                    transform=axis.transAxes,
                    fontsize=9,
                )
        axes[0].legend(fontsize=8)
        figure.suptitle("Сценарии калибровки: условные оценки, без интервалов")
        manifest.append(
            save_figure(
                figure,
                "calibration_scenarios",
                "Три способа калибровки. Для RU собственный тест не даёт устойчивой поправки по заранее выбранному порогу Youden; отсутствующие значения не заменены нулями.",
            )
        )
        part = domains.set_index("domain").loc[order]
        y = np.arange(len(part))
        figure, axes = plt.subplots(1, 2, figsize=(11, 8), layout="constrained", sharey=True)
        axes[0].plot(part.raw_share * 100, y, "o", color=COLORS[0])
        axes[1].plot(part.corrected_unbounded * 100, y, "s", color=COLORS[1])
        axes[0].set_yticks(y, [f"{name}  (n={int(n)})" for name, n in zip(part.index, part.n)])
        axes[0].invert_yaxis()
        axes[0].set(xlim=(-3, 103), xlabel="Положительные голоса, %")
        lower = min(-5, np.floor(part.corrected_unbounded.min() * 10) * 10 - 5)
        upper = max(105, np.ceil(part.corrected_unbounded.max() * 10) * 10 + 5)
        axes[1].set(xlim=(lower, upper), xlabel="Поправка до ограничения, %")
        for axis in axes:
            axis.grid(axis="x", alpha=0.25)
            axis.spines[["top", "right"]].set_visible(False)
        for bound in [0, 100]:
            axes[1].axvline(bound, linestyle="--", linewidth=0.8, color=COLORS[2])
        figure.suptitle("20 крупнейших доменов среза: малые n, калибровка не подтверждена")
        manifest.append(
            save_figure(
                figure,
                "domains",
                "Крупнейшие домены по числу доступных страниц. Слева положительные голоса, справа исходная поправка; видны значения ниже нуля и выше 100%. Порядок задан размером выборки, не результатом детектора.",
            )
        )
    source_files = [
        REPORTS / name
        for name in [
            "year_lang.csv",
            "sanity_by_year.csv",
            "estimates_all.csv",
            "domain.csv",
            "domain_selection.csv",
        ]
    ]
    record = {
        "destination": "course_project_report",
        "uncertainty": "none",
        "matplotlib": matplotlib.__version__,
        "sources": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in source_files
        ],
        "figures": manifest,
    }
    (REPORTS / "figure_manifest.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
