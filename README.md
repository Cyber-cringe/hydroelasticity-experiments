# Вычислительные эксперименты по теме «Задачи гидроупругости»

- **Автор:** Клейменов Артём Витальевич, группа ПМ-м-о-251, направление 01.04.04 «Прикладная математика и информатика», КФУ имени В. И. Вернадского (Физико-технический институт, кафедра математического анализа).
- **Научный руководитель:** к.ф.-м.н., доцент кафедры математического анализа Лукьяненко В. А.
- **Лицензия:** MIT (см. `LICENSE`).
- **DOI (Zenodo):** [10.5281/zenodo.25618360](https://doi.org/10.5281/zenodo.25618360)

## Состав репозитория

- `calculate.py` — расчётная программа на Python (NumPy, ReportLab). Автоматически формирует все таблицы, журнал проверок и графики в каталоге `data/`.
- `data/` — результаты вычислительных экспериментов:
  - CSV-таблицы: `dispersion.csv`, `scholte-curve.csv`, `modes.csv`, `frequencies.csv`, `thickness-scan.csv`, `fem-convergence.csv`, `fem-convergence-modes.csv`;
  - строки таблиц для LaTeX: `frequency-rows.tex`, `fem-rows.tex`, `fem-modes-rows.tex`;
  - векторные графики (PDF): `dispersion.pdf`, `scholte.pdf`, `modes.pdf`, `frequencies.pdf`, `reduction.pdf`, `fem-convergence.pdf`;
  - журнал контрольных проверок: `verification.txt`.
- `.zenodo.json` — метаданные для автоматической архивации релиза на Zenodo.
- `LICENSE` — текст лицензии MIT.

## Воспроизведение расчётов

```bash
python -m pip install numpy reportlab
python calculate.py
```

При запуске все выходные файлы сохраняются в папку `data/`.

## Цитирование

```text
Клейменов А. В. Вычислительные эксперименты по теме «Задачи гидроупругости» [Электронный ресурс]. — 2026. — DOI: 10.5281/zenodo.25618360. — URL: https://github.com/Cyber-cringe/hydroelasticity-experiments
```
