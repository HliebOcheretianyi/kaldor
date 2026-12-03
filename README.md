# Модель ділового циклу Калдора з держвидатками як керуванням

Фінальний проєкт з ТСММ, НаУКМА, 2026.
Автори: Очеретяний Глєб, Козаченко Катерина, Єрмолов Дмитро.

Звіт: `report/main.pdf`, презентація: `slides/slides.pdf`.

```
x' = a (tanh x - sigma x - y + g)
y' = tanh x - delta y
```
x — дохід, y — капітал (відхилення від рівноваги), g — держвидатки.

| | |
|---|---|
| Хопф | a_H = delta/(1-sigma) = 2.4 |
| l1 | -1/2 sqrt(delta/((1-sigma)(1-delta(1-sigma)))) = -1.225 < 0 |
| вила | delta(1-sigma) > 1 |
| стабілізація g = -k x | k > 1 - sigma - delta/a = 0.1 (глобально) |
| ПМП vs найкращий g = -kx | J = 0.0494 vs 0.0551 |

Базові параметри: a = 3, sigma = 0.5, delta = 1.2.

## Структура

```
kaldor/model.py      модель, якобіан, рівноваги, формули Хопфа
kaldor/ode.py        Дорманд-Прінс 5(4)
kaldor/branches.py   продовження рівноваг і циклу
kaldor/lyap.py       спектр Ляпунова
kaldor/control.py    зворотний зв'язок, ПМП
check_formulas.py    перевірка формул у sympy
make_figures.py      всі рисунки + figures/results.json (~1.5 хв)
demo.py              демонстрація
tests/
```

## Запуск

```
pip install -r requirements.txt
python check_formulas.py
python -m pytest -q
python make_figures.py
python demo.py --a 3 --k 0.5
python demo.py --a 3 --pmp
```

Звіт: `cd report && pdflatex main.tex` (двічі).
