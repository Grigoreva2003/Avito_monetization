"""Render the fixed-geography results as a Markdown report."""
import csv,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];out=R/'results/hvfhv_balanced'
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
hs=json.loads((out/'hypotheses.json').read_text());target=json.loads((R/'data/hvfhv_balanced/target_distribution.json').read_text());q=np.array(target['origin_destination_hour_counts']);zones=['Manhattan','Brooklyn + Queens','Bronx + Staten Island']
text='''# HVFHV: больше поездок, три зоны

## Результат

Обучение на 10 000 вместо 1 000 поездок увеличило средний моделируемый доход с 249.79 до 252.40 USD за 8 часов: +2.62 USD (+1.05%), 95% парный интервал [−0.25; 5.38]. Основная гипотеза не подтверждена. При трёх кандидатах большая база, напротив, проигрывает контрольной в трёх сценариях. Увеличение данных само по себе не гарантирует улучшения.

## Данные

Официальные [NYC TLC HVFHV](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), январь–март 2024. Январь: 10 000 train, вложенный контроль 1 000; февраль: общие 2 000 validation; март: общие 3 000 test. Всего 15 000 уникальных реальных записей; контроль не добавляет новых строк. Ранее использованные 1 500 записей исключены. Это новая выборка внутри уже известного марта, не новый временной период.

Три макрозоны, как по числу районов в синтетике; их география и распределение не отождествляются с синтетическими. Целевое распределение 8 часов × 3 отправления × 3 назначения оценено по январю и округлено в 1 000 квот. Во всех выборках доли 72 ячеек совпадают точно. Вероятности доступности также фиксированы. Фактические доли принятых заказов зависят от политики.

| Зона | Отправление, % | Назначение, % |
|---|---:|---:|
'''
for i,z in enumerate(zones):text+=f'| {z} | {q.sum(axis=(0,2))[i]/10:.1f} | {q.sum(axis=(0,1))[i]/10:.1f} |\n'
text+=f'\nМаксимальная погрешность одной целевой ячейки относительно полного отфильтрованного января: {100*target["max_cell_share_error"]:.4f} п.п.\n'
text+='''
## Сетап

Горизонт 480 минут, бюджет 200 км, старт Manhattan. Вознаграждение: driver_pay минус 0.4 USD на километр поездки и подачи; подача фиксирована: 5 минут и 1 км. Время и расход бюджета округляются вверх. Фильтры и модель сохраняются из [предыдущего отчёта](hvfhv.md). Завершённые поездки используются целиком; выплаты, времена и расстояния считаются известными при принятии решения.

ДП — обратная индукция по времени, остатку бюджета и зоне. Для интегрирования по эмпирическому train используется 128 случайных меню на час и зону, максимум три кандидата: увеличение train не увеличивает бюджет численного интегрирования. Сравнения: первый допустимый, порог USD/мин, порог USD/км, ДП, ДП без района с тем же β, ДП с β=1.

20 кандидатов для каждого настраиваемого параметра; отдельная настройка двух ДП по 200 общим февральским полям. Четыре сценария доступности × K∈{1,3}. Модели и параметры зафиксированы в db5aa07 до подготовки мартовской выборки; [протокол](../PROTOCOL_HVFHV_BALANCED.md) — в 5da8f0e. Итоговая оценка: 300 общих мартовских случайных полей, 14 400 выполнений политик на каждый объём обучения.

## Гипотезы

Основная G1: увеличение train повышает доход ДП при volume_q020, K=1. G2: большое ДП лучше порога USD/мин. G3: большое ДП лучше абляции без района. G4: три случайных кандидата лучше одного. G2–G4 — описательные дополнительные сравнения, без поправки на множественность.

| Гипотеза | Разница, USD | 95% интервал | Результат |
|---|---:|---:|---|
'''
for h in hs:text+=f'| {h["hypothesis"]} | {h["difference"]:+.2f} | [{h["ci_low"]:.2f}; {h["ci_high"]:.2f}] | {"Поддержана" if h["supported"] else "Не подтверждена"} |\n'
text+='''
## Все сценарии

| Сценарий | K | ДП train 1 000 | ДП train 10 000 | Разница, USD | 95% интервал |
|---|---:|---:|---:|---:|---:|
'''
for r in rows(out/'sample_size_effect.csv'):text+=f'| {r["scenario"]} | {r["menu_size"]} | {float(r["b_mean"]):.2f} | {float(r["a_mean"]):.2f} | {float(r["difference"]):+.2f} | [{float(r["ci_low"]):.2f}; {float(r["ci_high"]):.2f}] |\n'
text+='''
![Эффект объёма обучения](../figures/hvfhv_balanced/sample_size_effect.png)

## Интерпретация

В основном сценарии большое ДП лучше порога USD/мин на 4.68% и абляции без района на 3.44%. Это преимущество метода в данном сетапе; его нельзя приписать увеличению train, поскольку прямое сравнение с малым ДП незначимо. K=3 увеличивает доход большого ДП на 14.01%, но и простые методы получают пользу от выбора. Все [метрики и базы](../results/hvfhv_balanced/large/summary.csv) опубликованы, включая отрицательные эффекты.

Интервалы — парный bootstrap 5 000 повторов по 300 случайным полям. Они отражают только Monte Carlo при фиксированных реальных выборках, параметрах доступности и обученных моделях. Они не учитывают неопределённость train/test-выборок, 128 меню интегрирования, прогнозов и распределения спроса. Одна вложенная пара train не оценивает средний эффект размера данных по разным обучающим выборкам.

В HVFHV нет истории всех предложенных и отвергнутых заказов конкретного водителя. Смены и альтернативы моделируются, а завершённые поездки являются реальными. Фиксация географии намеренно исключает часть реального сдвига между месяцами. Полученный доход не является причинной оценкой заработка в реальном такси.

## Проверки

Все 15 000 записей сверены с исходными Parquet; проверены точные квоты, вложенность train, непересечение с прошлыми данными и идентичность общих случайных полей. [Протокол проверок](../results/hvfhv_balanced/data_checks.json). Нарушений времени и бюджета: 0 из 28 800 выполнений политик. 19 модульных тестов проходят.

## Воспроизведение

```bash
python -m pip install -r requirements-hvfhv.txt
python -m unittest discover -s tests -q
python -m taxi.hvfhv_balanced_experiment prepare --output .cache/balanced-repeat/large
python -m taxi.hvfhv_balanced_experiment evaluate --output .cache/balanced-repeat/large
python -m taxi.hvfhv_balanced_experiment prepare --config configs/hvfhv_balanced_control.json --prepared data/hvfhv_balanced/control --output .cache/balanced-repeat/control
python -m taxi.hvfhv_balanced_experiment evaluate --config configs/hvfhv_balanced_control.json --prepared data/hvfhv_balanced/control --output .cache/balanced-repeat/control
python -m taxi.hvfhv_balanced_analysis --output .cache/balanced-repeat --figures .cache/balanced-repeat/figures
python scripts/verify_hvfhv_reproduction.py .cache/balanced-repeat/large --reference results/hvfhv_balanced/large
python scripts/verify_hvfhv_reproduction.py .cache/balanced-repeat/control --reference results/hvfhv_balanced/control
```

Для проверки происхождения дополнительно нужны исходные Parquet в `.cache/hvfhv/raw`: `python scripts/check_hvfhv_balanced.py`.
'''
(R/'report/hvfhv_balanced.md').write_text(text)
