# Эксперименты

Единое актуальное описание: [отчёт](../report/report.md), разделы 2–8. Здесь — навигация по воспроизводимым сериям.

| Серия | География | Train / validation / test, поездки | Протокол | Результаты |
|---|---|---|---|---|
| small | 5 borough | 1 000 / 200 / 300 | [small](protocols/PROTOCOL_HVFHV_SMALL.md) | [файлы](../results/hvfhv_small/) |
| balanced | 3 макрозоны, фиксированные доли | 10 000 и 1 000 / 2 000 / 3 000 | [balanced](protocols/PROTOCOL_HVFHV_BALANCED.md) | [файлы](../results/hvfhv_balanced/) |
| scale | Те же 3 макрозоны и доли | 100 000 и 1 000 / 2 000 / 30 000 | [scale](protocols/PROTOCOL_HVFHV_SCALE.md) | [файлы](../results/hvfhv_scale/) |

Ступень 300 000 train подготовлена до test, но не оценивалась после успеха 100 000. Основной контраст scale — объём обучения при общем test; сравнивать абсолютные доходы разных серий как эффект одного фактора нельзя.

Синтетические серии v1/v2 находятся в [junk/synthetic](../junk/synthetic/); они не входят в актуальную оценку.
