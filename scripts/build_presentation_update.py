"""Prepare native Slides edits from the inspected Avito deck and frozen results.

Writes a reviewable batch request file; network writes are performed separately.
"""

import copy
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache/slides-refresh"
DECK = json.loads((WORK / "raw-template.json").read_text())["structuredContent"]
SLIDES = {slide["objectId"]: slide for slide in DECK["slides"]}
ELEMENTS = {
    element["objectId"]: element for slide in DECK["slides"] for element in slide["pageElements"]
}
REQUESTS = []
PLAN = []
DARK = {"red": 0.035, "green": 0.065, "blue": 0.15}
GREEN = {"red": 0, "green": 0.70, "blue": 0.36}
GREY = {"red": 0.93, "green": 0.94, "blue": 0.95}
BLUE = {"red": 0.02, "green": 0.64, "blue": 0.91}
PURPLE = {"red": 0.58, "green": 0.34, "blue": 0.89}


def text_style(object_id, style, start, end, cell=None):
    body = dict(
        objectId=object_id,
        textRange={"type": "FIXED_RANGE", "startIndex": start, "endIndex": end},
        style=style,
        fields=",".join(style),
    )
    if cell is not None:
        body["cellLocation"] = cell
    REQUESTS.append({"updateTextStyle": body})


def replace(object_id, text, label=None):
    """Preserve paragraph marker and reconstruct mixed label/body styles."""
    element = ELEMENTS[object_id]
    elements = element["shape"]["text"]["textElements"]
    old = "".join(x.get("textRun", {}).get("content", "") for x in elements)
    styles = [
        copy.deepcopy(x["textRun"]["style"])
        for x in elements
        if x.get("textRun", {}).get("content", "").strip()
    ]
    if len(old) > 1:
        REQUESTS.append(
            {
                "deleteText": {
                    "objectId": object_id,
                    "textRange": {"type": "FIXED_RANGE", "startIndex": 0, "endIndex": len(old) - 1},
                }
            }
        )
    REQUESTS.append({"insertText": {"objectId": object_id, "insertionIndex": 0, "text": text}})
    for style in styles:
        style.pop("link", None)
    if label:
        text_style(object_id, styles[0], 0, len(label))
        text_style(object_id, styles[-1], len(label), len(text) + 1)
    else:
        # Single semantic role; use the corresponding base style.
        text_style(object_id, styles[-1], 0, len(text) + 1)


def shape(slide, object_id, x, y, width, height, color, kind="RECTANGLE"):
    REQUESTS.append(
        {
            "createShape": {
                "objectId": object_id,
                "shapeType": kind,
                "elementProperties": {
                    "pageObjectId": slide,
                    "size": {
                        "width": {"magnitude": width, "unit": "PT"},
                        "height": {"magnitude": height, "unit": "PT"},
                    },
                    "transform": {
                        "scaleX": 1,
                        "scaleY": 1,
                        "translateX": x,
                        "translateY": y,
                        "unit": "PT",
                    },
                },
            }
        }
    )
    REQUESTS.append(
        {
            "updateShapeProperties": {
                "objectId": object_id,
                "shapeProperties": {
                    "shapeBackgroundFill": {"solidFill": {"color": {"rgbColor": color}}},
                    "outline": {"propertyState": "NOT_RENDERED"},
                },
                "fields": "shapeBackgroundFill,outline",
            }
        }
    )


def textbox(slide, object_id, text, x, y, width, height, size=18, bold=False, color=DARK):
    shape(slide, object_id, x, y, width, height, {"red": 1, "green": 1, "blue": 1}, "TEXT_BOX")
    REQUESTS.append(
        {
            "updateShapeProperties": {
                "objectId": object_id,
                "shapeProperties": {"shapeBackgroundFill": {"propertyState": "NOT_RENDERED"}},
                "fields": "shapeBackgroundFill",
            }
        }
    )
    REQUESTS.append({"insertText": {"objectId": object_id, "text": text}})
    text_style(
        object_id,
        {
            "fontFamily": "Montserrat",
            "fontSize": {"magnitude": size, "unit": "PT"},
            "bold": bold,
            "foregroundColor": {"opaqueColor": {"rgbColor": color}},
        },
        0,
        len(text),
    )


def table(slide, object_id, rows, widths, x=48, y=140, height=290, size=16):
    width = sum(widths)
    REQUESTS.append(
        {
            "createTable": {
                "objectId": object_id,
                "rows": len(rows),
                "columns": len(widths),
                "elementProperties": {
                    "pageObjectId": slide,
                    "size": {
                        "width": {"magnitude": width, "unit": "PT"},
                        "height": {"magnitude": height, "unit": "PT"},
                    },
                    "transform": {
                        "scaleX": 1,
                        "scaleY": 1,
                        "translateX": x,
                        "translateY": y,
                        "unit": "PT",
                    },
                },
            }
        }
    )
    for j, w in enumerate(widths):
        REQUESTS.append(
            {
                "updateTableColumnProperties": {
                    "objectId": object_id,
                    "columnIndices": [j],
                    "tableColumnProperties": {"columnWidth": {"magnitude": w, "unit": "PT"}},
                    "fields": "columnWidth",
                }
            }
        )
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            value = str(value)
            cell = {"rowIndex": i, "columnIndex": j}
            REQUESTS.append(
                {"insertText": {"objectId": object_id, "cellLocation": cell, "text": value}}
            )
            text_style(
                object_id,
                {
                    "fontFamily": "Montserrat",
                    "fontSize": {"magnitude": size, "unit": "PT"},
                    "bold": i == 0,
                    "foregroundColor": {"opaqueColor": {"rgbColor": DARK}},
                },
                0,
                len(value),
                cell,
            )
            REQUESTS.append(
                {
                    "updateTableCellProperties": {
                        "objectId": object_id,
                        "tableRange": {"location": cell, "rowSpan": 1, "columnSpan": 1},
                        "tableCellProperties": {
                            "tableCellBackgroundFill": {
                                "solidFill": {
                                    "color": {
                                        "rgbColor": (
                                            GREY if i == 0 else {"red": 1, "green": 1, "blue": 1}
                                        )
                                    }
                                }
                            },
                            "contentAlignment": "MIDDLE",
                        },
                        "fields": "tableCellBackgroundFill,contentAlignment",
                    }
                }
            )


def record(number, title, kind, notes, sources, seconds=50, delete_ids=None):
    slide_id = f"taxi_slide_{number:02}"
    entry = {
        "slide_id": slide_id,
        "title": title,
        "role": kind,
        "construction": "edit_existing_in_place",
        "exemplar": slide_id,
        "seconds": seconds,
        "notes": notes,
        "sources": sources,
        "elements": {},
    }
    for e in SLIDES[slide_id]["pageElements"]:
        entry["elements"][e["objectId"]] = (
            "delete: superseded by native evidence"
            if delete_ids and e["objectId"] in delete_ids
            else "keep/edit: existing template role"
        )
    PLAN.append(entry)
    return slide_id


def clear_body(number, keep):
    slide_id = f"taxi_slide_{number:02}"
    deleted = []
    for e in SLIDES[slide_id]["pageElements"]:
        if e["objectId"] not in keep:
            REQUESTS.append({"deleteObject": {"objectId": e["objectId"]}})
            deleted.append(e["objectId"])
    return deleted


def cards(number, title, bodies, numbers=None):
    prefix = f"taxi_{number:02}_p4_"
    replace(prefix + "i970", title)
    for oid, body in zip(["i962", "i964", "i972", "i973"], bodies):
        # Preserve a bold hypothesis label where the original card has that role.
        label = body.split("\n")[0] + "\n" if number == 2 and oid in ["i962", "i964"] else None
        replace(prefix + oid, body, label)
        if number == 4:
            for index, character in enumerate(body):
                if character == "j" and index > body.index("\n"):
                    text_style(prefix + oid, {"baselineOffset": "SUBSCRIPT"}, index, index + 1)
    if numbers:
        for oid, value in zip(["i963", "i965", "i967", "i969"], numbers):
            replace(prefix + oid, value)


def columns(number, title, contents):
    prefix = f"taxi_{number:02}_p24_"
    replace(prefix + "i1228", title)
    for oid, (label, body) in zip(["i1230", "i1231", "i1229", "i1233", "i1234"], contents):
        replace(prefix + oid, label + body, label)


def add_notes(entry):
    slide = SLIDES[entry["slide_id"]]
    oid = slide["slideProperties"]["notesPage"]["notesProperties"]["speakerNotesObjectId"]
    text = "Заметки\n" + entry["notes"] + "\n\n\nИсточники\n" + "\n".join(entry["sources"])
    REQUESTS.extend(
        [
            {"deleteText": {"objectId": oid, "textRange": {"type": "ALL"}}},
            {"insertText": {"objectId": oid, "text": text}},
        ]
    )
    for heading in ["Заметки", "Источники"]:
        start = text.index(heading)
        text_style(oid, {"bold": True}, start, start + len(heading))
    # Native paragraph bullets for cues and sources, excluding the headings/blanks.
    cue_start = len("Заметки\n")
    cue_end = cue_start + len(entry["notes"])
    source_start = text.index("Источники\n") + len("Источники\n")
    for start, end in [(cue_start, cue_end), (source_start, len(text))]:
        REQUESTS.append(
            {
                "createParagraphBullets": {
                    "objectId": oid,
                    "textRange": {"type": "FIXED_RANGE", "startIndex": start, "endIndex": end},
                    "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE",
                }
            }
        )


def main():
    report = "https://github.com/Grigoreva2003/Avito_monetization/blob/main/report/report.md"
    results = "https://github.com/Grigoreva2003/Avito_monetization/tree/main/results/hvfhv_scale"
    tlc = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
    record(
        1,
        "Какие заказы выгоднее принимать таксисту?",
        "cover",
        "Проверяем решение одного водителя: принять текущий заказ или сохранить ресурсы для будущего. Реальные поездки взяты из HVFHV; последовательность предложений моделируется. Главная проверка новой серии — влияние размера обучающей базы при фиксированной географии.",
        [report, tlc],
        35,
    )
    replace("taxi_author", "Василиса Григорьева\nDRC2 · HVFHV, январь–март 2024")
    record(
        2,
        "Четыре проверяемые гипотезы",
        "hypotheses",
        "G1 — единственная основная проверка: увеличение train при общем test. G2–G4 отвечают на отдельные вопросы о методе, районе и числе кандидатов; их нельзя подменять друг другом. Основная ячейка: q₀=0.2 с частотным масштабированием, K=1.",
        [report, results + "/n100000/primary_comparison.json"],
        50,
    )
    cards(
        2,
        "Что проверяем на реальных поездках",
        [
            "G1 · основная\nДП на 100 000 поездок\nлучше ДП на 1 000.",
            "G2 · сильная база\nДП лучше настроенного\nпорога USD/мин.",
            "G3 · роль района\nДП лучше версии\nбез района назначения.",
            "G4 · выбор заказа\nТри случайных кандидата\nлучше одного.",
        ],
    )
    record(
        3,
        "Два ограниченных ресурса",
        "model",
        "Ресурсы соблюдаются на каждой траектории. Длительность действия зависит от заказа, поэтому это полумарковская модель. Километры и минуты для бюджета округляются вверх; денежные затраты считаются по неокруглённому расстоянию. Выплата driver_pay уже за вычетом комиссии.",
        [report, tlc],
        55,
    )
    columns(
        3,
        "Смена ограничена временем и пробегом",
        [
            ("480 мин:", " одна смена; остаток h. Старт в Manhattan."),
            ("200 км:", " общий бюджет с подачей; остаток b."),
            ("3 зоны:", " фиксированные доли отправлений и назначений."),
            ("Заказ:", " выплата p, время τ, пробег d, назначение z′."),
            ("Доход:", " r = p − 0.4(k + 1). Подача: 5 минут и 1 км."),
        ],
    )
    record(
        4,
        "Динамическое программирование",
        "algorithm",
        "V — ожидаемая будущая ценность до появления предложения. Беллман усредняется по январским меню: 128 на час и район. Значения меньшего остатка времени уже известны, поэтому нужен один проход обратной индукции. В политике будущая разность умножается на β, выбранную по validation; в основной ячейке β=1.",
        [report, "https://introml.mit.edu/notes/mdp.html"],
        60,
    )
    cards(
        4,
        "ДП сравнивает принятие с ожиданием",
        [
            "Ждать одну минуту:\nW = V(h − 1, b, z).",
            "Принять кандидата j:\nAj = rj + V(h − τj, b − dj, z′j).\nТолько при τj ≤ h и dj ≤ b.",
            "До предложения:\nV = W + q E[max(0, maxj(Aj − W))].\nV(0, b, z) = 0.",
            "Правило выбора:\nmaxj {rj + β(Vслед − W)} ≥ 0.\nИначе ждать; β выбран на validation.",
        ],
    )
    deleted = clear_body(5, {"taxi_05_p4_i970"})
    record(
        5,
        "Хронологическое разбиение",
        "data",
        "Контрольный train из 1 000 поездок вложен в 100 000. Февраль и март общие для обеих моделей. Новый март исключает 3 300 ранее использованных строк. Зафиксированы все 72 доли час × отправление × назначение, а не только три маргинальные доли. Случайные поля — моделируемые смены, не реальные водители.",
        [report, tlc],
        55,
        deleted,
    )
    replace("taxi_05_p4_i970", "Разбиение по месяцам, география фиксирована")
    table(
        "taxi_slide_05",
        "hvfhv_split_table",
        [
            ["Период", "Роль", "Поездки", "Случайные поля"],
            ["Январь", "Обучение", "100 000 / 1 000", "128 меню / час / зону"],
            ["Февраль", "Настройка", "2 000", "200"],
            ["Март", "Итоговый test", "30 000", "1 000"],
        ],
        [165, 195, 190, 314],
        y=130,
        height=176,
        size=17,
    )
    textbox(
        "taxi_slide_05",
        "hvfhv_geo_title",
        "Доли отправлений одинаковы во всех частях",
        48,
        333,
        864,
        30,
        19,
        True,
    )
    shares = [0.371, 0.484, 0.145]
    colors = [GREEN, BLUE, PURPLE]
    x = 48
    for i, (share, color) in enumerate(zip(shares, colors)):
        shape("taxi_slide_05", f"hvfhv_geo_bar_{i}", x, 376, 864 * share, 36, color)
        x += 864 * share
    for i, (label, x, w) in enumerate(
        [
            ("Manhattan · 37.1%", 48, 275),
            ("Brooklyn + Queens · 48.4%", 335, 380),
            ("Bronx + SI · 14.5%", 727, 185),
        ]
    ):
        textbox("taxi_slide_05", f"hvfhv_geo_label_{i}", label, x, 422, w, 48, 16)
    textbox(
        "taxi_slide_05",
        "hvfhv_split_caption",
        "132 000 уникальных поездок; контроль вложен в train. SI = Staten Island.",
        48,
        485,
        864,
        25,
        12,
    )
    deleted = clear_body(6, {"taxi_06_p24_i1228"})
    record(
        6,
        "Базовые методы и абляция",
        "comparison",
        "Все методы получают одинаковые предложения и лимиты. ДП и обе пороговые базы имеют по 20 значений параметра; выбираем средний доход по февралю. Абляция без района наследует β полной модели — это контролируемое удаление компонента, а не независимо оптимизированная альтернативная модель. ДП с β=1 — диагностика, не оракул.",
        [report, results + "/n100000/frozen.json"],
        45,
        deleted,
    )
    replace("taxi_06_p24_i1228", "С чем сравнивается ДП")
    table(
        "taxi_slide_06",
        "hvfhv_methods_table",
        [
            ["Метод", "Решение", "Подбор"],
            ["Первый допустимый", "Первый заказ в пределах ресурсов", "Нет"],
            ["Порог USD/мин", "Максимальный r/τ выше порога", "20 порогов"],
            ["Порог USD/км", "Максимальный r/d выше порога", "20 порогов"],
            ["ДП", "Текущий доход + будущая ценность", "20 значений β"],
            ["ДП без района", "Та же модель с общим пулом зон", "β полной ДП"],
            ["ДП, β=1", "Без масштабирования будущего", "Нет"],
        ],
        [235, 430, 199],
        y=128,
        height=318,
        size=16,
    )
    textbox(
        "taxi_slide_06",
        "hvfhv_methods_caption",
        "Сетки и критерий выбора одинаковы по объёму. Настройка только на validation.",
        48,
        471,
        864,
        36,
        14,
    )
    record(
        7,
        "Основной результат",
        "result",
        "Сравнение: ДП на 100 000 против ДП на 1 000. До нового test были объявлены ступени 100 000 и 300 000, Bonferroni и правило остановки. Положительная нижняя граница достигнута на первой ступени; вторая не тестировалась. Интервал отражает Monte Carlo при фиксированных данных и обученных моделях.",
        [results + "/n100000/primary_comparison.json", results + "/stopping_decision.json"],
        55,
    )
    cards(
        7,
        "Больше данных: +1,10% в основном сценарии",
        [
            "Контроль: train 1 000.\nq₀=0.2; K=1. Мартовский test.\nUSD за 8-часовую смену.",
            "Большая база: train 100 000.\nТе же предложения,\nресурсы и география.",
            "Разница дохода, USD/смену.\n97.5% интервал: [1.12; 4.46].\nПоправка на две попытки.",
            "Нарушений времени и пробега\nв 96 000 запусках политик.\nДальше test не расширялся.",
        ],
        ["254,08", "256,88", "+2,80", "0"],
    )
    deleted = clear_body(8, {"taxi_08_p26_i1251"})
    record(
        8,
        "Устойчивость результата",
        "chart",
        "Показаны все восемь сценариев, а не только положительные. Основное сравнение выделено зелёным. При постоянном потоке и при низком потоке K=1 интервал включает ноль. Интервалы дополнительных сценариев описательные; поправка основного семейства не превращает их в восемь подтверждённых проверок.",
        [results + "/n100000/sample_size_effect.csv"],
        55,
        deleted,
    )
    replace("taxi_08_p26_i1251", "Выигрыш зависит от потока и числа кандидатов")
    with (ROOT / "results/hvfhv_scale/n100000/sample_size_effect.csv").open() as stream:
        effects = list(csv.DictReader(stream))
    left = 340
    right = 910
    low = -8
    high = 42
    x = lambda value: left + (value - low) / (high - low) * (right - left)
    for value in [0, 10, 20, 30, 40]:
        shape(
            "taxi_slide_08",
            f"hvfhv_grid_{value}",
            x(value),
            136,
            1,
            297,
            {"red": 0.78, "green": 0.80, "blue": 0.83},
        )
        textbox("taxi_slide_08", f"hvfhv_tick_{value}", str(value), x(value) - 15, 439, 45, 24, 12)
    for i, row in enumerate(effects):
        y = 150 + i * 38
        primary = row["role"] == "primary"
        color = GREEN if primary else BLUE
        label = (
            "q = 0.2, постоянная"
            if row["scenario"] == "flat_q020"
            else "q₀ = "
            + {"volume_q010": "0.1", "volume_q020": "0.2", "volume_q040": "0.4"}[row["scenario"]]
        ) + f" · K={row['menu_size']}"
        textbox("taxi_slide_08", f"hvfhv_label_{i}", label, 40, y - 13, 295, 31, 16, primary)
        a = x(float(row["ci_low"]))
        b = x(float(row["ci_high"]))
        m = x(float(row["difference"]))
        shape("taxi_slide_08", f"hvfhv_interval_{i}", a, y, b - a, 2, color)
        for suffix, position in [("a", a), ("b", b)]:
            shape("taxi_slide_08", f"hvfhv_cap_{i}_{suffix}", position, y - 5, 1.3, 12, color)
        shape("taxi_slide_08", f"hvfhv_point_{i}", m - 4.5, y - 3.5, 9, 9, color, "ELLIPSE")
    textbox(
        "taxi_slide_08",
        "hvfhv_forest_xlabel",
        "ДП 100 000 − ДП 1 000, USD за смену",
        340,
        467,
        570,
        28,
        16,
    )
    textbox(
        "taxi_slide_08",
        "hvfhv_forest_caption",
        "Test: 1 000 общих полей. 97.5% интервалы; дополнительные сценарии — описательные.",
        40,
        510,
        880,
        20,
        12,
    )
    record(
        9,
        "Область вывода",
        "limitations",
        "Главное различие — реальные поездки и моделируемая последовательность решений. Нет наблюдаемой политики предложения и отклонения заказов. Увеличение пула не устраняет ошибки модели и интегрирования. Для типичного эффекта объёма данных нужны разные train-выборки; для заработка на платформе — полевой эксперимент.",
        [report, tlc],
        50,
    )
    columns(
        9,
        "Что ограничивает выводы",
        [
            ("Данные:", " завершённые поездки; полного потока отказов нет."),
            ("Смены:", " предложения и ожидание моделируются."),
            ("География:", " три укрупнённые зоны; доли спроса фиксированы."),
            ("Прогноз:", " время, расстояние и выплата известны точно."),
            ("Интервалы:", " только Monte Carlo; не причинный эффект заработка."),
        ],
    )
    record(
        10,
        "Выводы и продолжение",
        "closing",
        "Практическая идея — учитывать не только цену, но и ценность ресурсов после поездки. На фиксированной реальной выборке найден небольшой эффект размера train и преимущество ДП над простыми правилами. Следующие проверки: независимые обучающие выборки, новые месяцы и шум прогнозов. Репозиторий содержит исходные пулы, формулы, протоколы и одну команду повтора.",
        [report, results + "/n100000/hypotheses.json"],
        40,
    )
    replace("taxi_10_p32_i1318", "Выводы")
    conclusions = [
        "Объём train: +1.10% при фиксированной географии и общем test.",
        "ДП против порога USD/мин: +4.56%; без района — +3.99%.",
        "Три кандидата вместо одного: +19.85%; эффект зависит от сценария.",
        "Точный повтор: python run_project.py --output .cache/repeat",
        "Дальше: разные train-выборки, новый период и ошибки прогнозов.",
    ]
    for oid, body in zip(["i1319", "i1320", "i1321", "i1322", "i1323"], conclusions):
        replace("taxi_10_p32_" + oid, body)
    for entry in PLAN:
        add_notes(entry)
    assert len(PLAN) == 10 and 480 <= sum(x["seconds"] for x in PLAN) <= 600
    (WORK / "requests.json").write_text(json.dumps(REQUESTS, ensure_ascii=False))
    (ROOT / "report/presentation_plan.json").write_text(
        json.dumps(PLAN, ensure_ascii=False, indent=2) + "\n"
    )
    md = (
        "# Заметки к защите\n\n10 слайдов · "
        + str(sum(x["seconds"] for x in PLAN) // 60)
        + " минут "
        + str(sum(x["seconds"] for x in PLAN) % 60)
        + " секунд.\n\n"
    )
    for i, entry in enumerate(PLAN, 1):
        md += f"## {i}. {entry['title']}\n\n{entry['seconds']} секунд. {entry['notes']}\n\n"
    (ROOT / "report/presentation.md").write_text(md.rstrip() + "\n")
    print(f"{len(REQUESTS)} native requests; {len(PLAN)} slides")


if __name__ == "__main__":
    main()
