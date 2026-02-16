from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.shared import Cm, Pt


def add_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.first_line_indent = Cm(0)
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def add_par(
    doc: Document,
    text: str = "",
    *,
    bold: bool = False,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.first_line_indent = Cm(1.25)
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def add_empty_line(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    p.paragraph_format.first_line_indent = Cm(0)


def build_report() -> Path:
    root = Path(__file__).resolve().parent
    out_path = root / "Отчет_Кислотная_обработка_ML_исправленный.docx"
    meta_path = root / "models" / "metadata.json"

    metrics_text = "Метрики будут заполнены после обучения модели."
    if meta_path.exists():
        md = json.loads(meta_path.read_text(encoding="utf-8"))
        m = md.get("metrics", {}).get("random_forest_test", {})
        if m:
            metrics_text = (
                "По итогам тестирования получены метрики: "
                f"R2 = {m.get('r2', 0):.3f}, "
                f"RMSE = {m.get('rmse', 0):.3f}, "
                f"MAE = {m.get('mae', 0):.3f}."
            )

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    add_heading(doc, "ОТЧЕТ")
    add_heading(doc, "по итоговому проекту")
    add_heading(doc, "«Прогноз эффективности кислотной обработки скважин с применением машинного обучения»")
    add_empty_line(doc)
    add_par(doc, "Дисциплина: Искусственный интеллект", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_par(doc, "Тема: Машинное обучение в нефтегазовой отрасли", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_par(doc, "Исполнитель: __________________________", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_par(doc, "Проверил: _____________________________", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_empty_line(doc)
    add_par(doc, "Год: 2026", align=WD_ALIGN_PARAGRAPH.RIGHT)

    doc.add_page_break()

    add_heading(doc, "1. ЦЕЛЬ РАБОТЫ")
    add_par(
        doc,
        "Целью работы является разработка программного приложения на основе методов машинного обучения "
        "для прогнозирования процентного прироста добычи после кислотной обработки скважин. "
        "В рамках проекта необходимо было построить модель регрессии, визуализировать результаты, "
        "реализовать сценарный расчет и обеспечить возможность дообучения модели на новых данных.",
    )

    add_heading(doc, "2. ПЛАН РЕАЛИЗАЦИИ")
    plan_items = [
        "1. Подготовка структуры проекта в отдельной папке PS и настройка окружения для воспроизводимого запуска.",
        "2. Сбор исходных данных из открытого источника и формирование расширенного обучающего набора данных.",
        "3. Построение и обучение модели RandomForestRegressor, расчет метрик качества R2, RMSE, MAE.",
        "4. Сравнение с моделью GradientBoostingRegressor в качестве бенчмарка.",
        "5. Разработка интерактивного дашборда Streamlit с вкладками: Обзор, Аналитика, Сценарий, Дообучение.",
        "6. Реализация загрузки новых CSV-датасетов и дообучения модели в рамках текущей сессии.",
        "7. Подготовка документации по запуску проекта и интерпретации результатов.",
    ]
    for item in plan_items:
        add_par(doc, item)

    add_heading(doc, "3. ВЫПОЛНЕНИЕ РАБОТЫ")
    add_par(
        doc,
        "Проект реализован в папке PS и содержит полный цикл от подготовки данных до визуального анализа "
        "и прикладного сценарного прогноза. Основная целевая переменная: "
        "post_treatment_gain_percent (прирост добычи после обработки, %).",
    )
    add_par(doc, "3.1. Подготовка данных")
    add_par(
        doc,
        "В качестве базового источника использованы публичные данные месторождения Volve. "
        "Для повышения объема обучающей выборки применено синтетическое расширение "
        "с инженерными ограничениями на диапазоны признаков.",
    )
    add_par(doc, "3.2. Обучение модели")
    add_par(
        doc,
        "В качестве основной модели выбран RandomForestRegressor. "
        "Алгоритм строит множество деревьев решений на случайных подвыборках данных и признаков, "
        "а итоговый прогноз формируется усреднением прогнозов деревьев.",
    )
    add_par(doc, "Для сравнительного анализа дополнительно обучалась модель GradientBoostingRegressor.")
    add_par(doc, metrics_text)
    add_par(doc, "3.3. Интерпретация метрик")
    add_par(doc, "R2 — доля объясненной моделью вариации целевой переменной (чем ближе к 1, тем лучше).")
    add_par(doc, "RMSE — среднеквадратичная ошибка прогноза, сильнее штрафует крупные ошибки.")
    add_par(doc, "MAE — средняя абсолютная ошибка, показывает среднее отклонение прогноза от факта.")
    add_par(doc, "3.4. Реализация интерфейса")
    add_par(
        doc,
        "В дашборде реализованы вкладки: «Обзор», «Аналитика», «Сценарий», «Дообучение». "
        "Во вкладке «Аналитика» представлены все ключевые графики проекта.",
    )
    add_par(doc, "3.5. Дообучение модели")
    add_par(
        doc,
        "Вкладка «Дообучение» позволяет загрузить новый CSV-датасет и дообучить модель "
        "в рамках текущей сессии.",
    )
    add_par(doc, "3.6. Запуск проекта")
    add_par(doc, "Проект переносимый: достаточно скопировать папку PS и выполнить start.ps1.")
    add_par(doc, "Команды запуска:", bold=True)
    add_par(doc, "1) cd <путь>\\PS", align=WD_ALIGN_PARAGRAPH.LEFT)
    add_par(doc, "2) powershell -ExecutionPolicy Bypass -File .\\start.ps1", align=WD_ALIGN_PARAGRAPH.LEFT)

    add_heading(doc, "4. МЕСТА ДЛЯ СКРИНШОТОВ")
    captions = [
        "Рисунок 1 — Главный экран дашборда (вкладка «Обзор», KPI и описание модели).",
        "Рисунок 2 — Вкладка «Аналитика»: распределение целевой переменной и типы кислоты.",
        "Рисунок 3 — Вкладка «Аналитика»: корреляционная матрица.",
        "Рисунок 4 — Вкладка «Аналитика»: факт vs прогноз, график остатков, топ-15 признаков.",
        "Рисунок 5 — Вкладка «Сценарий»: ввод параметров и результат расчета прироста.",
        "Рисунок 6 — Вкладка «Дообучение»: загрузка нового CSV и запуск дообучения модели.",
    ]
    for i, caption in enumerate(captions, start=1):
        add_par(doc, caption)
        add_par(doc, f"[ВСТАВИТЬ СКРИНШОТ {i}]", align=WD_ALIGN_PARAGRAPH.CENTER)
        add_empty_line(doc)

    add_heading(doc, "5. ЗАКЛЮЧЕНИЕ")
    add_par(
        doc,
        "В ходе работы разработано полноценное ML-приложение для оценки эффективности кислотной обработки скважин. "
        "Реализованы подготовка данных, обучение и оценка модели RandomForestRegressor, "
        "визуализация результатов и сценарный расчет.",
    )
    add_par(
        doc,
        "Дополнительно реализована функция дообучения модели на новых данных в рамках текущей сессии. "
        "Поставленная цель работы достигнута.",
    )

    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    path = build_report()
    print(path)

