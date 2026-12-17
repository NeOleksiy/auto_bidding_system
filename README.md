# Auto Bidding System

Система автоматического управления ставками в рекламных RTB-аукционах.
Она помогает рекламодателю получать больше конверсий в пределах дневного бюджета
и распределять расходы в течение дня.

В основе решения — **UCB (Upper Confidence Bound)**: алгоритм сравнивает несколько
уровней ставки и выбирает между уже результативными вариантами и теми, о которых
пока мало данных. При необходимости решение дополняется моделью вероятности
конверсии, чтобы учитывать контекст конкретного показа.

## Статус проекта

Выполнены EDA, обучение pConv и условное сравнение стратегий ставок.
Для HTTP-инференса pConv используется логистическая регрессия.
Ручки кампании объединяют pConv, LinUCB, резервирование бюджета и обратную связь.
CatBoost сохранён как эксперимент: он не улучшил validation log loss.
Реализованы UCB1 и LinUCB, каждый проверен с pConv и без него.

- [Логистическая регрессия](reports/models/README.md) и [эксперимент с CatBoost](reports/catboost/README.md).
- [HTTP-инференс и нагрузочный тест](reports/serving/README.md).
- [Сравнение ставок](reports/bidding/README.md).

[Отчёт EDA](reports/eda/README.md) и [выполненный ноутбук](notebooks/01_criteo_eda.ipynb)
содержат результаты анализа, визуализации и выводы для подготовки решения.

[Дизайн-документ](docs/ml_system_design_doc.md) содержит постановку задачи,
схемы бейзлайна и основного решения, план пилота и ограничения данных.

## Сервис ставок и pConv

Если `models/pconv/logistic.joblib` уже обучен:

```bash
uv sync --locked --group train
uv run --group train python -m scripts.export_model
uv run uvicorn autobidding.api:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Если весов нет, сначала выполните [загрузку и EDA](#анализ-данных), затем
`uv run --group train python scripts/train_models.py`. Веса в Git не хранятся.

В другом терминале:

```bash
curl http://127.0.0.1:8000/ready
curl -X POST http://127.0.0.1:8000/v1/predict \
  -H 'Content-Type: application/json' --data @examples/predict.json
```

Ответ содержит `pconv`, `model_version` и `horizon_days: 30`.
Время и категории имеют тот же формат, что в Criteo; неизвестные категории допустимы.
Схема запроса — [examples/predict.json](examples/predict.json), интерактивная документация —
`http://127.0.0.1:8000/docs`. Проверки процесса — `/health`, готовности модели и хранилища — `/ready`,
счётчики — `/metrics`. Модель загружается один раз, путь можно задать через
`PCONV_MODEL_PATH`. Для обновления модели нужен перезапуск.

### Раунд кампании

1. Создать кампанию с дневным бюджетом и пределом ставки:

```bash
curl -X PUT http://127.0.0.1:8000/v1/campaigns/22589171 \
  -H 'Content-Type: application/json' --data @examples/campaign.json
```

2. Получить ставку: сервис рассчитает pConv, выберет множитель LinUCB и зарезервирует сумму.

```bash
curl -X POST http://127.0.0.1:8000/v1/campaigns/22589171/round \
  -H 'Content-Type: application/json' --data @examples/round.json
```

3. Передать результат аукциона. Пример проигрыша освобождает резерв
   и сразу обновляет LinUCB наградой 0:

```bash
curl -X POST http://127.0.0.1:8000/v1/campaigns/22589171/rounds/demo-1/outcome \
  -H 'Content-Type: application/json' -d '{"won":false,"cost_micros":0}'
curl http://127.0.0.1:8000/v1/campaigns/22589171
```

Для выигрыша передайте `won: true` и `cost_micros` не выше ставки.
После завершения 30-дневного окна передайте в `/rounds/demo-1/reward`
`{"converted":false}` либо `{"converted":true,"conversion_id":"unique-event",`
`"conversion_at":<Unix-время события>}`. До завершения окна ручка возвращает 409.
Конверсия должна произойти в пределах окна; один `conversion_id` учитывается один раз.
Ответственность за атрибуцию события конкретному раунду лежит на отправителе.

`round_id` должен быть новым для каждого аукциона. Повтор того же запроса безопасен,
изменение его содержимого возвращает 409. Настройки созданной кампании неизменяемы.
При `no_bid` результат аукциона отправлять не нужно.

День бюджета определяется по UTC на сервере. Денежные поля — целые миллионные доли
условной единицы, не рубли. SQLite хранит бюджет, решения и LinUCB в
`data/campaigns.sqlite3`; путь задаётся через `BIDDING_DB_PATH`.
Данные сохраняются при перезапуске. Потерянный результат аукциона оставляет резерв:
автоматического снятия резерва нет, результат нужно повторить с тем же `round_id`.
LinUCB начинает с нового состояния, совместимого с текущей логистической моделью;
экспериментальные веса под CatBoost не загружаются.

Нагрузочный тест полного раунда с собственным сервером:

```bash
uv run --group load python -m scripts.load_rounds --workers 1
uv run --group load python -m scripts.load_rounds --workers 2 --output reports/serving/round_load/2w
```

[Результаты и ограничения](reports/serving/README.md).

## Контейнер

После экспорта модели:

```bash
docker build -t autobidding-pconv .
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$(pwd)/models/serving",dst=/models,readonly \
  --mount type=volume,src=autobidding-state,dst=/state \
  autobidding-pconv
```

Dockerfile подготовлен; тестировался нативный запуск, так как Docker daemon
на машине выключен. Для пилота нужны повторная проверка в контейнере и целевые
ограничения ресурсов.

## Подход

- **Бейзлайн:** фиксированная ставка с контролем дневного бюджета и темпа расходов.
- **Основное решение:** UCB выбирает множитель базовой ставки отдельно для кампании.
- **Возможное расширение:** модель прогнозирует вероятность конверсии и помогает
  рассчитать базовую ставку для каждого показа; UCB продолжает выбирать множитель.
- **Оценка:** число уникальных конверсий, CPA, расходы и соблюдение бюджета
  при одинаковых условиях для всех стратегий.

## Данные

Используется [Criteo Attribution Modeling for Bidding Dataset](https://huggingface.co/datasets/criteo/criteo-attribution-dataset).
Он содержит контекст состоявшихся показов, кампании и последующие события,
в том числе конверсии, а также преобразованные стоимости. Лицензия набора —
**CC BY-NC-SA 4.0**; при использовании необходимо соблюдать её условия,
указывать авторство и цитировать статью авторов. Использование данных в текущем
проекте некоммерческое; коммерческое применение потребует другого источника
или соответствующих прав.

Бюджет и CPA в экспериментах измеряются в условных единицах датасета.
Отсутствие проигранных аукционов ограничивает оценку новой стратегии.
Симулятор позволит сравнить подходы на наблюдавшихся показах;
для подтверждения эффекта в реальных торгах потребуется отдельный пилот.

## Структура

```text
auto_bidding_system/
├── docs/
│   └── ml_system_design_doc.md  # цели, методология, пилот и архитектура
├── .pre-commit-config.yaml      # проверки перед коммитом
├── .python-version              # версия Python для окружения uv
├── pyproject.toml               # зависимости разработки и настройки Ruff
├── uv.lock                      # зафиксированные версии всех зависимостей
└── README.md
```

## Окружение разработки

Окружение управляется через [uv](https://docs.astral.sh/uv/getting-started/installation/).
Требуется Git и доступ к интернету для первой установки инструментов.
Для разработки используется Python **3.12**, указанный в `.python-version`;
проект сохраняет совместимость с Python 3.11 и новее. Из корня репозитория:

```bash
uv sync --locked
uv run pre-commit install
```

Uv создаёт локальную `.venv` и устанавливает зависимости, включая группу `dev`,
из `uv.lock`. При необходимости скачивает Python. Активировать окружение вручную
не нужно: команды запускаются через `uv run`. Проект пока не устанавливается
как Python-пакет.

Зависимости добавляются через `uv add`, инструменты разработки — через
`uv add --dev`. Изменения `pyproject.toml` и `uv.lock` сохраняются в Git вместе;
локальная `.venv` в репозиторий не попадает.

## Проверки качества

```bash
uv run ruff check .
uv run ruff format --check .
uv run pre-commit run --all-files
```

Для автоматического исправления Python-кода: `uv run ruff check --fix .`
и `uv run ruff format .`.
Pre-commit также проверяет YAML, TOML, конфликты слияния, размер добавляемых файлов,
лишние пробелы и окончания файлов. Версии Ruff в зависимостях и hooks совпадают.

Новые файлы перед запуском `uv run pre-commit run --all-files` нужно добавить через
`git add`. Если hooks исправили файлы, изменения следует проверить и добавить
повторно. Данные, модели, результаты локальных экспериментов и секреты в Git
не хранятся.

## Анализ данных

```bash
uv sync --locked --group eda
uv run --group eda python scripts/download_data.py
uv run --group eda python scripts/run_eda.py
uv run --group eda --group train python -m unittest discover -s tests
uv run --group eda jupyter lab notebooks/01_criteo_eda.ipynb
```

Архив (~653 МБ), локальная DuckDB и промежуточные файлы хранятся в `data/`
вне Git. Результаты — в `reports/eda/`, код — в `scripts/`, проверки — в `tests/`.
Нужно несколько ГБ свободного диска для БД и временных вычислений.
Полный расчёт ограничивает память DuckDB 1 ГБ; график стоимости использует
фиксированную выборку, остальные агрегаты считаются по всем строкам.
Источник закреплён по ревизии, загрузчик проверяет SHA-256.
Ноутбук содержит графики и выводы по рассчитанным агрегатам.
После повторного анализа его можно выполнить заново через Jupyter.

## Обучение моделей

```bash
uv sync --locked --group train
uv run --group train python scripts/train_models.py
```

Нужна `data/eda.duckdb` после запуска EDA. Скрипт регрессии сохранён как бейзлайн. Основные запуски:

```bash
uv run --group train python -m scripts.train_catboost --horizon-days 30
uv run --group train python -m scripts.train_catboost --horizon-days 1
uv run --group train python -m scripts.evaluate_bidding --horizon-days 1
uv run --group train python -m scripts.evaluate_bidding --horizon-days 30
```

Исходное окно — 30 дней. Суточная цель — отдельный эксперимент для проверки
обучения бандитов с задержкой, она не заменяет бизнес-цель. Результаты —
в `reports/catboost/` и `reports/bidding/`, веса и состояние — в `models/` вне Git.

Все тесты: `uv run --group eda --group train python -m unittest discover -s tests`.
Проверка совпадения экспортированного инференса со sklearn на реальных данных:
`uv run --group train python -m scripts.export_model --check-database data/eda.duckdb`.
