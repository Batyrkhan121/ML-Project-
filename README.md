# PQC-IDS — Post-Quantum TLS Intrusion Detection System

[![Python](https://img.shields.io/badge/python-3.11%20|%203.12-blue?logo=python)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/your-org/pqc-ids/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/pqc-ids/actions/workflows/ci.yml)

**LightGBM-powered anomaly detector for Post-Quantum TLS handshakes. Served via FastAPI with SHAP explanations, sub-50 ms p99 latency, and a Streamlit monitoring dashboard.**

---

## Что делает этот проект / What this does

PQC-IDS анализирует TLS-рукопожатия (handshakes) и определяет, является ли соединение **нормальным** или **аномальным** (атака / вторжение). Особенность — поддержка постквантовых алгоритмов (ML-KEM / Kyber, неизвестные cipher suites), которые появляются в современных TLS 1.3 соединениях.

На каждое предсказание возвращается:
- **label**: `normal` / `anomaly`
- **probability**: уверенность модели (0.0 – 1.0)
- **top_features**: топ-5 признаков по SHAP — объяснение, *почему* модель так решила
- **latency_ms**: время инференса

---

## Architecture

```
CSV data
  └─► Preprocessor ──► train/val/test.parquet
                              │
                         Feature Pipeline (sklearn)
                         ├── Imputer (NA → median)
                         ├── Missing indicator (NA as signal)
                         ├── Scaler (StandardScaler)
                         └── Binary passthrough
                              │
                         LightGBM Classifier
                         + Platt calibration
                              │
                         artifacts/models/pqc_ids_v1.joblib
                              │
               ┌──────────────┴──────────────┐
          FastAPI :8000                Streamlit :8501
          /predict                     Dashboard
          /predict/batch               (calls API)
          /health
          /drift/check
```

---

## Быстрый старт / Quick Start

### 1. Установка зависимостей

```bash
pip install -e ".[dev,train,ui]"
```

или через Makefile:

```bash
make install
```

### 2. Запуск API сервера

```bash
uvicorn pqc_ids.serving.api:app --host 0.0.0.0 --port 8000 --reload
```

или:

```bash
make serve
```

API будет доступно на **http://localhost:8000**
Документация (Swagger UI): **http://localhost:8000/docs**

### 3. Запуск Streamlit дашборда (в отдельном терминале)

```bash
streamlit run src/pqc_ids/ui/app.py --server.port 8501
```

или:

```bash
make ui
```

Дашборд: **http://localhost:8501**

---

## Проверка работы API

### Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "model_version": "v1", "artifacts_loaded": true}
```

### Одиночное предсказание

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @data/test_payloads/normal.json
```

Пример ответа:

```json
{
  "label": "normal",
  "probability": 0.1226,
  "top_features": [
    {"name": "e9_conn_outcome_Success", "value": 1.0, "shap": -0.4821},
    {"name": "e4_entropy_h",            "value": 4.9375, "shap": -0.1103},
    {"name": "e2c_total_bytes",         "value": 7643.0, "shap": -0.0874}
  ],
  "model_version": "v1",
  "latency_ms": 12.4
}
```

### Аномальное соединение

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @data/test_payloads/anomaly_failed_handshake.json
```

### Батч-предсказание (до 1000 записей)

```bash
curl -s -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d "[$(cat data/test_payloads/normal.json), $(cat data/test_payloads/anomaly_unknown_alg.json)]"
```

### Python (httpx)

```python
import httpx, json

payload = json.load(open("data/test_payloads/anomaly_failed_handshake.json"))
resp = httpx.post("http://localhost:8000/predict", json=payload).json()

print(resp["label"], resp["probability"])   # anomaly  0.9421
for f in resp["top_features"]:
    print(f"  {f['name']:40s}  shap={f['shap']:+.4f}")
```

---

## Схема входных данных (32 признака)

Каждый запрос к `/predict` — это JSON-объект с 32 полями TLS-рукопожатия.

### Непрерывные признаки (8 штук)

| Поле | Тип | Описание |
|------|-----|----------|
| `e2c_total_bytes` | `float` | **Обязательное.** Суммарный объём трафика в байтах |
| `e4_entropy_h` | `float` | Энтропия Шеннона заголовков (0–8) |
| `e5_entropy_c` | `float \| null` | Энтропия содержимого пакетов (null = не измерена) |
| `e6_time_char` | `float \| null` | Временная характеристика соединения (null = нет данных) |
| `e6b_flow_duration_ms` | `float` | Длительность соединения в мс |
| `e2_client_size` | `float \| null` | Размер клиентского ClientHello (null = не получен) |
| `e2_client_record_len` | `float` | Длина клиентской TLS-записи |
| `e2_server_record_len` | `float \| null` | Длина серверной TLS-записи (null = нет) |

> Поля с типом `float | null` можно передавать как `null` в JSON — отсутствие значения само по себе является сигналом для модели.

### Булевые признаки (24 штуки)

| Поле | Описание |
|------|----------|
| `e3_cert_parsed` | Сертификат успешно разобран |
| `e1_alg_suite_x25519` | Алгоритм обмена ключами — x25519 (стандартный) |
| `e1_alg_suite_mlkem768` | ML-KEM 768 (постквантовый) |
| `e1_alg_suite_mlkem1024` | ML-KEM 1024 (постквантовый) |
| `e1_alg_suite_Unknown(0x11eb)` | Неизвестный постквантовый suite (подозрительно) |
| `e1_alg_suite_Unknown(0x11ec)` | Неизвестный постквантовый suite (подозрительно) |
| `e1_alg_suite_nan` | Алгоритм не определён |
| `e8_proto_context_TLSv1.3` | Протокол TLS 1.3 |
| `e8_proto_context_TLSv1.2_or_older` | TLS 1.2 или ниже |
| `e9_conn_outcome_Success` | Рукопожатие завершено успешно |
| `e9_conn_outcome_Failure` | Рукопожатие провалилось |
| `e9_conn_outcome_Incomplete` | Рукопожатие неполное |
| `e3_sig_alg_Unknown(0x0028)` | Неизвестный алгоритм подписи |
| `e3_sig_alg_nan` | Алгоритм подписи не определён |
| `e1b_tls_version_TLS1.0` | ClientHello: TLS 1.0 |
| `e1b_tls_version_SSL3.0` | ClientHello: SSL 3.0 (устаревший) |
| `e1b_ciphersuite_2` / `_54` / `_60` | Cipher suite клиента |
| `e2b_tls_version_TLS1.0` | ServerHello: TLS 1.0 |
| `e2b_tls_version_SSL3.0` | ServerHello: SSL 3.0 |
| `e2b_ciphersuite_2` / `_54` / `_60` | Cipher suite сервера |

---

## API Endpoints

| Метод | Путь | Описание |
|-------|------|----------|
| `GET` | `/health` | Liveness + проверка загрузки артефакта |
| `GET` | `/version` | Версии модели, sklearn, lightgbm |
| `GET` | `/docs` | Swagger UI (интерактивная документация) |
| `GET` | `/redoc` | ReDoc документация |
| `POST` | `/predict` | Предсказание для одного семпла |
| `POST` | `/predict/batch` | Батч до 1000 семплов |
| `POST` | `/drift/check` | Проверка дрейфа данных (нужно ≥10 семплов) |

### Формат ответа `/predict`

```json
{
  "label": "normal" | "anomaly",
  "probability": 0.0..1.0,
  "top_features": [
    {"name": "имя_признака", "value": 1.23, "shap": +0.456}
  ],
  "model_version": "v1",
  "latency_ms": 12.4
}
```

---

## Streamlit Dashboard

После запуска (`make ui`) откройте **http://localhost:8501**.

**Интерфейс:**
- **Sidebar** — ползунок порога уверенности (по умолчанию 0.5), ссылки на Swagger/ReDoc
- **Preset Examples** — готовые примеры (normal / failed handshake / unknown algorithm), клик → предсказание
- **Manual Input** — ручной ввод значений признаков
- **Model Metrics** — показатели модели из последнего отчёта `artifacts/reports/metrics_v1.json`
- **API Status** — индикатор доступности API

---

## Структура проекта

```
pqc-ids/
├── src/pqc_ids/
│   ├── config.py                  # Пути и константы (единственный источник истины)
│   ├── logging_setup.py           # structlog: JSON (prod) / pretty (dev)
│   ├── data/
│   │   ├── loader.py              # Загрузка CSV/Parquet
│   │   ├── preprocessor.py        # Очистка данных
│   │   ├── splitter.py            # train/val/test разбивка
│   │   └── preprocess_and_save.py # CLI-точка входа
│   ├── features/
│   │   ├── schema.py              # 32-колоночная схема признаков
│   │   └── pipeline.py            # sklearn Pipeline (4 шага)
│   ├── models/
│   │   ├── trainer.py             # Обучение LightGBM
│   │   ├── tune.py                # Оптимизация гиперпараметров (Optuna)
│   │   ├── calibrate.py           # Калибровка вероятностей
│   │   ├── explain.py             # SHAP TreeExplainer
│   │   ├── evaluator.py           # Метрики
│   │   └── save_artifact.py       # Сериализация модели
│   ├── serving/
│   │   ├── api.py                 # FastAPI приложение (основной сервер)
│   │   ├── inference.py           # InferenceEngine (singleton)
│   │   └── schemas.py             # Pydantic v2 схемы
│   └── ui/
│       ├── app.py                 # Streamlit точка входа
│       └── components/
│           ├── sidebar.py         # Боковая панель управления
│           ├── live_feed.py       # Форма предсказания
│           └── metrics_panel.py   # Панель метрик
├── tests/
│   ├── conftest.py                # Фикстуры pytest
│   ├── test_api.py                # API тесты
│   ├── test_inference.py          # Тесты инференса
│   ├── test_pipeline.py           # Тесты feature pipeline
│   ├── integration/test_api.py    # Интеграционные API тесты
│   └── unit/                      # Юнит-тесты
├── data/
│   ├── raw/                       # Исходные CSV (git-ignored)
│   ├── processed/                 # train/val/test parquet (git-ignored)
│   └── test_payloads/             # Готовые JSON примеры
│       ├── normal.json
│       ├── anomaly_failed_handshake.json
│       └── anomaly_unknown_alg.json
├── artifacts/
│   ├── models/pqc_ids_v1.joblib   # Обученная модель (git-ignored)
│   └── reports/metrics_v1.json    # Метрики (после evaluate)
├── configs/
│   ├── default.yaml               # Общие настройки
│   ├── training.yaml              # Гиперпараметры LightGBM
│   └── logging.yaml               # Настройки логирования
├── scripts/
│   ├── run_training.py            # Полный цикл обучения
│   └── benchmark_latency.py       # Бенчмарк латентности
├── docker/Dockerfile              # Многоступенчатый образ API
├── docker-compose.yml             # api + ui сервисы
├── pyproject.toml                 # Зависимости и настройки инструментов
└── Makefile                       # Команды разработки
```

---

## Make-команды

| Команда | Что делает |
|---------|-----------|
| `make install` | Установить все зависимости (`[dev,train,ui]`) |
| `make serve` | Запустить FastAPI сервер на `:8000` с hot-reload |
| `make ui` | Запустить Streamlit дашборд на `:8501` |
| `make test` | Запустить тесты (`pytest`) |
| `make coverage` | Тесты с отчётом покрытия (порог ≥70%) |
| `make lint` | ruff check + ruff format + mypy |
| `make fmt` | Автоформатирование кода |
| `make data` | Препроцессинг данных → `data/processed/` |
| `make train` | Полный цикл: preprocess → tune → finalize → evaluate |
| `make evaluate` | Оценка модели на тестовой выборке |
| `make benchmark` | Бенчмарк: 1000 последовательных + 100 параллельных запросов |
| `make docker-build` | Собрать Docker образы |
| `make docker-run` | Запустить через Docker Compose |
| `make docker-stop` | Остановить Docker Compose |

---

## Переобучение модели

```bash
# 1. Обновить данные (если датасет изменился)
make data

# 2. Полный цикл переобучения
make train
# Эквивалентно: preprocess → tune (Optuna) → finalize (сохранить артефакт) → evaluate

# 3. Пересобрать Docker и запустить
make docker-build && make docker-run
```

Только настройка гиперпараметров: `make tune` — запустит Optuna и обновит `configs/training.yaml`.

---

## Docker

```bash
# Сборка и запуск обоих сервисов
docker compose up --build

# API:       http://localhost:8000
# Dashboard: http://localhost:8501
```

`docker-compose.yml` запускает два контейнера:
- `api` — FastAPI сервер, читает артефакт из `artifacts/models/` (read-only volume)
- `ui` — Streamlit, обращается к API через `http://api:8000`

---

## Тестирование

```bash
# Все тесты
make test

# С покрытием
make coverage

# Только API тесты
python -m pytest tests/test_api.py tests/integration/test_api.py -v
```

Текущее состояние: **27 тестов проходят**, 1 пропущен (train baseline — не реализован).

---

## Метрики модели

Целевые показатели на тестовой выборке:

| Метрика | Цель |
|---------|------|
| F1 (intrusion class) | ≥ 0.95 |
| ROC-AUC | ≥ 0.98 |
| PR-AUC | ≥ 0.96 |
| Precision | ≥ 0.94 |
| Recall | ≥ 0.96 |
| Latency p99 | ≤ 50 ms |

Запустите `make evaluate` для получения актуальных числ.

---

## Известные ограничения

| Область | Текущее состояние | Планы |
|---------|-------------------|-------|
| Аутентификация | Нет — API открыт | JWT / API-key middleware |
| Потоковый инференс | Только batch + single | Живой захват PCAP через scapy |
| Online обучение | Только offline retrain | Инкрементальные обновления LightGBM |
| Дрейф | Базовые статистические тесты | PSI / MMD + авто-ретрейн |
| Мультикласс | Бинарный (normal / anomaly) | Метки по типам атак |

---

## License

MIT © 2026
