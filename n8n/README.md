# Автоматизация в n8n

Два workflow для импорта в [n8n](https://n8n.io) (проверены на n8n 2.40):

| Файл | Что делает |
|---|---|
| `car_deal_approval.workflow.json` | **Согласование рекомендации AI-агента (human-in-the-loop)**: заявка от агента → письмо менеджеру со ссылками «Одобрить / Отклонить» → ожидание решения → после одобрения запись в Google Sheets и письмо клиенту → статус заявки возвращается в API |
| `daily_digest_and_drift.workflow.json` | **Ежедневно в 09:00**: дайджест выгодных предложений (`GET /deals/top`) на почту и в Google Sheets + проверка дрейфа модели (`GET /monitoring/drift`) с алертом, если нужно переобучение |

```
Агент ──POST──▶ Webhook ─▶ Подготовка заявки ─▶ Регистрация в API ─▶ Письмо менеджеру ─▶ Ожидание (Wait)
                                                 (resume URL)                                   │
                     ┌──────────────────── Одобрено? ◀── решение менеджера (ссылка в письме ────┘
                     │  да                              или кнопка в веб-приложении)
                     ├─▶ Строка для таблицы ─▶ Google Sheets ─▶ Письмо клиенту ─▶ Callback в API: approved
                     └─▶ нет / истёк срок (3 дня) ──────────────────────────────▶ Callback в API: rejected
```

Узлы, которым нужны учётные данные (email, Google Sheets), в файлах **выключены**. Выключенный узел
пропускает данные дальше, поэтому workflow работает сразу после импорта: решение можно принять кнопкой
в веб-приложении (страница «Согласования»), а статус вернётся в API.

## 1. Запуск n8n

Вариант A — Docker для локального демо (Linux), приложение и API запущены через `make app` / `make api`:

```bash
make n8n                         # http://localhost:5678: контейнер в host-сети, workflow импортированы и опубликованы
```

Контейнер в host-сети нужен, чтобы n8n видел API по адресу `127.0.0.1:8000`. Полный стенд в Docker
(`docker compose up`) запускает n8n в сети compose, адреса там уже настроены; workflow нужно импортировать
(шаг 2, команды для Docker).

Вариант B — без Docker (нужен Node.js 22+ или 24):

```bash
npx n8n                          # http://localhost:5678
```

При первом входе n8n попросит создать учётную запись владельца.

## 2. Импорт workflow

В интерфейсе: **Create workflow → ⋯ → Import from File** → выбрать JSON-файл. Или через CLI:

```bash
n8n import:workflow --input=n8n/car_deal_approval.workflow.json
n8n import:workflow --input=n8n/daily_digest_and_drift.workflow.json
# в Docker:  docker compose exec n8n n8n import:workflow --input=/workflows/car_deal_approval.workflow.json
```

Затем откройте workflow и включите его (**Publish / Active**). Production-адрес вебхука:
`http://localhost:5678/webhook/car-deal-approval` (из Docker-сети: `http://n8n:5678/webhook/car-deal-approval`).

## 3. Подключение приложения

В `.env` проекта:

```ini
N8N_WEBHOOK_URL=http://localhost:5678/webhook/car-deal-approval
API_BASE_URL=http://127.0.0.1:8000      # адрес API для n8n (не localhost: Node.js резолвит его в IPv6 ::1)
```

Запустите API (`make api`) и веб-приложение (`make app`). На странице **AI-агент** отметьте
«Отправить рекомендацию на согласование менеджеру» — заявка уйдёт в n8n, а на странице **Согласования**
появятся кнопки «Одобрить / Отклонить», которые продолжают ожидающий workflow.

Проверка без приложения:

```bash
curl -X POST http://localhost:8000/agent/run -H 'content-type: application/json' -d '{
  "task": "evaluate", "asking_price_eur": 13900, "request_approval": true, "client_email": "client@example.com",
  "car": {"make": "Skoda", "model": "Octavia", "year": 2016, "style": "Universal", "distance_km": 190000,
          "engine_cc": 1600, "fuel_type": "Diesel", "transmission": "Manual"}}'
curl http://localhost:8000/approvals?status=pending        # в заявке появится resume_url от n8n
curl "<resume_url>?decision=approved&decided_by=manager"    # решение менеджера → workflow продолжится
curl http://localhost:8000/approvals/<approval_id>         # status: approved
```

## 4. Включение email и Google Sheets

1. **Email (SMTP)**: *Credentials → Add → SMTP* (для Gmail: `smtp.gmail.com`, порт 465, SSL, пароль приложения).
   Откройте узлы «Письмо менеджеру», «Письмо клиенту», «Письмо: дайджест», «Письмо: алерт MLOps», выберите
   учётные данные, укажите адреса и включите узлы (**Activate / Enable**).
2. **Google Sheets**: *Credentials → Add → Google Sheets OAuth2* (Google Cloud: включить Sheets API, создать
   OAuth-клиент). Создайте таблицу с листами:
   * «Сделки»: `Дата, Заявка, Действие, Автомобиль, Цена продавца, Справедливая цена, Целевая цена, Клиент, Отчёт`;
   * «Предложения»: `Дата, №, Автомобиль, Год, Пробег, км, Цена, €, Оценка ML, €, Выгода, %`.

   В узлах Google Sheets замените `ВАШ_ID_ТАБЛИЦЫ` ссылкой на таблицу и включите узлы.
3. Ссылки «Одобрить / Отклонить» в письме строятся из `$execution.resumeUrl`. Чтобы они открывались
   у менеджера, у n8n должен быть корректный `WEBHOOK_URL` (публичный адрес n8n).

## 5. Ежедневный workflow

Узлы «API: …» используют адрес `={{ $env.API_BASE_URL || 'http://127.0.0.1:8000' }}`: локально (`make n8n`)
обращаются к `http://127.0.0.1:8000`, а в Docker Compose — автоматически к `http://api:8000`.
Для демонстрации нажмите **Execute workflow** — будут видны лучшие предложения и результат проверки дрейфа (`dataset=log`).
