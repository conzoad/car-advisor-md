PY ?= .venv/bin/python

.PHONY: setup data train pipeline app api agent test notebooks drift mlflow docker n8n

setup:            ## виртуальное окружение и зависимости (точные версии из requirements-lock.txt)
	python3 -m venv .venv
	$(PY) -m pip install -r requirements-lock.txt
	$(PY) -m pip install --no-deps -e .

data:             ## загрузка датасета → БД → проверка качества
	$(PY) -m car_advisor.data.database
	$(PY) -m car_advisor.data.quality

train:            ## сравнение моделей, тюнинг, MLflow, SHAP
	$(PY) -m car_advisor.ml.train

pipeline:         ## всё с нуля одной командой
	$(PY) -m car_advisor.pipeline --fresh

app:              ## веб-приложение http://localhost:8501
	$(PY) -m streamlit run app/streamlit_app.py

api:              ## REST API http://localhost:8000/docs
	$(PY) -m uvicorn car_advisor.api.main:app --port 8000

agent:            ## AI-агент из командной строки
	$(PY) -m car_advisor.agent.service "Подбери универсал до 8000 евро, дизель, автомат, не старше 2010 года"

test:
	$(PY) -m pytest -q

notebooks:        ## пересчитать ноутбуки с результатами
	cd notebooks && ../$(PY) -m jupyter nbconvert --to notebook --execute --inplace *.ipynb

drift:
	$(PY) -m car_advisor.monitoring.drift --dataset scenario

mlflow:           ## интерфейс MLflow http://localhost:5000
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker:
	docker compose up --build

n8n:              ## n8n для локального демо (Linux): http://localhost:5678, workflow импортированы и опубликованы
	bash scripts/n8n-local.sh
