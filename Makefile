PY ?= .venv/bin/python

.PHONY: install data eda train all quick notebook report check clean

install:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.generate_data
	$(PY) -m src.build_dataset

eda:
	$(PY) -m src.eda

train:
	$(PY) -m src.train

all:
	$(PY) -m src.run_all

quick:
	$(PY) -m src.run_all --no-tune

notebook:
	$(PY) scripts/build_notebook.py

report:
	$(PY) scripts/build_report.py

check:
	$(PY) -m src.selftest

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf data/processed/*.csv models/*.joblib reports/*.json reports/*.csv
