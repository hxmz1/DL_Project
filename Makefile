PYTHON ?= .\.venv\Scripts\python.exe

.PHONY: install test lint pipeline quick-pipeline repro reports

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests scripts --ignore LOG015,TRY004

pipeline:
	$(PYTHON) -m src.pipeline.run_pipeline

quick-pipeline:
	$(PYTHON) -m src.pipeline.run_pipeline --quick

repro:
	dvc repro

reports:
	$(PYTHON) scripts/build_figures.py
	$(PYTHON) scripts/build_reports.py
