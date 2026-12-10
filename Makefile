# Project 1 - market-risk study. `make run` builds everything from data/raw to the handbook.
PY        ?= python3
export PYTHONPATH := src
RAW       ?= data/raw
BANK_FILE ?= $(RAW)/NIFTY_BANK.xlsx
NIFTY_FILE?= $(RAW)/NIFTY_50.xlsx
RBI_FILE  ?= $(RAW)/RBI_policy_rates.xlsx
HOLIDAYS  ?= $(RAW)/nse_holidays.csv
DB        ?= data/risk.db

ASSETS := --asset NSEBANK=$(BANK_FILE)
ifneq ($(wildcard $(NIFTY_FILE)),)
ASSETS += --asset NSEI=$(NIFTY_FILE)
endif
ifneq ($(wildcard $(HOLIDAYS)),)
HOL := --holidays $(HOLIDAYS)
endif
ifneq ($(wildcard $(RBI_FILE)),)
RBI := --rbi-xlsx $(RBI_FILE)
endif

.PHONY: data eda models backtest backtest-eval limits exhibit memo report dashboard test run clean
data:
	$(PY) -m risk1.data_pipeline $(ASSETS) $(RBI) $(HOL) --db $(DB) --reports reports

test:
	$(PY) -m pytest -q

eda: data
	$(PY) -m risk1.eda --db $(DB) --out reports/eda

models: data
	$(PY) -m risk1.models --db $(DB) --out reports/models

backtest: data
	$(PY) -m risk1.backtest --db $(DB) --out reports/backtest
	$(PY) -m risk1.backtest_report --dir reports/backtest

# re-evaluate rules/report from saved daily forecasts (seconds instead of ~4 minutes)
backtest-eval:
	$(PY) -m risk1.backtest --db $(DB) --out reports/backtest --reuse
	$(PY) -m risk1.backtest_report --dir reports/backtest

dashboard:
	streamlit run app/streamlit_app.py

limits: backtest
	$(PY) -m risk1.limits --db $(DB)

exhibit: limits
	$(PY) -m risk1.exhibit
	@if command -v soffice >/dev/null; then $(PY) tools/recalc_check.py reports/Project1_Risk_Exhibit.xlsx; \
	else echo "WARNING: LibreOffice not found; formulas will calculate when the file is opened in Excel"; fi

memo: limits
	$(PY) -m risk1.memo

# handbook: pdflatex; without it, pandoc (-> PDF via wkhtmltopdf, else standalone HTML). Force with RISK1_FORCE_PANDOC=1.
report: exhibit
	$(PY) -m risk1.handbook

run: data eda models backtest limits exhibit memo report

clean:
	rm -f $(DB) data/repo_rate.csv reports/data_quality_report.md reports/gap_report.csv
	rm -rf reports/eda reports/models reports/backtest reports/limits reports/memo reports/Project1_Risk_Exhibit.xlsx \
	  reports/project_handbook.* reports/project_handbook_pandoc.* reports/handbook_figures
