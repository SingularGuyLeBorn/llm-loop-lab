PY ?= envs/recurloop/Scripts/python.exe

.PHONY: install test eval-stage1 eval-stage2 soup download

install:
	$(PY) -m pip install -e .

test:
	$(PY) -m unittest discover -s tests -v

eval-stage1:
	$(PY) scripts/eval.py stage1

eval-stage2:
	$(PY) scripts/eval.py stage2

soup:
	$(PY) scripts/train.py soup --help

download:
	$(PY) scripts/download.py minicpm --help
