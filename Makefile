.PHONY: install test lint demo experiments figures reproduce export

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check flar_td tests

demo:
	flar-td demo --rounds 5 --workdir runs/demo

experiments:
	flar-td experiments --out results --seeds 10 --rounds 20

figures:
	flar-td figures --results results

reproduce: experiments figures

export:
	flar-td export --results results --to ../flar-td-arxiv
