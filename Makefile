# Usage: make <target> DATASET=mock|real   (default mock)
DATASET ?= mock
export TS_DATASET=$(DATASET)

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

test:
	pytest -q

index:            ## build BM25 + dense indexes and the co-usage graph
	python -m toolscout.build_index

ablation:         ## run every config on dev and test, write runs/ and results tables
	python -m toolscout.experiments --split dev
	python -m toolscout.experiments --split test

ltr:              ## train LambdaMART on train, tune on dev; then the two ablation models (fair full_minus_* rows)
	python -m toolscout.ltr.train_lambdamart
	python -m toolscout.ltr.train_lambdamart --reuse --drop ce
	python -m toolscout.ltr.train_lambdamart --reuse --drop graph

demo:
	python -m toolscout.demo.app

mcp:
	python -m toolscout.serve.mcp_server
