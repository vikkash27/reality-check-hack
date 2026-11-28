PYTHON ?= python3
WEIGHTS ?= .local/weights/contract-smoke
PORT ?= 8080
PRACTICE_ARGS ?=
LOCAL_ENGINE_PORT ?= 18091
LOCAL_ENGINE_COMPOSE = RC_ENGINE_REVISION="$$(cat .local/contestant-pack/PUBLISHED_FROM)" LOCAL_ENGINE_PORT="$(LOCAL_ENGINE_PORT)" docker compose -f infra/practice/compose.yaml

.PHONY: help check model-check smoke test doctor pack smoke-weights serve practice preflight local-engine local-engine-stop bench

help:
	@$(PYTHON) -c 'print("Targets: check model-check smoke test doctor pack smoke-weights serve practice preflight local-engine local-engine-stop bench")'

check:
	$(PYTHON) tools/run_checks.py

model-check:
	$(PYTHON) tools/model_check.py --weights "$(WEIGHTS)"

smoke:
	$(PYTHON) tools/run_checks.py --smoke-only

test:
	PYTHONPATH=.:rc_sdk $(PYTHON) -m unittest discover -s tests -v

doctor:
	$(PYTHON) tools/doctor.py

pack:
	@test -n "$(PACK_ZIP)" || (echo "Set PACK_ZIP=/absolute/path/reality-check-contestant-pack.zip"; exit 2)
	$(PYTHON) tools/import_participant_pack.py --archive "$(PACK_ZIP)"

smoke-weights:
	$(PYTHON) scripts/make_smoke_weights.py .local/weights/contract-smoke

serve:
	$(PYTHON) tools/serve_policy.py --weights "$(WEIGHTS)" --port "$(PORT)"

practice:
	@$(PYTHON) tools/practice.py --weights "$(WEIGHTS)" $(PRACTICE_ARGS)

local-engine:
	@test -s .local/contestant-pack/PUBLISHED_FROM || (echo "Import the participant pack with make pack first."; exit 2)
	$(LOCAL_ENGINE_COMPOSE) up --build --detach --wait
	@echo "Local public practice engine: http://127.0.0.1:$(LOCAL_ENGINE_PORT)"

local-engine-stop:
	$(LOCAL_ENGINE_COMPOSE) stop engine

bench:
	$(PYTHON) -m evaluation.bench_server --engine "http://127.0.0.1:$(LOCAL_ENGINE_PORT)"

preflight:
	$(PYTHON) tools/preflight.py
