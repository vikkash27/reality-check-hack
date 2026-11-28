PYTHON ?= python3
WEIGHTS ?= .local/weights/contract-smoke
PORT ?= 8080
PRACTICE_ARGS ?=

.PHONY: help check model-check smoke test doctor pack smoke-weights serve practice preflight

help:
	@$(PYTHON) -c 'print("Targets: check model-check smoke test doctor pack smoke-weights serve practice preflight")'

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

preflight:
	$(PYTHON) tools/preflight.py
