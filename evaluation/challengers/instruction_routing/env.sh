# Source from the repository root.
export ROUTE_RUN="${ROUTE_RUN:-/private/tmp/dex16-routing-6fb89-v1}"
export ROUTE_SRC="$PWD/evaluation/challengers/instruction_routing"
export SHARED_RC="${SHARED_RC:-$HOME/.t3/projects/reality-check-hack/.local}"
export EPY="${EPY:-$HOME/Downloads/reality-check-practice/engine/.venv/bin/python}"
export RC_ENGINE_DIR="$SHARED_RC/contestant-pack/engine"
export RC_WEIGHTS_DIR="$SHARED_RC/releases/kazy/4437ceb9dcab7be8e8e52ee15bed89dd37d857a3-ab823f483316f619f091c7a2201249b8ef1f5127/weights"
export PYTHONPATH="$RC_ENGINE_DIR:$SHARED_RC/contestant-pack/starter/rc_sdk:$SHARED_RC/playground/cv413"
export RC_SAFETY_STOP=enforce OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
