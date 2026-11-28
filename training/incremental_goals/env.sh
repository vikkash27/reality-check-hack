# Source from the repository root. Override these paths for another machine.
export DEX12_SHARED="${DEX12_SHARED:-$HOME/.t3/projects/reality-check-hack/.local}"
export DEX12_RUN="${DEX12_RUN:-$DEX12_SHARED/incremental-goals/v1}"
export PACK="${PACK:-$DEX12_SHARED/contestant-pack}"
export EPY="${EPY:-$HOME/Downloads/reality-check-practice/engine/.venv/bin/python}"
export RC_ENGINE_DIR="$PACK/engine" RC_SDK_DIR="$PACK/starter/rc_sdk"
export RC_WEIGHTS_DIR="${RC_WEIGHTS_DIR:-$DEX12_SHARED/releases/kazy/4437ceb9dcab7be8e8e52ee15bed89dd37d857a3-ab823f483316f619f091c7a2201249b8ef1f5127/weights}"
export PYTHONPATH="$PWD:$DEX12_RUN/arms/prior:$DEX12_RUN/harness:$RC_ENGINE_DIR:$RC_SDK_DIR:$DEX12_SHARED/playground/cv413"
export RC_SAFETY_STOP=enforce VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
