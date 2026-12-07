Q2R_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; export Q2R_ROOT; cd "$Q2R_ROOT"
export PATH=$Q2R_ROOT/.venv/bin:$PATH
export HF_HOME=$Q2R_ROOT/.hf
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=WARNING
export MLFLOW_ALLOW_FILE_STORE=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
