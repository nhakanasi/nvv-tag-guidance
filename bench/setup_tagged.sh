#!/bin/bash
# One environment each for Chatterbox Turbo and Ming (Python 3.12), and the two models' code at the commits we used.
#   PYTHON=python3.12 bash bench/setup_tagged.sh <folder for the environments>
set -e; mkdir -p "${1:?folder for the environments}"; V=$(cd "$1" && pwd); cd "$(dirname "$0")/.."; P=${PYTHON:-python3.12}
get(){ [ -d "third_party/$1" ] || { git clone "$2" "third_party/$1" && git -C "third_party/$1" checkout -q "$3"; }; }
get chatterbox https://github.com/resemble-ai/chatterbox cc812d31d4a9b05452a1b906b086f5417a4cbd4a
get Ming-3.0-tts https://github.com/inclusionAI/Ming-3.0-tts c88c023ea6ccc08fd1e7a1d289cb6246c21deff1
mk(){ n=$1; shift; $P -m venv "$V/$n"; "$V/$n/bin/pip" install -U pip "setuptools<80" wheel; "$V/$n/bin/pip" install torch==2.8.0 torchaudio==2.8.0; "$V/$n/bin/pip" install "$@"; }
mk nvv-chatterbox transformers==5.2.0 diffusers==0.29.0 librosa==0.11.0 s3tokenizer resemble-perth conformer==0.3.2 safetensors==0.5.3 numpy==1.26.4 pyloudnorm omegaconf pykakasi==2.3.0 spacy-pkuseg soundfile pyyaml requests
"$V/nvv-chatterbox/bin/pip" install --no-deps ./third_party/chatterbox   # it reads its own version when imported
mk nvv-ming transformers==4.46.3 accelerate==1.3.0 soundfile==0.12.1 tqdm loguru x_transformers==2.9.2 diffusers==0.33.0 onnxruntime inflect einops packaging numpy==1.26.4 pyyaml requests
echo "Checkpoints: hf download ResembleAI/chatterbox-turbo ; hf download inclusionAI/Ming-3.0-tts-0.5B"
