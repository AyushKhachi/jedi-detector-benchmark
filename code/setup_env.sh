#!/bin/bash
# One-time setup on the LOGIN node (jiit-master):   cd ~/Jedi/HPC_All_Models && bash setup_env.sh
# Creates the 'jedi' conda env, converts the dataset and pre-downloads all pretrained weights,
# so no GPU time is spent on installs/downloads. Safe to re-run.
set -e
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/Modules/init/bash 2>/dev/null || true
module load anaconda3/anaconda
if ! conda env list | grep -qE '^jedi\s'; then
    conda create -n jedi python=3.11 -y
fi
source activate jedi
pip install --upgrade pip
# CUDA 12.4 wheels run on the node's driver 525 (CUDA 12.x minor-version compatibility)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics "transformers>=5.1,<6" timm "rfdetr[train,loggers]" pycocotools tidecv \
            pandas matplotlib seaborn scipy pyyaml jupyter nbconvert ipykernel
python -c "import torch, torchvision, ultralytics, transformers, rfdetr; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__, '| transformers', transformers.__version__, '| rfdetr', __import__('importlib.metadata').metadata.version('rfdetr'))"

export JEDI_DATA_ROOT=${JEDI_DATA_ROOT:-$HOME/Jedi/Dataset/JediOrganismDetectionDataset}
export JEDI_WORK=${JEDI_WORK:-$HOME/Jedi/work}
export HF_HOME=${HF_HOME:-$HOME/Jedi/hf_cache}
python -u run_benchmark.py --prepare --work $JEDI_WORK
echo "Setup complete. Next: qsub -v JEDI_SMOKE=1 -l walltime=02:00:00 jedi_job.pbs"
