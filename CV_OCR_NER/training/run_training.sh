#!/bin/bash
#SBATCH --job-name=ner_train
#SBATCH --partition=normal
#SBATCH --time=05:50:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/ner_train_%j.out
#SBATCH --error=logs/ner_train_%j.err

set -e

echo "=========================================="
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURMD_NODENAME"
echo "Start   : $(date)"
echo "=========================================="

WORKDIR=~/ner_training
mkdir -p $WORKDIR/models $WORKDIR/logs
cd $WORKDIR

source ~/miniforge3/etc/profile.d/conda.sh
conda activate ner_env

# Install deps (skipped if already installed)
pip install -q transformers torch scikit-learn tqdm seqeval

python train.py \
    --data    dataset.json \
    --epochs  5 \
    --output  ./models \
    --max_len 500 \
    --val_split 0.2 \
    --warmup_ratio 0.1

echo "Done: $(date)"
echo "Best model: $(cat models/best_model_info.json | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d[\"model_name\"], \"F1:\", round(d[\"val_entity_f1\"],4))')"
