#!/bin/bash
#SBATCH --job-name=dreamer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%j.out

source ~/scratch/skemal-proj/Dreamer_v3/venv/bin/activate

# Thread caps to avoid RLIMIT_NPROC issues
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- MuJoCo + EGL backend ---
export MUJOCO_GL=egl
export MJLIB_GL=egl
export PYOPENGL_PLATFORM=egl
export SDL_VIDEODRIVER=dummy
export DISPLAY=

cd ~/scratch/skemal-proj/Dreamer_v3
python Dreamer_main.py