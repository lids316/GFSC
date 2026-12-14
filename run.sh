export PYTHONPATH=`pwd`
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# seed: 2021, 2121, 2221, 2321, 2421
# task_name: Tacred, FewRel
CUDA_VISIBLE_DEVICES=$1 python3 main.py --task_name Tacred  --seed 2021;
