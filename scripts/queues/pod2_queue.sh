#!/bin/bash
# Second Pod (L40, 46 GB): three lanes side by side, each with its own vLLM instance (--gpu-mem 0.3 = 5.4 GiB cache).
# Skips any run whose result file exists.   ./pod2_queue.sh A|B|C
cd /workspace/wsp; source /root/vllm-env/bin/activate
run(){ n=$1; shift; [ -f qwen_results/$n.json ] && return
       python qwen_eval.py --out qwen_results --name $n --gpu-mem 0.3 "$@" > logs/$n.log 2>&1
       grep "^RESULT" logs/$n.log >> logs/summary.log || echo "FAILED $n" >> logs/summary.log; }
B=models/Qwen3.5-0.8B
IFE="--set ifeval --split test --every 1"
case $1 in
A)  # long thinking-on MATH-500 runs moved over from the first Pod
    run full_hu507_think        --ckpt models/hu507        --set math500 --every 1 --thinking 1
    run full_p50c_randdir_think --ckpt models/p50c_randdir --set math500 --every 1 --thinking 1 ;;
B)  # harness receipts: four independent attempts with thinking off (scored offline with the retry and agreement rules)
    run harness_gsm_base_nothink4k --ckpt $B          --set gsm8k --every 3 --thinking 0 --samples 4 --max-tokens 4096
    run harness_gsm_p50c_nothink4k --ckpt models/p50c --set gsm8k --every 3 --thinking 0 --samples 4 --max-tokens 4096
    run harness_ife_base_nothink4  --ckpt $B $IFE --thinking 0 --samples 4 --max-tokens 8192
    run ife_base_budget1024        --ckpt $B $IFE --thinking 1 --think-budget 1024
    run ife_base_budget4096        --ckpt $B $IFE --thinking 1 --think-budget 4096
    run gsm_base_budget4096        --ckpt $B --set gsm8k --every 3 --thinking 1 --think-budget 4096
    run full_base_budget4096       --ckpt $B --set math500 --every 1 --thinking 1 --think-budget 4096 ;;
C)  # does each edit transfer to instruction following?
    run ife_claude1_think   --ckpt models/claude1 $IFE --thinking 1
    run ife_hu507_think     --ckpt models/hu507   $IFE --thinking 1
    run ife_claude1_nothink --ckpt models/claude1 $IFE --thinking 0 --max-tokens 8192
    run ife_hu507_nothink   --ckpt models/hu507   $IFE --thinking 0 --max-tokens 8192 ;;
esac
touch logs/LANE_$1_DONE
