#!/usr/bin/env bash
# Runs every section-10 codelab in order and saves console output next to each part.
set -euo pipefail
cd "$(dirname "$0")"
run() { echo; echo "################ $1"; shift; python3 "$@" | tee "$OUTFILE"; }
mkdir -p part0_reading/outputs part1_budget_rsi/outputs part2_so_rsi/outputs \
         part3_scaling_coordination/outputs part4_adaptive_workflows/outputs part5_environments_metrics/outputs
OUTFILE=part0_reading/outputs/audit_original_demos.txt      run "Part 0  labs 10.01-10.02" part0_reading/audit_original_demos.py
OUTFILE=part1_budget_rsi/outputs/budget_rsi_run.txt          run "Part 1  labs 10.03-10.04" part1_budget_rsi/budget_rsi.py
OUTFILE=part1_budget_rsi/outputs/extend_run.txt              run "Part 1  lab 10.05"        part1_budget_rsi/budget_rsi_extend.py
OUTFILE=part2_so_rsi/outputs/so_rsi_run.txt                  run "Part 2  lab 10.06"        part2_so_rsi/so_rsi.py
OUTFILE=part2_so_rsi/outputs/analyze_probes_run.txt          run "Part 2  lab 10.07"        part2_so_rsi/analyze_probes.py
OUTFILE=part2_so_rsi/outputs/debugging_session_run.txt       run "Part 2  lab 10.08"        part2_so_rsi/debugging_session.py
OUTFILE=part3_scaling_coordination/outputs/leader_follower_run.txt run "Part 3  lab 10.10" part3_scaling_coordination/leader_follower.py
OUTFILE=part3_scaling_coordination/outputs/swarm_run.txt     run "Part 3  lab 10.11"        part3_scaling_coordination/swarm.py
OUTFILE=part4_adaptive_workflows/outputs/rsiflow_run.txt     run "Part 4  lab 10.13"        part4_adaptive_workflows/rsiflow.py
OUTFILE=part4_adaptive_workflows/outputs/self_hpo_run.txt    run "Part 4  lab 10.14"        part4_adaptive_workflows/self_hpo.py
OUTFILE=part5_environments_metrics/outputs/rsi_index_run.txt run "Part 5  lab 10.15"        part5_environments_metrics/rsi_index.py
OUTFILE=part5_environments_metrics/outputs/metrics_run.txt   run "Part 5  lab 10.17"        part5_environments_metrics/metrics.py
echo; echo "All labs finished."
