#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 source/run_project.py
python3 source/make_analysis_assets.py
if command -v iverilog >/dev/null && command -v vvp >/dev/null; then
    iverilog -g2012 -s mac_pe_tb -o generated/mac_pe.vvp source/rtl/mac_pe.v source/rtl/mac_pe_tb.v
    vvp generated/mac_pe.vvp > results/rtl_simulation_log.txt
fi
