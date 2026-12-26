#!/bin/sh
# Builds oslom_undir only (no infomap, louvain or copra helpers), with the C++ compiler from the ziglang Python package.
set -e; H="$(cd "$(dirname "$0")" && pwd)"; S="$H/../oslom_src/OSLOM2/Sources_2_5/OSLOM_files"; PY="$H/../../.venv/Scripts/python.exe"
"$PY" -m ziglang c++ -O3 -std=c++17 -w -fpermissive -include "$H/safe_system.h" -o "$H/oslom_undir.exe" "$S/main_undirected.cpp"
