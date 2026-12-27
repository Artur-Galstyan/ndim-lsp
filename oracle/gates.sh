#!/bin/sh
# All gates for a change of the analyzer. Prints one line for each gate and
# exits 1 when one fails. Run from the repository root: sh oracle/gates.sh
# Needs oracle/.venv (see "Outside-truth gate" in llm.txt) and the real
# projects in ~/Workspace.
fail=0
gate() { if [ "$2" = ok ]; then echo "PASS  $1"; else echo "FAIL  $1: $2"; fail=1; fi; }

out=$(cargo test --quiet 2>&1)
bad=$(echo "$out" | grep -c "test result: FAILED\|^error")
gate "cargo test" "$([ "$bad" = 0 ] && echo ok || echo "$(echo "$out" | grep -E '^---- |^error' | head -5 | tr '\n' ' ')")"

warnings=$(cargo clippy --all-targets --all-features 2>&1 | grep -c "^warning\|^error")
gate "clippy" "$([ "$warnings" = 0 ] && echo ok || echo "$warnings warnings")"

cargo build --release >/dev/null 2>&1 || gate "release build" "does not compile"

src=/tmp/ndim-oracle/src
rm -rf "$src" && mkdir -p "$src" && NDIM_DUMP_SOURCES="$src" cargo test --quiet --lib >/dev/null 2>&1
line=$(oracle/.venv/bin/python oracle/check.py "$src" 2>/dev/null | tail -1)
gate "outside truth (test sources)" "$(echo "$line" | grep -q 'wrong shapes: 0, false errors: 0' && echo ok || echo "$line")"

line=$(oracle/.venv/bin/python oracle/check.py oracle/usage --complete 2>/dev/null | tail -1)
gate "usage programs" "$(echo "$line" | grep -q '^programs: [1-9].*wrong shapes: 0, false errors: 0, lost shapes: 0, stale marks: 0, failed programs: 0$' && echo ok || echo "${line:-the check crashed}")"

line=$(oracle/.venv/bin/python bench/jax_compat/check.py 2>&1 | tail -1)
gate "real JAX cases" "$(echo "$line" | grep -q 'runtime cases passed' && echo ok || echo "$line")"

line=$(NDIM_STRESS_RUNS=1 NDIM_BENCH_OUT=/tmp/ndim-bench-gate.json cargo test --release --test lsp_stress lsp_stress_benchmark -- --ignored --nocapture 2>&1 | grep -i "marker failures")
gate "stress markers" "$([ "$line" = "marker failures: 0 in 0 groups" ] && echo ok || echo "$line")"

line=$(cargo test --release --test lsp_stress golden_has_no_internal_names -- --ignored 2>&1 | grep "test result")
gate "no internal names" "$(echo "$line" | grep -q 'ok. 1 passed' && echo ok || echo "$line")"

bin=$(pwd)/target/release/ndim-lsp
for project in "noxton:2 errors, 1 warnings" "equinox:0 errors, 0 warnings" "mujoco:0 errors, 0 warnings" "statedict2pytree:0 errors, 0 warnings"; do
  name=${project%%:*}; want=${project#*:}
  line=$(cd "$HOME/Workspace/$name" 2>/dev/null && "$bin" check . 2>&1 | tail -1)
  gate "real code: $name" "$(echo "$line" | grep -q "$want" && echo ok || echo "$line (expected $want)")"
done

# Speed: the median of the large file against the limit in oracle/speed-limit
# (milliseconds, the median of the last accepted commit plus 10 percent).
median=$(cargo test --release bench_large_file -- --ignored --nocapture 2>&1 | grep -i "analyze" | sed -E 's/.*median ([0-9.]+) ms.*/\1/')
limit=$(cat oracle/speed-limit)
gate "speed (${median} ms, limit ${limit} ms)" "$(awk -v m="$median" -v l="$limit" 'BEGIN { print (m != "" && m <= l) ? "ok" : "too slow" }')"
exit $fail
