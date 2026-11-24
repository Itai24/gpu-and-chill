#!/bin/bash
# End-to-end tests of the real program: bin/server is run on every tests/e2e/*.json and its standard output is
# compared, character by character, with the *.expected file next to it.
#
#   tests/run_e2e.sh             compare the output
#   tests/run_e2e.sh valgrind    also run every program under valgrind: no leak, no invalid access
#                                (the configurations in configs/ that have no expected output are only run
#                                 under valgrind, and must exit with 0)
#
# Build the program first (make -C tests e2e does it): the Makefile of the project puts it in bin/server.
# Not part of the submission.

cd "$(dirname "$0")" || exit 1
SERVER=../bin/server
MODE="$1"

if [ ! -x "$SERVER" ]; then
    echo "bin/server does not exist: run make in the project directory first"
    exit 1
fi

passed=0
failed=0
actual=$(mktemp)
errors=$(mktemp)
trap 'rm -f "$actual" "$errors"' EXIT

run_one() {   # run_one <config> ; the output goes to $actual, the exit code is returned
    if [ "$MODE" = "valgrind" ]; then
        valgrind --leak-check=full --show-reachable=yes --error-exitcode=99 -q "$SERVER" "$1" > "$actual" 2> "$errors"
    else
        "$SERVER" "$1" > "$actual" 2> "$errors"
    fi
}

for config in e2e/*.json; do
    name=${config%.json}
    expected="$name.expected"
    [ -f "$expected" ] || continue
    run_one "$config"
    code=$?
    if [ $code -ne 0 ]; then
        echo "FAIL  $name (exit code $code)"
        [ -s "$errors" ] && head -20 "$errors"
        failed=$((failed + 1))
    elif ! cmp -s "$actual" "$expected"; then
        echo "FAIL  $name (the output is different)"
        diff -u "$expected" "$actual" | head -30
        failed=$((failed + 1))
    else
        echo "ok    $name"
        passed=$((passed + 1))
    fi
done

if [ "$MODE" = "valgrind" ]; then
    for config in ../configs/*.json; do
        [ -f "$config" ] || continue
        run_one "$config"
        code=$?
        if [ $code -ne 0 ]; then
            echo "FAIL  $config (exit code $code)"
            [ -s "$errors" ] && head -20 "$errors"
            failed=$((failed + 1))
        else
            echo "ok    $config (valgrind)"
            passed=$((passed + 1))
        fi
    done
fi

echo
echo "$passed passed, $failed failed"
[ $failed -eq 0 ]
