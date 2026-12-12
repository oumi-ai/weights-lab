#!/usr/bin/env bash
# One unattended run: propose (steps 2-4), then gate on dev (step 5), up to the spec's iteration
# budget, then a single held-out gate on the first candidate that passes dev. Nothing prompts.
# Exit 0 means a candidate passed held-out; RUN/RESULT.json names its edit bundle.
#
#   ./run_loop.sh SPEC RUN
#
# LAB overrides the command that runs a script, such as LAB="uv run oumi-weights-lab script".
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
spec="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
mkdir -p "$2"
run="$(cd "$2" && pwd)"
lab=${LAB:-oumi-weights-lab script}
iterations=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['budget']['iterations'])" "$spec")
previous=""
for i in $(seq 1 "$iterations"); do
  it="$run/iter-$i"
  $lab "$here/propose.py" "$spec" "$it" $previous
  if $lab "$here/gate.py" "$spec" "$it/edits" "$it/gate-dev.json"; then
    if $lab "$here/gate.py" "$spec" "$it/edits" "$run/gate-final.json" --final; then
      echo "{\"result\": \"pass\", \"iteration\": $i, \"edits\": \"$it/edits\"}" > "$run/RESULT.json"
      cat "$run/RESULT.json"
      exit 0
    fi
    echo '{"result": "failed held-out, which is now spent: write new held-out rows"}' > "$run/RESULT.json"
    cat "$run/RESULT.json"
    exit 1
  fi
  previous="$it/proposal.json"
done
echo "{\"result\": \"no candidate passed dev in $iterations iterations\"}" > "$run/RESULT.json"
cat "$run/RESULT.json"
exit 1
