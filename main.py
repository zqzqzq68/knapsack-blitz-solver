"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one batch of cases from the single file in /input (falling back to
standard input when there is no /input directory) and writes one answer
line per case to /output/<id>.out (falling back to standard output).

Input format: first line T, then per case a line with N and W, then N lines
of weight and value. Every answer is the exact optimal integer value.

Method choice, per case (n = usable items, those with weight <= W and
value > 0; SW / SV = their total weight / value):

* SW <= W: every usable item fits, so the answer is SV.
* Otherwise the cheapest exact method that the case's bounds allow:
  - DP over capacities, cost n * W (valid when n * W <= 2,000,000),
  - DP over values (min weight per value), cost n * SV (valid when
    n * SV <= 2,000,000),
  - meet in the middle, cost ~2 ** (n / 2) (valid when n <= 30).
  Both DPs run their inner loops as C-level map() passes over list
  slices, which is several times faster than explicit Python loops,
  and the capacity DP groups equal-weight items so a large batch with
  a small capacity costs far fewer passes.
* If no bound applies (the rules guarantee one does), an exact
  Pareto-frontier method is used as a fallback.
"""

import os
import sys
from bisect import bisect_right
from itertools import repeat
from operator import add

CAP_LIMIT = 2_000_000
VAL_LIMIT = 2_000_000
MITM_LIMIT = 30


def solve_capacity(items, cap):
    """DP over capacities: dp[c] = best value with weight at most c.

    Items sharing a weight are grouped: taking j of them is best done
    with the j highest values, so each group contributes one bounded
    choice per j, read from a pre-group snapshot of dp. Per choice the
    update is dp[s:] = max(dp[s:], dp[:-s] + v), computed with C-level
    map() passes over snapshot slices, so the update stays 0/1.
    """
    groups = {}
    for w, v in items:
        groups.setdefault(w, []).append(v)
    dp = [0] * (cap + 1)
    for w, values in groups.items():
        if len(values) == 1:
            v = values[0]
            dp[w:] = map(max, dp[w:], map(add, dp[:cap + 1 - w], repeat(v)))
            continue
        values.sort(reverse=True)
        base = dp[:]
        total = 0
        limit = min(len(values), cap // w)
        for j in range(1, limit + 1):
            total += values[j - 1]
            shift = j * w
            dp[shift:] = map(
                max, dp[shift:], map(add, base[:cap + 1 - shift], repeat(total))
            )
    return dp[cap]


def solve_value(items, cap, total_value):
    """DP over values: dp[v] = least weight achieving exactly value v.

    Unreachable values start at cap + 1 and only grow from there, so
    they can never be mistaken for an achievable weight within cap.
    The answer is the largest v with dp[v] <= cap.
    """
    dp = [cap + 1] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = map(min, dp[v:], map(add, dp[:total_value + 1 - v], repeat(w)))
    return max([v for v, w in enumerate(dp) if w <= cap], default=0)


def _subsets(part, cap):
    """All (weight, value) pairs of subsets of part that fit in cap."""
    sums = [(0, 0)]
    for w, v in part:
        sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= cap]
    return sums


def solve_meet_in_middle(items, cap):
    """Split the items in half, enumerate each half, then combine."""
    half = len(items) // 2
    left = _subsets(items[:half], cap)
    right = _subsets(items[half:], cap)
    right.sort()
    # Keep only pairs no other pair beats: increasing weight and value.
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    ans = 0
    for w, v in left:
        i = bisect_right(rw, cap - w) - 1
        if i >= 0:
            total = v + rv[i]
            if total > ans:
                ans = total
    return ans


def solve_pareto(items, cap):
    """Exact fallback: keep the nondominated (weight, value) frontier."""
    front = [(0, 0)]
    for w, v in items:
        grown = [(fw + w, fv + v) for fw, fv in front if fw + w <= cap]
        merged = front + grown
        merged.sort(key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                pruned.append((fw, fv))
                best = fv
        front = pruned
    return front[-1][1]


def solve_case(items, cap):
    """Exact optimum for one case."""
    if cap <= 0:
        return 0
    usable = [(w, v) for w, v in items if w <= cap and v > 0]
    if not usable:
        return 0
    n = len(usable)
    total_weight = 0
    total_value = 0
    for w, v in usable:
        total_weight += w
        total_value += v
    if total_weight <= cap:
        return total_value
    cap_cost = n * cap
    val_cost = n * total_value
    mitm_cost = None
    if n <= MITM_LIMIT:
        mitm_cost = ((1 << (n // 2)) + (1 << (n - n // 2))) * 3
    method = None
    best_cost = None
    if cap_cost <= CAP_LIMIT:
        method, best_cost = 0, cap_cost
    if val_cost <= VAL_LIMIT and (best_cost is None or val_cost < best_cost):
        method, best_cost = 1, val_cost
    if mitm_cost is not None and (best_cost is None or mitm_cost < best_cost):
        method, best_cost = 2, mitm_cost
    if method == 0:
        return solve_capacity(usable, cap)
    if method == 1:
        return solve_value(usable, cap, total_value)
    if method == 2:
        return solve_meet_in_middle(usable, cap)
    return solve_pareto(usable, cap)


def _locate_io():
    """Return (input_path, output_path) for the /input /output layout.

    The harness names the directories in MAKEFUN_INPUT_DIR and
    MAKEFUN_OUTPUT_DIR (in a container those are /input and /output;
    under the local process driver they are host staging paths), so
    those variables win over the literal paths. Falls back to
    (None, None), meaning standard input / standard output, when
    there is no input directory or it is empty.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = os.listdir(in_dir)
    except OSError:
        return None, None
    if not names:
        return None, None
    name = sorted(names)[0]
    in_path = os.path.join(in_dir, name)
    if name.endswith(".in"):
        out_name = name[:-3] + ".out"
    else:
        out_name = name + ".out"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    return in_path, os.path.join(out_dir, out_name)


def main():
    in_path, out_path = _locate_io()
    if in_path is None:
        data = sys.stdin.buffer.read()
    else:
        with open(in_path, "rb") as f:
            data = f.read()
    numbers = list(map(int, data.split()))
    pos = 0
    cases = numbers[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        n = numbers[pos]
        cap = numbers[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((numbers[pos], numbers[pos + 1]))
            pos += 2
        answers.append(solve_case(items, cap))
    out = "\n".join(map(str, answers))
    if out:
        out += "\n"
    if out_path is None:
        sys.stdout.write(out)
    else:
        with open(out_path, "w") as f:
            f.write(out)


if __name__ == "__main__":
    main()
