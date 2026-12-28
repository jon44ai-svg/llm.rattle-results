#!/usr/bin/env python3
"""s97: runtime keep-alive / idle-timeout planner — DRY-RUN ONLY.

Simulates a check schedule for a long-running Colab job so the
operator checkpoints before an idle reclaim and stops at a hard
max-runtime cap. It makes no network calls, reads no credentials
or environment variables, and refuses --live: connecting is a
separate, explicitly authorised session through the approved
connector (runtime proxy *.prod.r.colab.dev + googleapis.com
only, CLAUDE.md rule 9 — never a google.com subdomain).

Semantics: a check verifies REAL work is progressing (job output
advanced, checkpoint is fresh). An "ok" check therefore counts as
activity; a "fail" check (unreachable, stalled, auth error) does
not. This planner never fabricates activity to evade an idle
policy — when work stops progressing it says checkpoint and stop.
"""
import argparse
import random
import re
import sys

ALLOWED_SUFFIXES = (".prod.r.colab.dev", ".googleapis.com")
ALLOWED_EXACT = ("prod.r.colab.dev", "googleapis.com")


def validate_endpoint(url: str) -> str:
    """Return the host if allowed, else raise ValueError (rule 9)."""
    # Hand-parsed on purpose: no urllib import at all (H3), so the
    # dry-run purity scan is a plain import grep.
    m = re.fullmatch(r"https://([^/@:?#\s]+)(?::\d+)?(?:[/?#]\S*)?",
                     url.strip())
    if not m:
        raise ValueError(
            f"endpoint must be https with no userinfo: {url!r}")
    host = m.group(1).lower()
    if not host or host == "google.com" or host.endswith(".google.com"):
        raise ValueError(f"google.com endpoints are forbidden: {host!r}")
    if host in ALLOWED_EXACT or host.endswith(ALLOWED_SUFFIXES):
        return host
    raise ValueError(
        f"host not in allowlist (*.prod.r.colab.dev, "
        f"*.googleapis.com): {host!r}")


def check_interval(idle_timeout_min: float) -> float:
    """clamp(idle/6, 1, 15): >=3 checks before the idle deadline."""
    if idle_timeout_min <= 0:
        raise ValueError("idle timeout must be positive")
    return min(15.0, max(1.0, idle_timeout_min / 6.0))


def simulate(idle_timeout_min=90.0, max_runtime_min=720.0,
             checkpoint_lead_min=10.0, outcomes=("ok",),
             jitter_min=0.0, seed=97, max_consecutive_fail=3):
    """Return (events, verdict). Times are minutes from start.

    events: list of (t, action, detail). Outcomes cycle if the
    schedule outruns the supplied sequence; the last outcome
    repeats (so ("fail",) means every check fails).
    """
    if max_runtime_min <= 0 or checkpoint_lead_min < 0:
        raise ValueError("max_runtime must be > 0, lead >= 0")
    if checkpoint_lead_min >= idle_timeout_min:
        raise ValueError("checkpoint lead must be < idle timeout")
    if not outcomes or any(o not in ("ok", "fail") for o in outcomes):
        raise ValueError("outcomes must be a non-empty ok/fail sequence")
    interval = check_interval(idle_timeout_min)
    rng = random.Random(seed)
    events = [(0.0, "START",
               f"idle={idle_timeout_min:g}m interval={interval:g}m "
               f"max_runtime={max_runtime_min:g}m "
               f"checkpoint_lead={checkpoint_lead_min:g}m")]
    last_activity = 0.0
    fails = 0
    t = 0.0
    i = 0
    while True:
        step = interval
        if fails:  # retry sooner after a failure, floor 5 minutes
            # (never hammer an unreachable runtime)
            step = max(min(5.0, interval), interval / (2 ** fails))
        if jitter_min:
            step += rng.uniform(0.0, jitter_min)
        t_next = t + step
        deadline = last_activity + idle_timeout_min
        checkpoint_at = deadline - checkpoint_lead_min
        # Checkpoint decision fires at checkpoint_at even if the
        # next scheduled check would land after it.
        if t_next >= checkpoint_at and fails:
            t = min(checkpoint_at, max_runtime_min)
            events.append((t, "CHECKPOINT_AND_STOP",
                           f"no activity since {last_activity:g}m; "
                           f"idle deadline {deadline:g}m"))
            return events, "checkpoint_and_stop"
        if t_next >= max_runtime_min:
            events.append((max_runtime_min, "STOP_MAX_RUNTIME",
                           "hard cap reached; checkpoint + stop runtime"))
            return events, "stop_max_runtime"
        t = t_next
        outcome = outcomes[min(i, len(outcomes) - 1)]
        i += 1
        if outcome == "ok":
            last_activity = t
            fails = 0
            events.append((t, "CHECK_OK",
                           "real work progressing; activity recorded"))
        else:
            fails += 1
            events.append((t, "CHECK_FAIL",
                           f"no progress/unreachable ({fails} consecutive)"))
            if fails >= max_consecutive_fail:
                events.append((t, "CHECKPOINT_AND_STOP",
                               f"{fails} consecutive failures; do not "
                               f"wait for the idle deadline"))
                return events, "checkpoint_and_stop"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="simulate only (the only mode; default)")
    ap.add_argument("--live", action="store_true",
                    help="refused: live connection is out of scope")
    ap.add_argument("--endpoint",
                    default="https://example.prod.r.colab.dev",
                    help="runtime proxy URL to validate (never fetched)")
    ap.add_argument("--idle-timeout-min", type=float, default=90.0,
                    help="assumed idle timeout; an input, not a "
                         "claimed Colab constant")
    ap.add_argument("--max-runtime-min", type=float, default=720.0)
    ap.add_argument("--checkpoint-lead-min", type=float, default=10.0)
    ap.add_argument("--simulate", default="ok",
                    help="comma list of ok/fail check outcomes; "
                         "the last one repeats")
    ap.add_argument("--jitter-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=97)
    args = ap.parse_args(argv)
    if args.live:
        print("REFUSED: --live is out of scope for s97; this tool "
              "is dry-run only and holds no credentials.",
              file=sys.stderr)
        return 2
    try:
        host = validate_endpoint(args.endpoint)
        events, verdict = simulate(
            idle_timeout_min=args.idle_timeout_min,
            max_runtime_min=args.max_runtime_min,
            checkpoint_lead_min=args.checkpoint_lead_min,
            outcomes=tuple(s.strip() for s in args.simulate.split(",")),
            jitter_min=args.jitter_min, seed=args.seed)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"dry-run only: no network, no credentials; host={host}")
    for t, action, detail in events:
        print(f"t+{t:7.2f}m  {action:<20} {detail}")
    print(f"verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
