#!/usr/bin/env python3
"""s100: stop-Colab-runtime gate — DRY-RUN ONLY.

Turns operator-supplied evidence into a stop plan, a refusal, or a
post-stop evidence classification. It makes no network calls, reads
no credentials or environment variables, and refuses --live: the
actual unassign is a separate, explicitly authorised session
through the approved connector (runtime proxy *.prod.r.colab.dev +
googleapis.com only, CLAUDE.md rule 9 — never a google.com
subdomain).

Fail-closed by design: every gate must hold before a plan is
emitted, an exec-state 404 is never proof of "stopped" (s96: it
also means an expired proxy token on a live runtime), and unknown
evidence classifies as UNKNOWN, never rounded down to STOPPED.
"""
import argparse
import re
import sys

ALLOWED_SUFFIXES = (".prod.r.colab.dev", ".googleapis.com")
ALLOWED_EXACT = ("prod.r.colab.dev", "googleapis.com")
CACHE_DECIDED = ("reexported", "waived", "ghactions")


def validate_endpoint(url):
    """Return the host if allowed, else raise ValueError (rule 9)."""
    # Hand-parsed on purpose: no urllib import at all (H5), so the
    # dry-run purity scan is a plain import grep.
    m = re.fullmatch(r"https://([^/@:?#\s]+)(?::\d+)?(?:[/?#]\S*)?",
                     url.strip())
    if not m:
        raise ValueError(
            "endpoint must be https with no userinfo: %r" % url)
    host = m.group(1).lower()
    if not host or host == "google.com" or host.endswith(".google.com"):
        raise ValueError("google.com endpoints are forbidden: %r" % host)
    if host in ALLOWED_EXACT or host.endswith(ALLOWED_SUFFIXES):
        return host
    raise ValueError(
        "host not in allowlist (*.prod.r.colab.dev, "
        "*.googleapis.com): %r" % host)


def plan_stop(expected_id, observed_id=None, list_runtimes="present",
              authorised=False, no_job_running=False,
              checkpoint_verified=False, discard_authorised=False,
              cache="undecided", endpoint=None):
    """Return (verdict, lines). Pure function of supplied evidence.

    verdict: PLAN | REFUSE | ALREADY_STOPPED | UNKNOWN
    """
    if not expected_id:
        return "REFUSE", ["gate missing: expected-runtime-id"]
    # H4: already absent = success no-op, nothing destructive to
    # gate. Safe to re-run after compactions/restarts.
    if list_runtimes == "absent":
        return "ALREADY_STOPPED", [
            "runtime %s absent from list_runtimes; no unassign "
            "step emitted" % expected_id]
    if list_runtimes in ("401", "timeout", "unknown"):
        return "UNKNOWN", [
            "cannot verify runtime identity: list_runtimes=%s; "
            "escalate per s96, do not unassign blind"
            % list_runtimes]
    missing = []
    if not authorised:
        missing.append("authorised (explicit stop authorisation)")
    if not observed_id:
        missing.append("observed-runtime-id (from list_runtimes)")
    elif observed_id != expected_id:
        missing.append(
            "runtime-id-match (observed %s != expected %s; refusing "
            "to stop a runtime other than the named one)"
            % (observed_id, expected_id))
    if not no_job_running:
        missing.append("no-job-running (exec-state probe)")
    if not (checkpoint_verified or discard_authorised):
        missing.append(
            "checkpoint-verified (or separate discard-authorised "
            "from Jon)")
    if cache not in CACHE_DECIDED:
        missing.append(
            "cache disposition decided (reexported|waived|"
            "ghactions, got %s)" % cache)
    if not endpoint:
        missing.append("endpoint (*.prod.r.colab.dev|*.googleapis.com)")
    else:
        try:
            validate_endpoint(endpoint)
        except ValueError as e:
            missing.append("endpoint fence: %s" % e)
    if missing:
        return "REFUSE", ["gate missing: %s" % m for m in missing]
    state = ("discard authorised by Jon; runtime-local state will "
             "be lost" if discard_authorised and not checkpoint_verified
             else "checkpoint exported and hash-verified")
    return "PLAN", [
        "1. re-probe exec-state via %s (in-place status cell); "
        "abort if a job is running" % endpoint,
        "2. %s; cache disposition: %s" % (state, cache),
        "3. unassign exactly runtime %s via the approved "
        "connector googleapis route (one attempt, no retry loop)"
        % expected_id,
        "4. verify: list_runtimes via googleapis must no longer "
        "contain %s; exec-state 404 alone is not proof (s96)"
        % expected_id,
        "5. record authorisation, checkpoint/cache hashes, "
        "unassign outcome and verification evidence in the run "
        "write-up (hosts/status codes only, no tokens)",
    ]


def classify(expected_id, list_runtimes, exec_state="none",
             phase="after"):
    """Classify post-stop (or pre-stop) evidence.

    verdict: STOPPED | ALREADY_STOPPED | NOT_STOPPED | UNKNOWN
    Absence from list_runtimes is the only proof of stopped (H2);
    401/timeout/404-only evidence is UNKNOWN (H2/H3).
    """
    if not expected_id:
        return "UNKNOWN", ["no expected-runtime-id supplied"]
    if list_runtimes == "present":
        return "NOT_STOPPED", [
            "runtime %s still present in list_runtimes; report, "
            "do not repeatedly unassign" % expected_id]
    if list_runtimes == "absent":
        if exec_state == "ok":
            return "UNKNOWN", [
                "contradictory evidence: absent from list_runtimes "
                "but exec-state ok; re-probe before claiming "
                "stopped"]
        verdict = "ALREADY_STOPPED" if phase == "before" else "STOPPED"
        return verdict, [
            "runtime %s absent from list_runtimes (googleapis); "
            "exec-state=%s is corroboration only, not the proof"
            % (expected_id, exec_state)]
    if list_runtimes == "401":
        return "UNKNOWN", [
            "list_runtimes 401 = OAuth layer expired (s96); says "
            "nothing about the runtime; escalate for re-consent, "
            "keep GH Actions fallback armed, no retry loop"]
    if list_runtimes == "timeout":
        return "UNKNOWN", [
            "list_runtimes timeout; one bounded re-probe, then "
            "escalate as UNKNOWN — never round down to stopped"]
    # list evidence unavailable: exec-state alone can never prove it
    return "UNKNOWN", [
        "no list_runtimes evidence; exec-state=%s alone cannot "
        "prove stopped (404 also = expired proxy token on a live "
        "runtime, s96)" % exec_state]


def main(argv=None):
    p = argparse.ArgumentParser(
        description="s100 stop-runtime dry-run gate (no live mode)")
    p.add_argument("--live", action="store_true",
                   help="refused: live stop is a separate session")
    p.add_argument("--classify", action="store_true",
                   help="classify evidence instead of planning")
    p.add_argument("--expected-runtime-id", required=True)
    p.add_argument("--observed-runtime-id")
    p.add_argument("--list-runtimes", default="present",
                   choices=["present", "absent", "401", "timeout",
                            "unknown"])
    p.add_argument("--exec-state", default="none",
                   choices=["ok", "404", "timeout", "none"])
    p.add_argument("--phase", default="after",
                   choices=["before", "after"])
    p.add_argument("--authorised", action="store_true")
    p.add_argument("--no-job-running", action="store_true")
    p.add_argument("--checkpoint-verified", action="store_true")
    p.add_argument("--discard-authorised", action="store_true")
    p.add_argument("--cache", default="undecided",
                   choices=["undecided"] + list(CACHE_DECIDED))
    p.add_argument("--endpoint")
    a = p.parse_args(argv)
    if a.live:
        print("REFUSED: --live is not implemented; the live stop "
              "is a separate, explicitly authorised connector "
              "session (rule 9: *.prod.r.colab.dev + "
              "googleapis.com only)", file=sys.stderr)
        return 2
    if a.classify:
        verdict, lines = classify(a.expected_runtime_id,
                                  a.list_runtimes, a.exec_state,
                                  a.phase)
    else:
        verdict, lines = plan_stop(
            a.expected_runtime_id, a.observed_runtime_id,
            a.list_runtimes, a.authorised, a.no_job_running,
            a.checkpoint_verified, a.discard_authorised, a.cache,
            a.endpoint)
    print("VERDICT %s" % verdict)
    for line in lines:
        print(line)
    return 0 if verdict in ("PLAN", "STOPPED",
                            "ALREADY_STOPPED") else 1


if __name__ == "__main__":
    sys.exit(main())
