"""Evidence-only checks shared by the log reader and the step controller."""
import re


def route_info(route):
    text = re.sub(r"\s*=\s*", "=", route.lower())
    raw = route.lower()
    solvent = model = None
    if raw:
        solvent = "gas"
        if re.search(r"\bscrf\b", raw):
            match = re.search(r"\bsolvent=([\w-]+)", text)
            solvent = match[1] if match else None
            if method := re.search(r"\b(?:smd|iefpcm|cpcm|pcm)\b", raw):
                model = method[0]
    n = re.search(r"\bnstates?=(\d+)", text)
    return dict(
        solvent=solvent, solvent_model=model, nstates=int(n[1]) if n else None,
        td=bool(re.search(r"\btda?\b", raw)),
        opt=bool(re.search(r"\bopt\b", raw)),
        freq=bool(re.search(r"\bfreq\b", raw)),
        ts=bool(re.search(r"\bopt\s*=?\s*(?:\([^)]*?\b)?(?:ts|qst[23])\b", raw)),
    )


def summarize(steps, *, transition_state=False, expected=None):
    """Aggregate all segments. Last-segment observables remain available for compatibility."""
    findings = []
    baseline = {}
    pending_ts = False
    for i, row in enumerate(steps, 1):
        start = len(findings)

        def flag(code, message, severity="FAIL"):
            findings.append(dict(step=i, severity=severity, code=code, message=message))

        info = route_info(row.get("route", ""))
        if info["opt"]:
            pending_ts = info["ts"]
        ts = transition_state or pending_ts
        row["transition_state"] = ts
        if row["frequencies_cm1"]:
            pending_ts = False
        if row["status"] != "normal":
            flag("termination", row["error_code"] or row["status"])
        if row["imaginary_count"]:
            if not ts:
                flag("imaginary_frequency", f"Minimum has negative frequencies {row['imaginary_frequencies_cm1']} cm^-1")
            elif row["imaginary_count"] != 1:
                flag("ts_modes", "Expected one imaginary mode for a transition state")
        elif ts and row["frequencies_cm1"]:
            flag("ts_modes", "No imaginary mode found for a transition state")
        if info["freq"] and not row["frequencies_cm1"]:
            # Gaussian can expand Opt Freq into an internal frequency job.
            following = steps[i] if i < len(steps) else None
            if not (info["opt"] and following and following["frequencies_cm1"]
                    and not route_info(following.get("route", ""))["td"]):
                flag("missing_frequency", "Requested frequency spectrum missing")
        if row.get("incomplete_modes"):
            flag("invalid_frequency", "Unreadable frequency in spectrum")
        if row.get("unstable"):
            flag("unstable", "Wavefunction instability reported")
        if abs(row.get("s2_delta", 0)) > 0.1 + 1e-10:
            flag("spin_contamination", f"Spin squared deviation {row['s2_delta']:.4f}", "WARN")
        row["solvent_model"] = info["solvent_model"]
        if row.get("solvent") and info["solvent"] not in (None, "gas", row["solvent"]):
            flag("solvent", "Solvent in output conflicts with route")
        if row.get("solvent") is None:
            row["solvent"] = info["solvent"]
            if re.search(r"\bscrf\s*=\s*\(?check\b", row.get("route", ""), re.I):
                row["solvent"] = baseline.get("solvent")
                row["solvent_model"] = baseline.get("solvent_model")
        if row["solvent"] is None and "scrf" in row.get("route", "").lower():
            flag("unknown_solvent", "Cannot resolve solvent from log", "WARN")
        for key in ("charge", "multiplicity", "solvent", "solvent_model"):
            value = row.get(key)
            if value is not None:
                ref = baseline.setdefault(key, value)
                if value != ref:
                    flag(key, f"{key} changed from {ref} to {value}")
        count = info["nstates"] or row.get("nstates")
        row["nstates"] = count
        if info["td"] and not count and not expected:
            flag("unknown_target", "TD/TDA state target missing", "WARN")
        if info["td"] or count:
            check_states(row, count, flag)
        if ts and row["imaginary_count"] == 1:
            row["warnings"] = [w for w in row["warnings"] if "负频率" not in w]
        if row["warnings"] and len(findings) == start:
            flag("review", "Review step warnings", "WARN")
        row["overall_status"] = severity(findings[start:])

    if expected:
        last = steps[-1]
        def require(code, message):
            if not any(f["code"] == code for f in findings):
                findings.append(dict(step=len(steps), severity="FAIL", code=code, message=message))

        for key in ("charge", "multiplicity", "solvent"):
            observed = last.get(key)
            if observed != expected[key]:
                require("expected_" + key, f"Expected {key}={expected[key]}, observed {observed}")
        for row in steps:
            if row.get("route") and row["status"] == "normal":
                if row["charge"] is None or row["multiplicity"] is None:
                    require("missing_identity", "Charge or multiplicity missing in a segment")
        if expected.get("solvent_model") and last.get("route") and last["solvent_model"] != expected["solvent_model"]:
            require("expected_solvent_model", "Solvation model disagrees with plan")
        if last["electronic_energy"] is None:
            require("missing_energy", "No final energy")
        if expected["multiplicity"] > 1 and last["s2"] is None:
            require("missing_spin", "Open-shell spin evidence missing")
        if expected["opt"] and not any(s["optimized"] for s in steps):
            require("missing_optimization", "Optimization convergence not confirmed")
        if expected["freq"] and not any(s["frequencies_cm1"] for s in steps):
            require("missing_frequency", "Frequency evidence missing")
        if expected["td"]:
            if last["nstates"] and last["nstates"] != expected["nstates"]:
                require("state_target", "Log and plan disagree on requested state count")
            check_states(last, expected["nstates"], require)
        if expected.get("stable") and not last["stable"]:
            require("missing_stability", "Stability not confirmed")
        last["overall_status"] = severity(f for f in findings if f["step"] == len(steps))

    status = severity(findings)
    result = dict(steps[-1])
    modes = [v for s in steps for v in s["imaginary_frequencies_cm1"]]
    result.update(
        overall_status=status, steps=steps,
        physics_gate=dict(status=status, findings=findings, allow_next=status == "PASS"),
        imaginary_frequencies_cm1=modes, imaginary_count=len(modes),
        warnings=[w for s in steps for w in s["warnings"]],
        error_code=next((s["error_code"] for s in steps if s["error_code"]), None),
    )
    if status == "FAIL":
        result["status"] = next((s["status"] for s in steps if s["status"] == "error"),
                                "incomplete" if any(s["status"] == "incomplete" for s in steps) else "failed")
    return result


def severity(findings):
    levels = {f["severity"] for f in findings}
    return "FAIL" if "FAIL" in levels else "WARN" if levels else "PASS"


def check_states(row, count, flag):
    ids = [s["state"] for s in row["excited_states"]]
    if not ids or (count is not None and (len(ids) != count or any(
            state != i for i, state in enumerate(ids, 1)))):
        flag("state_coverage", f"Expected {count or 'nonempty'} excited states, found {ids}")
