"""Conservative ORCA 6 evidence reader for individual controller steps."""
import re

from .results import NUM, blank, energy, finish, num
from .physics import summarize


def parse_orca(path, expected):
    row = blank()
    # The launcher supplies a single, compiled input. Reject concatenated outputs.
    terminal = False
    with path.open(errors="replace") as stream:
        for line in stream:
            if terminal and line.strip() and "TOTAL RUN TIME" not in line.upper():
                row.update(status="error", error_code="unexpected_output")
            if "ORCA TERMINATED NORMALLY" in line:
                terminal = True
                if not row["error_code"]:
                    row["status"] = "normal"
            if re.search(r"error termination|SCF NOT CONVERGED|optimization did not converge|aborting the run", line, re.I):
                row.update(status="error", error_code="orca_failure")
            if "THE OPTIMIZATION HAS CONVERGED" in line:
                row["optimized"] = True
            if m := re.search(r"Total Charge\s+(?:Charge\s*)?\.{2,}\s*(-?\d+)", line, re.I):
                row["charge"] = int(m[1])
            if m := re.search(r"Multiplicity\s+(?:Mult\s*)?\.{2,}\s*(\d+)", line, re.I):
                row["multiplicity"] = int(m[1])
            if m := re.search(rf"FINAL SINGLE POINT ENERGY\s+({NUM})", line):
                row.update(energy_type="FINAL SINGLE POINT ENERGY", electronic_energy=energy(num(m[1])))
            if m := re.search(rf"Expectation value of <S\*\*2>\s*[:. ]+\s*({NUM})", line, re.I):
                row["s2"] = num(m[1])
            if m := re.match(rf"\s*\d+:\s+({NUM})\s+cm\*\*-1", line):
                row["frequencies_cm1"].append(num(m[1]))
            if m := re.search(rf"STATE\s+(\d+):.*?\s({NUM})\s+eV\b", line):
                if int(m[1]) == 1:
                    row["excited_states"].clear()
                row["excited_states"].append(dict(state=int(m[1]), energy_eV=num(m[2]), transitions=[]))
            if m := re.search(r"\bSolvent\s*(?:\.{2,}|:|=)\s*([\w-]+)", line, re.I):
                row["solvent"] = m[1].lower()
            if re.search(r"wavefunction is unstable|wavefunction instability", line, re.I):
                row["unstable"] = True
    row["solvent"] = row["solvent"] or "gas"
    return summarize([finish(row, {})], expected=expected)
