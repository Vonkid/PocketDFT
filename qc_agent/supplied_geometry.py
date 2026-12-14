"""Read one user-supplied Cartesian structure in Angstrom without guessing bonds or spin."""
from collections import Counter
import math

from rdkit import Chem

def xyz_atoms(text):
    lines=text.strip().splitlines()
    if len(lines)<3 or not lines[0].strip().isdigit() or int(lines[0])!=len(lines)-2:
        raise ValueError("Expected one XYZ atom count, one comment and the matching Cartesian rows")
    table=Chem.GetPeriodicTable()
    elements={table.GetElementSymbol(i) for i in range(1,119)}
    atoms=[]
    for line in lines[2:]:
        fields=line.split()
        if len(fields)!=4 or fields[0].title() not in elements:
            raise ValueError("Invalid XYZ element or coordinate columns")
        coords=tuple(map(float,fields[1:]))
        if not all(math.isfinite(v) for v in coords):
            raise ValueError("XYZ coordinates must be finite")
        atoms.append((fields[0].title(),*coords))
    return atoms

def describe_xyz(text):
    atoms=xyz_atoms(text)
    count=Counter(a[0] for a in atoms)
    formula=" ".join(f"{k}:{v}" for k,v in sorted(count.items()))
    return (f"The user supplies a Cartesian XYZ file in Angstrom ({len(atoms)} atoms; {formula}). "
            "For the explicit geometry use @CARTESIAN@. The host inserts those coordinates unchanged.")

def validate_spin(atoms,charge,multiplicity):
    electrons=sum(Chem.GetPeriodicTable().GetAtomicNumber(a[0]) for a in atoms)-charge
    if multiplicity<1 or electrons<multiplicity-1 or (electrons-multiplicity+1)%2:
        raise ValueError("XYZ electron count disagrees with the specified charge and spin")
