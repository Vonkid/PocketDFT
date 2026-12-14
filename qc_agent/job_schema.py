"""Single versioned contract for generated recipes, repair patches and local data."""
from __future__ import annotations

import re
from typing import Annotated, Literal
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, model_validator

from .profile import memory_ok
from .gaussian import options, route_terms, time_seconds

Positive = Annotated[int, Field(gt=0)]
Name = Annotated[str, Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_+*-]*$', max_length=96)]
Basis = Annotated[str, Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_+*(),.\-]*$', max_length=96)]
def normalize_keyword(value):
    """Only horizontal whitespace after an internal comma is formatting."""
    if not isinstance(value,str) or len(value)>320:
        return value
    depth=0
    cleaned=[]
    for c in value:
        if depth>0 and c in ' \t' and cleaned and cleaned[-1]==',':
            continue
        depth+=(c=='(')-(c==')')
        cleaned.append(c)
    return ''.join(cleaned)


Memory = Annotated[int|float,Field(gt=0,multiple_of=1/1024)]
Keyword = Annotated[str, Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9/.,*+=()_\-]*$', max_length=320), BeforeValidator(normalize_keyword)]
Walltime = Annotated[str, Field(pattern=r'^(?:[0-9]+-)?[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]$')]
Diagnosis = Annotated[str, Field(pattern=r'^(l[0-9]{1,5}|oom|timeout|imaginary_frequency|file_io|disk_full|scf_failure|missing_checkpoint|other)$')]


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


def check_tokens(values):
    for value in values:
        d=0
        for c in value:
            d += (c=='(') - (c==')')
            if d<0:
                raise ValueError('Unmatched parentheses')
        if d or '--link1--' in value.lower() or len(route_terms(value))!=1:
            raise ValueError('Expected a single balanced keyword')
        if '/' in value and not value.lower().startswith('iop('):
            raise ValueError('Methods and bases are separate fields')
        if value.lower().startswith(('external=', 'include=', 'shell=')):
            raise ValueError('External commands are not keywords')


class Resources(Strict):
    cpus: Positive
    gaussian_mem_gb: Memory
    slurm_mem_gb: Memory
    slurm_time: Walltime

    @model_validator(mode='after')
    def limits(self):
        if not memory_ok(self.gaussian_mem_gb, self.slurm_mem_gb):
            raise ValueError('Gaussian memory must leave 2 GB free and use at most 88 percent of Slurm memory')
        if not time_seconds(self.slurm_time):
            raise ValueError('Expected positive walltime')
        return self


class Step(Strict):
    job_type: Literal['sp','td','tda','opt','freq','opt_freq','stable','force','irc','guess']
    method: Name
    basis: Basis
    solvent_model: Name | None
    solvent: Name | None
    solvent_options: list[Keyword] = Field(default_factory=list)
    extra_keywords: list[Keyword]
    chk_mode: Literal['new','previous','checkpoint','guess_checkpoint','check']

    @model_validator(mode='after')
    def terms(self):
        if (self.solvent is None)!=(self.solvent_model is None) or (self.solvent is None and self.solvent_options):
            raise ValueError('Specify both solvent fields or neither')
        check_tokens([self.basis,*self.extra_keywords,*self.solvent_options])
        if any(',' in x or x.lower().startswith('solvent=') for x in self.solvent_options):
            raise ValueError('Unexpected solvent option')
        kept=[]
        for term in self.extra_keywords:
            if options(term.lower())[0]!='scrf':
                kept.append(term)
                continue
            m=re.fullmatch(r'scrf=?\(([^()]+)\)',term,re.I)
            expected=[self.solvent_model, f'solvent={self.solvent}', *self.solvent_options]
            if not (self.solvent_model and m and
                    sorted(m[1].lower().split(','))==sorted(t.lower() for t in expected)):
                raise ValueError(f"Conflicting SCRF: {term} disagrees with structured solvent model, solvent or options")
        self.extra_keywords=kept
        terms=[options(x.lower())[0] for x in kept]
        if set(terms)&{'geom','scrf'} or len(set(terms))!=len(terms):
            raise ValueError('Duplicate or compiler-owned keywords')
        if any('read' in options(x.lower())[1] for x in self.extra_keywords if options(x.lower())[0]=='guess'):
            raise ValueError('Guess=Read belongs to chk_mode')
        ops=set(terms)&{'sp','opt','freq','stable','force','irc'}
        allowed={'opt','freq'} if self.job_type=='opt_freq' else {self.job_type}
        if ops-allowed or len((set(terms)|{self.job_type})&{'tda','td'})>1:
            raise ValueError('Conflicting job type and route operation')
        if self.job_type=='sp' and set(terms)&{'tda','td'}:
            raise ValueError('Specify the excited-state type')
        return self


class BuildJob(Strict):
    action: Literal['build_job']
    charge: int | None
    multiplicity: Positive | None
    steps: list[Step] = Field(min_length=1)
    slurm: Resources
    formchk: bool

    @model_validator(mode='after')
    def chain(self):
        mode=self.steps[0].chk_mode
        if mode=='previous' or any(step.chk_mode!='previous' for step in self.steps[1:]):
            raise ValueError('Only later steps inherit the preceding checkpoint')
        if (self.charge is None)!=(self.multiplicity is None) or (self.charge is None and mode!='checkpoint'):
            raise ValueError('Explicit geometry requires charge and multiplicity')
        return self


class Patch(Strict):
    step: Positive
    add_route_keywords: list[Keyword]
    remove_route_keywords: list[Keyword]
    use_last_geom_or_chk: Literal['original','checkpoint','last_geometry']
    slurm_mem_gb: Memory | None = None
    slurm_time: Walltime | None = None
    gaussian_mem_gb: Memory | None = None
    cpus: Positive | None = None
    formchk: bool | None = None
    restore_multiplicity: Positive | None = None
    remove_gen_comment: Literal[True] | None = None

    @model_validator(mode='after')
    def edits(self):
        check_tokens(self.add_route_keywords + self.remove_route_keywords)
        if any(getattr(self,k) is None for k in self.model_fields_set):
            raise ValueError('Omit unchanged resources')
        if self.slurm_time and not time_seconds(self.slurm_time):
            raise ValueError('Expected positive walltime')
        if self.gaussian_mem_gb and self.slurm_mem_gb and not memory_ok(self.gaussian_mem_gb, self.slurm_mem_gb):
            raise ValueError('Unsafe memory ratio')
        if not (self.restore_multiplicity or self.remove_gen_comment or self.add_route_keywords or self.remove_route_keywords or self.use_last_geom_or_chk!='original'
                or self.model_fields_set & {'slurm_time','slurm_mem_gb','gaussian_mem_gb','cpus','formchk'}):
            raise ValueError('Empty patch')
        return self


class RepairJob(Strict):
    action: Literal['repair_job']
    diagnosis: Diagnosis
    patch: Patch

    @model_validator(mode='after')
    def standalone(self):
        p=self.patch
        if p.restore_multiplicity and (self.diagnosis!='l301' or p.add_route_keywords or p.remove_route_keywords or
                p.use_last_geom_or_chk!='original' or len(p.model_fields_set)!=5):
            raise ValueError('Use an isolated spin correction with explicit target')
        if p.remove_gen_comment and (self.diagnosis not in {'l301','file_io'} or p.add_route_keywords
                or p.remove_route_keywords or p.use_last_geom_or_chk!='original' or
                len(p.model_fields_set)!=5):
            raise ValueError('Only a standalone Gen header correction is supported')
        return self


JOB = TypeAdapter(Annotated[BuildJob|RepairJob,Field(discriminator='action')])


def validate_job(obj: dict) -> dict:
    # Canonical JSON spelling fits the unchanged job-v1 method token grammar.
    if isinstance(obj, dict) and isinstance(obj.get("steps"),list):
        obj = {**obj, "steps": [
            {**step,"method":"CCSD-T"} if isinstance(step,dict) and str(step.get("method","")).lower()=="ccsd(t)"
            else step for step in obj["steps"]]}
    return JOB.validate_python(obj).model_dump(exclude_unset=True)


def job_schema():
    return {'$schema':'https://json-schema.org/draft/2020-12/schema','title':'QC workflow decision v1',**JOB.json_schema()}
