"""Extract explicit resource constraints from the user request only.

Memory uses the same binary units as gaussian.memory_gib. Do not infer a
scheduler allocation from an unlabelled number, a basis name or a log.
"""
import re
from decimal import Decimal

_GAUSS = r'(?:%mem(?![a-z])|gaussian(?![a-z])|高斯)'
_BATCH = r'(?:--mem(?![a-z-])|slurm(?![a-z])|pbs(?![a-z])|total(?=\s+(?:ram|memory))|总(?=内存)|scheduler(?![a-z])|调度器?|队列)'
_ENGINE = rf'(?P<engine>{_GAUSS}|{_BATCH})'
_MEM = r'(?:memory|ram|allocation|%mem|内存|申请内存|分配内存)'
_SEP = r'\s*(?:(?:set\s+to|of|at|is|to|用|设为|设置为|为|改为|改到|调到|调至|增至|增加到|申请|分配|给|使用|需|需要|[:：=])\s*)?'
_SIZE = r'(?<![.\d+\-])(?P<n>\d+(?:\.\d+)?)\s*(?P<u>[gm](?:i?b)?)(?![a-z\d])'
_MEM_FWD = re.compile(rf'(?<![a-z]){_ENGINE}\s*(?:的?\s*{_MEM})?{_SEP}{_SIZE}',re.I)
_MEM_REV = re.compile(rf'{_SIZE}\s*(?:(?:of|for|per|给|用于)\s*)?(?:each\s+)?{_ENGINE}(?:\s*{_MEM})?',re.I)
_CPU = r'(?:个?\s*(?:CPU\s*)?(?:核心|核)|(?:cpu\s+)?cores?\b|cpus?\b)'
_CLOCK = re.compile(r'(?<![\d:\-])(?:(\d+)-)?(\d{1,3}):(\d\d):(\d\d)(?![\d:])')
_DURATION = re.compile(r'(?<![\d.\-])(\d+(?:\.\d+)?)\s*(小时|小時|分钟|分鐘|天|秒|days?|d|hours?|hrs?|h|minutes?|mins?|min|seconds?|secs?|s)(?![a-z])',re.I)


def _size(match):
    n=Decimal(match['n'])
    mb=n*(1024 if match['u'].lower().startswith('g') else 1)
    if mb<=0 or mb!=int(mb):
        raise ValueError('Memory must be a positive whole number of MB')
    return int(mb)//1024 if int(mb)%1024==0 else int(mb)/1024


def _memory(text):
    result={'slurm':set(),'gaussian':set()}
    # Assign from left to right. A label belongs to one quantity only,
    # even with no punctuation ("16G Gaussian 20G Slurm" or vice versa).
    matches=sorted([*_MEM_FWD.finditer(text), *_MEM_REV.finditer(text)],key=lambda m:m.start())
    end=0
    last=None
    for m in matches:
        engine='gaussian' if re.fullmatch(_GAUSS,m['engine'],re.I) else 'slurm'
        if m.start()<end:
            if (m.start('n')==last.start('n') and engine!=previous_engine
                    and not _MEM_FWD.match(text,m.start('engine'))):
                raise ValueError('Ambiguous Gaussian/Slurm memory assignment')
            continue
        result[engine].add(_size(m))
        last,previous_engine,end=m,engine,m.end()
    return result


def amounts(text,engine):
    return _memory(text)[engine.lower()]


def _times(text):
    values=set()
    for m in _CLOCK.finditer(text):
        d,h,minute,sec=(int(x or 0) for x in m.groups())
        if minute>59 or sec>59 or (m[1] and h>23):
            raise ValueError('Invalid walltime')
        values.add((d*24+h)*3600+minute*60+sec)
    end=None
    for m in _DURATION.finditer(text):
        unit=m[2].lower()
        # Single letters also occur in Gaussian basis keywords (5D, 6D).
        if unit in ('d','s') and not re.search(r'(?:wall.?time|time limit|--time|时限|时间)\s*[:=为]?\s*$',text[:m.start()],re.I):
            continue
        factor=86400 if unit[0] in 'd天' else 3600 if unit[0] in 'h小' else 60 if unit[0] in 'm分' else 1
        delta=Decimal(m[1])*factor
        if delta!=int(delta):
            raise ValueError('Walltime must be a whole number of seconds')
        if end is not None and not text[end:m.start()].strip() and factor<prev_factor:
            values.discard(current)
            current+=int(delta)
        else:
            current=int(delta)
        values.add(current)
        prev_factor,end=factor,m.end()
    return values


def explicit_resources(text, *, allow_stage_memory=False):
    mem=_memory(text)
    # The archived free-form draft interface allows per-stage %mem assignments.
    # Structured jobs instead require one consistent allocation across stages.
    if allow_stage_memory and len(mem['gaussian'])>1 and re.search(r'for step|第.+步', text, re.I):
        mem['gaussian'].clear()
    numbered=list(re.finditer(rf'(?<![\d.\-])(\d+)\s*{_CPU}',text,re.I))
    cpus={int(m[1]) for m in numbered}
    prefix=rf'(?:--cpus-per-task|%nprocshared|核数|核心数|(?<![a-z0-9])(?:cpu\s+)?cores?\b|(?<![a-z0-9])cpus?\b){_SEP}(\d+)(?![.:\d]|\s*[gm](?:i?b)?\b)'
    for m in re.finditer(prefix,text,re.I):
        if not any(n.start()<=m.start()<n.end() for n in numbered):
            cpus.add(int(m[1]))
    if re.search(r'--mem-per-cpu\b',text,re.I):
        raise ValueError('Specify total Slurm memory instead of per-CPU memory')
    sets=dict(cpus=cpus,gaussian_mem_gb=mem['gaussian'],slurm_mem_gb=mem['slurm'],slurm_time=_times(text))
    result={}
    for field,values in sets.items():
        if not values:continue
        if len(values)!=1:
            raise ValueError(f'Conflicting explicit values for {field}: {sorted(values)}')
        value=next(iter(values))
        if value<=0:
            raise ValueError(f'Expected positive {field}')
        if field=='slurm_time':
            h,r=divmod(value,3600)
            prefix=f'{h//24}-' if h>=1000 else ''
            value=f'{prefix}{h%24 if prefix else h:02d}:{r//60:02d}:{r%60:02d}'
        result[field]=value
    return result


def memory_literal(gb, *, scheduler=False):
    mb=gb*1024
    if mb!=int(mb) or mb<=0:
        raise ValueError('Memory must be a positive whole number of MB')
    return (f'{int(mb)//1024}G' if int(mb)%1024==0 else f'{int(mb)}M')+('' if scheduler else 'B')
