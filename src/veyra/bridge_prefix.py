"""Project verifier-proven facts for supported benign omission task ABIs."""

import re
from dataclasses import dataclass

from .bridge_contract import Answer, Claim, PathClaims, Task, Value
from .objdump_program import _trace_program, trace_contract_prefix, trace_function_prefix

STAGE_SYMBOLS = {'first': 'stage_first', 'middle': 'stage_middle', 'final': 'stage_final'}
STUB_SYMBOLS = {'open_result': 'stub_open', 'take_result': 'stub_take', 'close_result': 'stub_close'}
_STUB_ARGUMENTS = {
    'open_key': ('stub_open', 'ecx'), 'take_handle': ('stub_take', 'ecx'),
    'take_count': ('stub_take', 'edx'), 'close_handle': ('stub_close', 'ecx'),
}
_STUB_ABI = (
    'The three stub functions are pure local stand-ins. stub_open receives the key; '
    'stub_take receives the opened handle and count; stub_close receives the same handle.'
)
_STUB_LAYOUT = ('Windows x64 ABI. Signed input enters ECX, the output pointer enters RDX, '
                'and the signed return is EAX. ' + _STUB_ABI)
_LEDGER_WORDS = 6  # The bundled, write-only ledger passed in RDX.
API_STUB_LAYOUT = (
    'Windows x64 ABI. ECX is the signed input; EAX is the signed return. RDX points to a '
    'write-only observation buffer of eight DWORDs for this controlled local wrapper.'
)
LEDGER_CONTINUATION_CONTRACT = (
    'The withheld local stub returns normally, follows the Windows x64 calling convention, '
    'and does not modify caller memory. Its return value, volatile registers and flags are unknown.'
)


@dataclass(frozen=True)
class GapAnchor:
    gap: str
    citation: str
    result_depends_on_return: bool = False


@dataclass(frozen=True)
class ContractProof:
    answer: Answer
    anchors: dict[int, GapAnchor]
    call_prefixes: dict[int, Claim] | None = None


def _ledger(task: Task) -> bool:
    return any(item.id == 'layout' and item.kind == 'card' and item.text.startswith(_STUB_LAYOUT)
               for item in task.evidence)


def _ledger_words(task: Task) -> int:
    if _ledger(task):
        return _LEDGER_WORDS
    return 8 if any(e.id == 'layout' and e.kind == 'card' and e.text == API_STUB_LAYOUT
                    for e in task.evidence) else 0


def _citations(task: Task, visible: set[str], names: list[str]) -> list[str]:
    cites = []
    for name in dict.fromkeys(names):
        key = f'fn.{name}'
        excerpts = [item.id for item in task.evidence if item.id in visible
                    and item.kind == 'static' and item.text in task.disassembly
                    and (item.id == key or item.id.startswith(key + '.')
                         and item.id[len(key) + 1:].isdigit())]
        if key not in excerpts:
            return []
        cites.extend(excerpts)
    return cites if len(cites) <= 12 else []


def _claims(task: Task, trace: dict, visible: set[str], *, ledger: bool) -> list[Claim]:
    calls, returned = {}, {}
    functions = [task.entry or 'entry']
    route = functions.copy()
    entry_branch_after_take = False
    for event in trace['events']:
        name = event.get('function')
        if event['kind'] == 'call':
            if not name or name in calls or (ledger and name not in STUB_SYMBOLS.values()):
                return []  # A singular slot does not identify which invocation to project.
            calls[name] = (event, functions.copy(), entry_branch_after_take)
            if not event.get('opaque'):
                functions.append(name)
        elif event['kind'] == 'return' and name in calls and event['eax'] is not None:
            returned[name] = (event['eax'], functions.copy())
        elif event['kind'] == 'branch' and event.get('in_entry'):
            entry_branch_after_take |= 'stub_take' in returned
            source = returned.get(event.get('flag_return_source'))
            route.extend(source[1] if source else functions)

    result: list[Claim] = []

    def claim(slot: str, value: Value, dependencies: list[str]) -> None:
        cites = _citations(task, visible, dependencies)
        if cites:
            result.append(Claim(slot=slot, mode='inferred', value=value, citations=cites))

    ended = trace['completed']
    for slot in task.slots:
        if slot.kind == 'helper_return':
            symbol = (STUB_SYMBOLS if ledger else STAGE_SYMBOLS).get(slot.id)
            if symbol in returned:
                claim(slot.id, *returned[symbol])
            elif ledger and ended and symbol and symbol not in calls:
                claim(slot.id, 'not-called', functions)
        elif ledger and slot.kind == 'api' and slot.id in _STUB_ARGUMENTS:
            symbol, register = _STUB_ARGUMENTS[slot.id]
            if symbol in calls:
                event, deps, branch_after_take = calls[symbol]
                if register in event:
                    # The saved open return supplies this argument; the take return has
                    # neither changed the copied value nor controlled the route to this call.
                    if (symbol == 'stub_close' and not branch_after_take
                            and event.get(f'{register}_return_source') == 'stub_open'):
                        deps = returned['stub_open'][1]
                    claim(slot.id, event[register], deps)
            elif ended:
                claim(slot.id, 'not-called', functions)
        elif ledger and ended and slot.kind == 'api' and slot.id == 'calls':
            claim(slot.id, list(calls), route)
        elif trace['result'] is not None and slot.kind == 'outcome' and slot.id == 'result':
            claim(slot.id, trace['result'], functions)
    return result


def objdump_listing(disassembly: str, entry: str | None) -> str:
    """Translate compact bridge addresses and the chosen header for the workbench."""
    listing = re.sub(r'(?<![\w@])@(?=[0-9a-fA-F]{1,16}(?:[ :]|$))', '', disassembly,
                     flags=re.MULTILINE)
    if entry and entry != 'entry':
        listing = re.sub(rf'(?m)^([0-9a-fA-F]+ )<{re.escape(entry)}>:$', r'\1<entry>:', listing)
    return listing


def _stage_result_opaque(task: Task) -> str | None:
    """Select a single absent stage only under the declared local ABI contract."""
    if (task.architecture != 'x86-64' or task.track != 'cross-function'
            or not task.entry or not task.disassembly or len(task.withheld) != 1):
        return None
    (gap, contract), = task.withheld.items()
    head, _, symbol = gap.partition('.')
    if (head != 'body' or symbol not in STAGE_SYMBOLS.values() or contract !=
            'The helper body is not supplied. It returns normally and does not modify caller memory.'
            or not any(s.id == 'result' and s.kind == 'outcome' for s in task.slots)
            or f'<{symbol}>: [function body withheld]' not in task.disassembly.splitlines()):
        return None
    return symbol


def verifier_prefix(task: Task, visible: set[str]) -> Answer | None:
    """Use only task evidence. Never certify unknowns or speculate past a replay stop."""
    if not task.withheld or task.track != 'cross-function' or task.architecture != 'x86-64':
        return None
    if not task.disassembly or not task.entry:
        return None
    words = _ledger_words(task)
    ledger = words != 0
    if not ledger and not any(slot.kind == 'helper_return' and slot.id in STAGE_SYMBOLS
                              for slot in task.slots):
        return None
    listing = objdump_listing(task.disassembly, task.entry)
    opaque = None if ledger else _stage_result_opaque(task)
    try:
        if opaque is None:
            traces = trace_function_prefix(listing, task.inputs,
                                           output_words=words)
        else:
            traces = trace_contract_prefix(listing, task.inputs, output_words=0, opaque=opaque)
    except ValueError:
        return None
    paths = [PathClaims(input=trace['input'], claims=_claims(task, trace, visible, ledger=ledger))
             for trace in traces]
    return Answer(paths=paths) if any(path.claims for path in paths) else None


def verifier_contract(task: Task, visible: set[str], *,
                      include_call_prefix: bool = False) -> ContractProof | None:
    """Scope continuation to an explicitly listed controlled wrapper ABI."""
    words = _ledger_words(task)
    if (task.track != 'cross-function' or task.architecture != 'x86-64' or not words
            or not task.disassembly or not task.entry or len(task.withheld) != 1):
        return None
    gap, = task.withheld
    stem, _, symbol = gap.partition('.')
    if (stem != 'body' or symbol not in STUB_SYMBOLS.values()
            or words != _LEDGER_WORDS and task.withheld[gap] != LEDGER_CONTINUATION_CONTRACT
            or f'<{symbol}>: [function body withheld]' not in task.disassembly.splitlines()):
        return None
    try:
        traces = trace_contract_prefix(objdump_listing(task.disassembly, task.entry), task.inputs,
                                       output_words=words, opaque=symbol)
    except ValueError:
        return None
    paths = [PathClaims(input=t['input'], claims=_claims(task, t, visible, ledger=True))
             for t in traces]
    anchors = {}
    prefixes = {} if include_call_prefix else None
    for trace in traces:
        sites = [event['address'] for event in trace['events'] if event.get('opaque')]
        if len(sites) != 1:
            continue
        callsite = re.compile(rf'(?m)^\s*{sites[0]}:\s+call\b')
        ids = [e.id for e in task.evidence if e.id in visible and e.kind in ('static', 'instruction')
               and e.text in task.disassembly and callsite.search(e.text)]
        if len(ids) != 1:
            continue
        anchors[trace['input']] = GapAnchor(gap, ids[0])
        if prefixes is not None:
            called, dependencies = [], [task.entry]
            for event in trace['events']:
                if event['kind'] != 'call':
                    continue
                name = event.get('function')
                if name not in STUB_SYMBOLS.values():
                    break
                called.append(name)
                if event.get('opaque'):
                    cites = _citations(task, visible, dependencies)
                    if ids[0] in cites:
                        prefixes[trace['input']] = Claim(
                            slot='calls_prefix', mode='inferred', value=called, citations=cites,
                        )
                    break  # Later replay events cannot be part of the prefix through this call.
                dependencies.append(name)
    if not any(p.claims for p in paths):
        return None
    return ContractProof(Answer(paths=paths), anchors, prefixes)


def verifier_close_source(task: Task, visible: set[str]) -> Claim | None:
    """Certify the saved-return copy on the ledger's bounded route to stub_close."""
    if not task.entry or not task.disassembly or not _ledger(task):
        return None
    try:
        program = _trace_program(objdump_listing(task.disassembly, task.entry))
    except ValueError:
        return None
    entry = program.blocks[program.entry]
    calls = [(i, insn) for i, insn in enumerate(entry.code) if insn.op == 'call']
    if len(calls) != 3 or any(
        len(insn.args) != 1 or not insn.args[0].endswith(f' <{name}>')
        for (_, insn), name in zip(calls, STUB_SYMBOLS.values(), strict=True)
    ):
        return None
    (opened, _), (taken, take), (closed, _) = calls
    save = [i for i in range(opened + 1, taken)
            if entry.code[i].op == 'mov' and entry.code[i].args == ['edi', 'eax']]
    load = [i for i in range(taken + 1, closed)
            if entry.code[i].op == 'mov' and entry.code[i].args == ['ecx', 'edi']]
    if len(save) != 1 or len(load) != 1:
        return None
    saved, = save
    loaded, = load
    writes = {'mov', 'lea', 'sar', 'and', 'sub'}
    for i, insn in enumerate(entry.code):
        if insn.op.startswith('j'):
            # A jump may leave the straight-line prefix, but cannot enter or reenter it.
            match = (re.fullmatch(r'([0-9a-f]+)(?: <[^<>]+>)?', insn.args[0])
                     if len(insn.args) == 1 else None)
            if not match or entry.indices.get(f'@{int(match[1], 16):x}', -1) <= closed:
                return None
        elif i < closed and insn.op in writes:
            if len(insn.args) != 2:
                return None
            protected = (('rax', 'eax', 'ax', 'al', 'ah') if opened < i < saved else
                         ('rdi', 'edi', 'di', 'dil') if saved < i < loaded else
                         ('rcx', 'ecx', 'cx', 'cl', 'ch') if loaded < i else ())
            if insn.args[0] in protected:
                return None
        elif (i < closed and insn.op not in {'push', 'test', 'nop', 'call'}
              or i > closed and insn.op not in {'add', 'cmovs', 'mov', 'test', 'pop', 'ret', 'nop'}):
            return None

    target = take.args[0].split(' ', 1)[0]
    if not re.fullmatch('[0-9a-f]+', target):
        return None
    address = f'@{int(target, 16):x}'
    callee = program.blocks.get(address)
    if callee is None or program.names.get(address) != 'stub_take':
        return None
    # Validate the visible intervening callee instead of assuming it honors RDI.
    callee_ops = writes | {'cmp', 'test', 'imul', 'cmovae', 'ret', 'nop'}
    for insn in callee.code:
        if insn.op not in callee_ops:
            return None
        if insn.args and insn.args[0] in ('rdi', 'edi', 'di', 'dil'):
            return None
    citations = _citations(task, visible, [task.entry, 'stub_take'])
    if not citations:
        return None
    return Claim(slot='close_handle_source', mode='inferred', value='stub_open', citations=citations)


def _constant_return_replays(
    task: Task, symbol: str, values: tuple[int, ...], *, output_words: int = 0,
) -> dict[int, list[dict]] | None:
    """Interpret pure, normally returning bodies admitted by a local missing-helper contract."""
    listing = task.disassembly or ''
    marker = f'<{symbol}>: [function body withheld]'
    sites = re.findall(rf'\bcall @([0-9a-f]+) <{re.escape(symbol)}>$', listing, re.MULTILINE)
    if listing.count(marker) != 1 or len(sites) != 1:
        return None
    address = int(sites[0], 16)
    replays = {}
    for returned in values:
        body = (f'@{address:x} <{symbol}>:\n@{address:x}: mov eax,0x{returned & 0xffffffff:x}\n'
                f'@{address + 5:x}: ret')
        replay = objdump_listing(listing.replace(marker, body), task.entry)
        try:
            replays[returned] = trace_function_prefix(replay, task.inputs, output_words=output_words)
        except ValueError:
            return None
    return replays


def result_ambiguity_witnesses(
    task: Task, visible: set[str],
) -> dict[int, tuple[GapAnchor, dict[int, int]]]:
    """Prove a nonunique result only where two admitted replays finish differently."""
    symbol = _stage_result_opaque(task)
    if symbol is None:
        return {}
    gap, = task.withheld
    replays = _constant_return_replays(task, symbol, (-43, 19))
    if replays is None:
        return {}
    listing = set(task.disassembly.splitlines())
    proofs = {}
    for a, b in zip(*replays.values(), strict=True):
        if not (a['completed'] and b['completed']) or a['result'] == b['result']:
            continue
        sites = [[e['address'] for e in t['events']
                  if e['kind'] == 'call' and e['function'] == symbol] for t in (a, b)]
        if len(sites[0]) != 1 or sites[0] != sites[1]:
            continue
        site, = sites[0]
        ids = [e.id for e in task.evidence if e.id in visible and e.kind == 'instruction'
               and e.address == site and re.fullmatch(rf'call @[0-9a-f]+ <{re.escape(symbol)}>', e.text)
               and f'{site}: {e.text}' in listing]
        if len(ids) == 1:
            proofs[a['input']] = (
                GapAnchor(gap, ids[0], result_depends_on_return=True),
                dict(zip(replays, (a['result'], b['result']), strict=True)),
            )
    return proofs


def close_call_witnesses(
    task: Task, *, required_origin: str | None = None,
) -> dict[int, dict[int, int | None]] | None:
    """Witness reachability and handle ambiguity, optionally checking the tracked producer."""
    if task.withheld.keys() != {'body.stub_open'}:
        return None
    replays = _constant_return_replays(task, 'stub_open', (-1, 1, 2), output_words=_LEDGER_WORDS)
    if replays is None:
        return None
    witnesses: dict[int, dict[int, int | None]] = {number: {} for number in task.inputs}
    for returned, traces in replays.items():
        for trace in traces:
            calls = [e for e in trace['events']
                     if e['kind'] == 'call' and e.get('function') == 'stub_close']
            if not trace['completed'] or len(calls) > 1 or calls and 'ecx' not in calls[0]:
                return None
            if calls and required_origin and calls[0].get('ecx_return_source') != required_origin:
                return None
            witnesses[trace['input']][returned] = calls[0]['ecx'] if calls else None
    for alternatives in witnesses.values():
        handles = set(alternatives.values())
        if None not in handles or len(handles - {None}) < 2:
            return None
    return witnesses
