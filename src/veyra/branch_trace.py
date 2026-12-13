"""Instruction targets for the bundled, bounded integer transforms only."""

from pydantic import Field

from .behaviour_bench import _Id, _Outcome, _Row
from .branch_bench import _compact

TRACE_INSTRUCTIONS = (
    'Trace transform_input for each ECX input. Return JSON with id and predictions; each '
    'prediction has input and steps. Emit [instruction address, signed value] for each executed '
    'instruction, in order. Use the destination register after the instruction at its written '
    'width (EAX/ECX/EDX/R8D/R9D or their 64-bit forms). Include conditional moves even when '
    'unchanged. CDQ gives EDX. Use null for other instructions and signed EAX at RET. '
    'Do not include skipped instructions or use tools.'
)
CHAIN_INSTRUCTIONS = (
    'Use only this Intel disassembly. Follow each input from process_input (ECX) through '
    'transform_input and should_report and back to the caller. Return JSON with id and '
    'predictions. For each input give input, helper_return (signed EAX), operand (signed CMP '
    'register), taken (conditional jump boolean), report_return (should_report EAX), and '
    'outcome (write or no_write). Do not use tools.'
)
_LIMIT = 64
_REGISTERS = ('rax', 'rcx', 'rdx', 'r8', 'r9')
_LOW = ('eax', 'ecx', 'edx', 'r8d', 'r9d')
_WRITES = {'mov', 'movzx', 'movsxd', 'add', 'sub', 'sar', 'shr', 'shl', 'imul', 'lea',
           'and', 'or', 'xor', 'neg', 'not'}


class _Trace(_Row):
    input: int
    steps: list[tuple[str, int | None]] = Field(min_length=1, max_length=_LIMIT)


class TraceAnswer(_Row):
    id: _Id
    predictions: list[_Trace] = Field(min_length=2, max_length=2)


class _Chain(_Row):
    input: int
    helper_return: int
    operand: int
    taken: bool
    report_return: int
    outcome: _Outcome


class ChainAnswer(_Row):
    id: _Id
    predictions: list[_Chain] = Field(min_length=2, max_length=2)


def trace_probe(helper: list[str]) -> tuple[str, ...]:
    """Step to a known RET, never through it. Log only transient local register snapshots."""
    base = int(helper[0].split()[0], 16)
    stops = [int(line.split(':')[0], 16) - base for line in helper[1:]
             if line.split()[1] == 'ret']
    if not stops:
        raise ValueError('The bundled helper must have a return instruction.')
    before_return = ' && '.join(f'$off != {offset}' for offset in stops)
    return (
        'set $entry_addr = (char *)&transform_input', 'tbreak *$entry_addr', 'continue',
        'set $off = (int)((char *)$pc - $entry_addr)', 'set $nstep = 0',
        f'while $nstep < {_LIMIT - 1} && {before_return}', 'si',
        ('printf "VEYRA_STEP %d %lld %lld %lld %lld %lld\\n", $off, '
         '(long long)$rax, (long long)$rcx, (long long)$rdx, (long long)$r8, (long long)$r9'),
        'set $off = (int)((char *)$pc - $entry_addr)', 'set $nstep = $nstep + 1', 'end',
        'printf "VEYRA_RET %d %d\\n", $off, (int)$eax',
    )


def _destination(op: str, args: str) -> str | None:
    if op == 'cdq':
        return 'edx'
    if op == 'ret':
        return 'eax'
    if op in _WRITES or op.startswith('cmov'):
        dest = args.partition(',')[0]
        if dest in _REGISTERS or dest in _LOW:
            return dest
        if dest == 'rbp' or dest.startswith('DWORD PTR ['):
            return None
    elif op.startswith('j') or op in {'push', 'pop', 'test', 'cmp', 'nop', 'data16', 'cs', 'xchg'}:
        return None
    raise ValueError(f'Unsupported fixture trace instruction: {op} {args}')


def observed_steps(helper: list[str], raw: bytes) -> list[tuple[str, int | None]]:
    """Keep only the destination value; never export unrelated register or stack contents."""
    base = int(helper[0].split()[0], 16)
    sites = {int(line.split(':')[0], 16) - base: _compact(line) for line in helper[1:]}
    steps = []
    for line in raw.splitlines():
        if not line.startswith((b'VEYRA_STEP ', b'VEYRA_RET ')):
            continue
        tag, offset, *values = line.split()
        address, _, text = sites[int(offset)].partition(': ')
        op, _, args = text.partition(' ')
        dest = _destination(op, args)
        if tag == b'VEYRA_RET':
            if op != 'ret':
                raise ValueError('Helper trace exceeded its step limit.')
            value = int(values[0])
        elif dest in _LOW:
            word = int(values[_LOW.index(dest)])
            value = (word + 2**31) % 2**32 - 2**31
        elif dest in _REGISTERS:
            value = int(values[_REGISTERS.index(dest)])
        else:
            value = None
        steps.append((address, value))
    return steps


def validate_trace(helper: str, trace: TraceAnswer, returns: dict[int, int]) -> None:
    lines = helper.splitlines()
    code = dict(line.split(': ', 1) for line in lines[1:])
    following = dict(zip(code, list(code)[1:]))
    for row in trace.predictions:
        successors = {lines[0].split()[0]}
        last_eax = None
        for address, value in row.steps:
            if address not in successors or address not in code:
                raise ValueError('Invalid helper trace path.')
            op, _, args = code[address].partition(' ')
            dest = _destination(op, args)
            if (dest is None) != (value is None):
                raise ValueError('Missing or unexpected destination value.')
            if op == 'ret':
                if value != returns[row.input] or value != last_eax:
                    raise ValueError('Trace return disagrees with observed caller value.')
                successors = set()
                continue
            if dest in ('eax', 'rax'):
                last_eax = (value + 2**31) % 2**32 - 2**31
            successors = set() if op == 'jmp' else {following.get(address)}
            if op.startswith('j'):
                successors.add(args.split()[0])
        if successors:
            raise ValueError('Incomplete helper trace.')
