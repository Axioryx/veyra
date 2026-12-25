"""Observe fixed arithmetic fixtures in one native debugger session per build."""

from itertools import pairwise
from pathlib import Path
from random import Random

from .behaviour_lab import (
    _COMPILE_TIMEOUT_SECONDS,
    _REPORT_SOURCE,
    _binary_digest,
    _branch_source,
    _disassemble,
    _report_outcome,
    _run,
)
from .branch_bench import _blocks, _compact, _evidence
from .branch_corpus import _INSN, _REGISTER
from .branch_trace import _destination
from .transition_corpus import _Family

# These straight-line transforms are independent of the benchmarks. The last five families
# are reserved for validation across all builds, inputs, and task types.
_FAMILIES = (
    _Family('keyed-band-debit', '(input ^ 117) - (input & 71)',
            lambda x: (x ^ 117) - (x & 71)),
    _Family('offset-fold-vane', '(input - 143) ^ (input >> 5)',
            lambda x: (x - 143) ^ (x >> 5)),
    _Family('folded-bias-key', '((input ^ 101) - 79) ^ (input >> 4)',
            lambda x: ((x ^ 101) - 79) ^ (x >> 4)),
    _Family('window-key-debit', '(input & 231) - ((input ^ 58) >> 3)',
            lambda x: (x & 231) - ((x ^ 58) >> 3)),
    _Family('offset-fold-window', '((input - 61) ^ (input >> 3)) & 507',
            lambda x: ((x - 61) ^ (x >> 3)) & 507),
    _Family('dual-key-credit', '((input >> 3) ^ 31) + (input ^ 108)',
            lambda x: ((x >> 3) ^ 31) + (x ^ 108)),
    _Family('keyed-window-debit', '((input ^ 108) & 383) - (input >> 1)',
            lambda x: ((x ^ 108) & 383) - (x >> 1)),
    _Family('fraction-debit-key', '(input - (input >> 4)) ^ 37',
            lambda x: (x - (x >> 4)) ^ 37),
    _Family('folded-wide-band', '(input ^ (input >> 2)) & 443',
            lambda x: (x ^ (x >> 2)) & 443),
    _Family('coarse-window-key', '((input >> 5) - (input & 151)) ^ 107',
            lambda x: ((x >> 5) - (x & 151)) ^ 107),
    _Family('wide-key-product', '(input ^ 69) * (input & 93)',
            lambda x: (x ^ 69) * (x & 93)),
    _Family('band-centred-product', '((input & 83) - 67) * (input >> 3)',
            lambda x: ((x & 83) - 67) * (x >> 3)),
    _Family('offset-spoke-product', '(input - 269) * ((input >> 2) ^ 27)',
            lambda x: (x - 269) * ((x >> 2) ^ 27)),
    _Family('crossed-centred-product', '((input >> 4) - 37) * ((input ^ 61) & 185)',
            lambda x: ((x >> 4) - 37) * ((x ^ 61) & 185)),
    _Family('coarse-product-debit', '((input ^ 97) * (input >> 5)) - 211',
            lambda x: ((x ^ 97) * (x >> 5)) - 211),
    _Family('offset-product-key', '((input - 233) * (input ^ 41)) ^ 115',
            lambda x: ((x - 233) * (x ^ 41)) ^ 115),
    _Family('spoke-band-product', '((input >> 1) ^ 49) * ((input & 75) - 69)',
            lambda x: ((x >> 1) ^ 49) * ((x & 75) - 69)),
    _Family('credit-key-product', '((input ^ 117) + 81) * (input & 45)',
            lambda x: ((x ^ 117) + 81) * (x & 45)),
    _Family('dual-centred-product', '((input & 99) - 17) * ((input >> 4) - 23)',
            lambda x: ((x & 99) - 17) * ((x >> 4) - 23)),
    _Family('key-product-window', '(((input >> 3) ^ 39) * ((input >> 1) + 87)) & 4095',
            lambda x: (((x >> 3) ^ 39) * ((x >> 1) + 87)) & 4095),
    _Family('credited-window-key', '(((input & 235) ^ 45) + 137) ^ 87',
            lambda x: (((x & 235) ^ 45) + 137) ^ 87),
    _Family('centred-grain-debit', '(((input - 207) >> 3) ^ 29) - 43',
            lambda x: (((x - 207) >> 3) ^ 29) - 43),
    _Family('two-key-grain', '(((input ^ 102) - 121) >> 1) ^ 89',
            lambda x: (((x ^ 102) - 121) >> 1) ^ 89),
    _Family('centred-key-window', '(((input >> 4) - 29) ^ 71) & 191',
            lambda x: (((x >> 4) - 29) ^ 71) & 191),
    _Family('window-key-credit', '((input ^ 121) & 463) + 219',
            lambda x: ((x ^ 121) & 463) + 219),
    _Family('offset-window-debit', '(((input - 197) & 319) ^ 47) - 86',
            lambda x: (((x - 197) & 319) ^ 47) - 86),
    _Family('credit-key-grain', '((input + 59) ^ 103) >> 4',
            lambda x: ((x + 59) ^ 103) >> 4),
    _Family('debit-key-window', '(((input >> 2) ^ 83) - 191) & 509',
            lambda x: (((x >> 2) ^ 83) - 191) & 509),
    _Family('keyed-centred-slice', '(((input - 163) >> 1) & 441) ^ 51',
            lambda x: (((x - 163) >> 1) & 441) ^ 51),
    _Family('centred-window-grain', '((input & 503) - 257) >> 2',
            lambda x: ((x & 503) - 257) >> 2),
    _Family('credited-key-fold', '211 + ((input ^ 29) ^ (input >> 3))',
            lambda x: 211 + ((x ^ 29) ^ (x >> 3))),
    _Family('key-band-grain', '((input ^ 57) + (input & 111)) >> 2',
            lambda x: ((x ^ 57) + (x & 111)) >> 2),
    _Family('dual-key-debit', '(input - ((input & 468) ^ 71)) ^ 37',
            lambda x: (x - ((x & 468) ^ 71)) ^ 37),
    _Family('fraction-debit-window', '((input - (input >> 3)) & 239) ^ 91',
            lambda x: ((x - (x >> 3)) & 239) ^ 91),
    _Family('dual-window-credit', '((input & 279) + (input >> 2)) ^ (input & 117)',
            lambda x: ((x & 279) + (x >> 2)) ^ (x & 117)),
    _Family('fold-band-debit-key', '((input ^ (input >> 4)) - (input & 53)) ^ 113',
            lambda x: ((x ^ (x >> 4)) - (x & 53)) ^ 113),
    _Family('centred-spoke-debit', '((input - 283) >> 2) - ((input ^ 63) & 101)',
            lambda x: ((x - 283) >> 2) - ((x ^ 63) & 101)),
    _Family('grain-band-credit', '(input >> 1) + ((input & 373) ^ (input >> 4))',
            lambda x: (x >> 1) + ((x & 373) ^ (x >> 4))),
    _Family('fold-grain-debit', '((input & 159) ^ (input >> 2)) - ((input >> 4) ^ 71)',
            lambda x: ((x & 159) ^ (x >> 2)) - ((x >> 4) ^ 71)),
    _Family('crossed-grain-key', '((input ^ 109) >> 2) ^ ((input & 221) - 105)',
            lambda x: ((x ^ 109) >> 2) ^ ((x & 221) - 105)),
    _Family('band-debit-product', '((input >> 2) - (input & 77)) * (input ^ 33)',
            lambda x: ((x >> 2) - (x & 77)) * (x ^ 33)),
    _Family('crossed-debit-product', '((input ^ 91) - (input >> 4)) * ((input & 159) - 57)',
            lambda x: ((x ^ 91) - (x >> 4)) * ((x & 159) - 57)),
    _Family('grain-offset-product', '((input & 47) * (input - 431)) ^ (input >> 1)',
            lambda x: ((x & 47) * (x - 431)) ^ (x >> 1)),
    _Family('product-credit-offset', '(input - 359) + ((input >> 3) * (input & 107))',
            lambda x: (x - 359) + ((x >> 3) * (x & 107))),
    _Family('centred-product-grain', '((input & 31) * ((input >> 5) - 15)) - (input >> 1)',
            lambda x: ((x & 31) * ((x >> 5) - 15)) - (x >> 1)),
    _Family('fraction-product-window', '((input - (input >> 3)) * (input & 51)) & 2047',
            lambda x: ((x - (x >> 3)) * (x & 51)) & 2047),
    _Family('folded-product-credit', '((input ^ (input >> 2)) * (input - 425)) + 107',
            lambda x: ((x ^ (x >> 2)) * (x - 425)) + 107),
    _Family('keyed-product-debit', '(input ^ 59) - ((input & 79) * ((input >> 3) ^ 13))',
            lambda x: (x ^ 59) - ((x & 79) * ((x >> 3) ^ 13))),
    _Family('centred-fold-product', '((input & 87) - 37) * ((input ^ 83) - (input >> 1))',
            lambda x: ((x & 87) - 37) * ((x ^ 83) - (x >> 1))),
    _Family('offset-product-debit', '((input - 429) ^ (input & 117)) - ((input >> 3) * (input & 39))',
            lambda x: ((x - 429) ^ (x & 117)) - ((x >> 3) * (x & 39))),
    _Family('folded-centred-debit', '(((input - 175) >> 2) ^ input) - 19',
            lambda x: (((x - 175) >> 2) ^ x) - 19),
    _Family('folded-band-product', '((input & 365) ^ (input >> 1)) * ((input >> 3) - 83)',
            lambda x: ((x & 365) ^ (x >> 1)) * ((x >> 3) - 83)),
    _Family('reverse-spoke-product', '(317 - ((input >> 1) ^ 93)) * (input & 63)',
            lambda x: (317 - ((x >> 1) ^ 93)) * (x & 63)),
    _Family('skewed-grain-key', '(((input ^ 53) - (input & 171)) >> 3) ^ 91',
            lambda x: (((x ^ 53) - (x & 171)) >> 3) ^ 91),
    _Family('centred-window-fold', '((input >> 3) - 103) ^ ((input & 429) + (input >> 2))',
            lambda x: ((x >> 3) - 103) ^ ((x & 429) + (x >> 2))),
)
_HELPER = 'transform_input'
_CALLER = 'process_input'
_REPORT = 'should_report'
_SYMBOLS = (_CALLER, _HELPER, _REPORT)


def hybrid_plan(index: int) -> tuple[_Family, tuple[int, ...], int, bool]:
    """Plan 24 LT, one EQ, and 23 GT cases with distinct operands."""
    if not 0 <= index < len(_FAMILIES):
        raise IndexError(index)
    family = _FAMILIES[index]
    rng = Random(7000 + index)
    candidates = list(range(1, 1001))
    rng.shuffle(candidates)
    by_operand = {}
    for x in candidates:
        by_operand.setdefault(family.reference(x), x)
    operands = sorted(by_operand)
    # Vary the quantile where the number of available operands allows it.
    pivot = min(max(24, len(operands) * (8 + index % 5) // 20), len(operands) - 24)
    threshold = operands[pivot]
    lower = rng.sample(operands[:pivot - 1], 23)
    upper = rng.sample(operands[pivot + 2:], 22)
    nearby = (threshold, operands[pivot - 1], operands[pivot + 1])
    ordered = [*nearby, *(v for pair in zip(lower[:-1], upper, strict=True) for v in pair), lower[-1]]
    return family, tuple(by_operand[value] for value in ordered), threshold, bool(index % 2)


def _compile_batch(family, inputs, threshold, on_taken, tools, root, variant):
    gcc, objdump, _ = tools
    build_id = f'{family.name}-{variant}'
    cwd = root / build_id
    cwd.mkdir()
    source = cwd / 'fixture.c'
    binary = cwd / 'fixture.exe'
    # Separate directories give every iteration its own real report.txt. Neither the inputs
    # nor the paths are read from argv, the filesystem, or the debugger.
    cases = '\n'.join(f'    {{{x}, "run-{x}"}},' for x in inputs)
    entry = f'''
#include <direct.h>

static const struct {{ int input; const char *directory; }} cases[] = {{
{cases}
}};

int main(void) {{
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {{
        if (_chdir(cases[i].directory) != 0 || process_input(cases[i].input) != 0
                || _chdir("..") != 0) {{
            return 1;
        }}
    }}
    return 0;
}}
'''
    source.write_text(_REPORT_SOURCE + _branch_source('jl', threshold, family.expression, on_taken)
                      + entry, encoding='ascii')
    _run([gcc, '-m64', '-std=c17', '-Wall', '-Wextra', '-Werror', f'-{variant.upper()}',
          '-Wl,--no-insert-timestamp', source.name, '-o', binary.name], cwd,
         f'Compiling fixture {build_id}', timeout=_COMPILE_TIMEOUT_SECONDS)
    return (binary, _binary_digest(binary, build_id),
            _disassemble(objdump, binary, _SYMBOLS, build_id))


def _instructions(block):
    base = int(block[0].split()[0], 16)
    return base, [match for line in block[1:] if (match := _INSN.fullmatch(line))]


def _helper_probe(block):
    """Emit only the actual next PC and destination of each bounded, straight-line step."""
    base, instructions = _instructions(block)
    commands, steps = [], []
    pc = '(int)((char *)$pc - $helper)'
    for insn, nxt in pairwise(instructions):
        address, op, args = insn.groups()
        if op == 'ret':
            break
        if op.startswith('j'):
            raise ValueError('Hybrid fixtures require a straight-line helper.')
        dest = _destination(op, args)
        if dest is None:
            record = f'printf "VEYRA_STEP %d -\\n", {pc}'
        elif dest in ('eax', 'ecx', 'edx'):
            record = f'printf "VEYRA_STEP %d %d\\n", {pc}, (int)${dest}'
        else:
            raise ValueError(f'Unsupported hybrid trace register: {dest}.')
        commands.extend(('si', record))
        steps.append((int(nxt[1], 16) - base, _compact(f'{address}:')[:-1]))
        if nxt[2] == 'ret':
            commands.append(f'printf "VEYRA_STEP %d %d\\n", {pc}, (int)$eax')
            steps.append((int(nxt[1], 16) - base, _compact(f'{nxt[1]}:')[:-1]))
            return commands, steps
    raise ValueError('Expected a straight-line helper ending at RET.')


def _observe_batch(gdb, binary, inputs, assembly):
    blocks = _blocks(assembly)
    caller_base, caller = _instructions(blocks[_CALLER])
    helper_probe, steps = _helper_probe(blocks[_HELPER])
    report_base, report = _instructions(blocks[_REPORT])

    def return_offset(symbol):
        after, = (nxt for call, nxt in pairwise(caller)
                  if call[2] == 'call' and call[3].endswith(f'<{symbol}>'))
        return int(after[1], 16) - caller_base

    cmp_line, jump, fallthrough = next(
        (cmp_line, jump, fallthrough)
        for cmp_line, jump, fallthrough in zip(report, report[1:], report[2:])
        if cmp_line[2] == 'cmp' and jump[2] == 'jl'
    )
    register = _REGISTER.fullmatch(cmp_line[3])
    if register is None:
        raise ValueError('Expected a register comparison with an immediate operand.')
    cmp_offset = int(cmp_line[1], 16) - report_base
    jump_offset = int(jump[1], 16) - report_base
    target_offset = int(jump[3].split()[0], 16) - report_base
    fallthrough_offset = int(fallthrough[1], 16) - report_base
    cwd = binary.parent
    for x in inputs:
        (cwd / f'run-{x}').mkdir()
    script = cwd / 'batch.gdb'
    script.write_text('\n'.join((
        'set pagination off', 'set print thread-events off', 'start',
        f'set $helper = (char *)&{_HELPER}', f'set $caller = (char *)&{_CALLER}',
        f'set $report = (char *)&{_REPORT}',
        'break *$helper', f'break *($caller + {return_offset(_HELPER)})',
        f'break *($report + {cmp_offset})', f'break *($caller + {return_offset(_REPORT)})',
        'set $run = 0', f'while $run < {len(inputs)}',
        'continue', 'printf "VEYRA_INPUT %d\\n", (int)$ecx', *helper_probe, 'continue',
        'printf "VEYRA_HELPER %d\\n", (int)$eax', 'continue',
        f'printf "VEYRA_OPERAND %d\\n", (int)${register[1]}', 'si',
        'printf "VEYRA_BRANCH %d\\n", (int)((char *)$pc - $report)', 'si',
        'printf "VEYRA_NEXT %d\\n", (int)((char *)$pc - $report)', 'continue',
        'printf "VEYRA_REPORT_RETURN %d\\n", (int)$eax',
        'set $run = $run + 1', 'end', 'continue', '',
    )), encoding='ascii')
    raw = _run([gdb, '--nx', '--batch', '--return-child-result', '-iex', 'set auto-load off',
                '-x', script.name, '--args', binary.name], cwd,
               f'Observing native batch {cwd.name}', keep_stdout=True, timeout=90)
    records = (line.split() for line in raw.splitlines() if line.startswith(b'VEYRA_'))

    def read(tag, n=1):
        row = next(records, ())
        if len(row) != n + 1 or row[0] != tag:
            raise ValueError(f'{cwd.name}: incomplete or out-of-order native observations.')
        return row[1:]

    runs = []
    for x in inputs:
        if int(read(b'VEYRA_INPUT')[0]) != x:
            raise ValueError(f'{cwd.name}: unexpected native input.')
        observed_steps = []
        for expected, address in steps:
            offset, value = read(b'VEYRA_STEP', 2)
            if int(offset) != expected:
                raise ValueError(f'{cwd.name}: helper trace disagrees with the disassembly.')
            observed_steps.append([address, None if value == b'-' else int(value)])
        helper_return = int(read(b'VEYRA_HELPER')[0])
        operand = int(read(b'VEYRA_OPERAND')[0])
        branch = int(read(b'VEYRA_BRANCH')[0])
        next_pc = int(read(b'VEYRA_NEXT')[0])
        report_return = int(read(b'VEYRA_REPORT_RETURN')[0])
        if observed_steps[-1][1] != helper_return:
            raise ValueError(f'{cwd.name}: helper and caller disagree on the return value.')
        if branch != jump_offset or next_pc not in (target_offset, fallthrough_offset):
            raise ValueError(f'{cwd.name}: unexpected native branch destination.')
        runs.append({'input': x, 'helper_return': helper_return, 'operand': operand,
                     'taken': next_pc == target_offset, 'outcome': _report_outcome(cwd / f'run-{x}'),
                     'report_return': report_return, 'steps': observed_steps})
    if next(records, None) is not None:
        raise ValueError(f'{cwd.name}: unexpected extra native observations.')
    return runs


def capture_hybrid(index: int, tools: tuple[Path, Path, Path], root: Path) -> list[dict]:
    """Compile and observe both optimization variants of one bundled family."""
    family, inputs, threshold, on_taken = hybrid_plan(index)
    builds = []
    for variant in ('o0', 'o2'):
        binary, digest, assembly = _compile_batch(family, inputs, threshold, on_taken,
                                                   tools, root, variant)
        listing, _ = _evidence(assembly, 'jl')
        runs = _observe_batch(tools[2], binary, inputs, assembly)
        builds.append({'family': family.name, 'optimization': variant, 'binary_sha256': digest,
                       'disassembly': listing, 'runs': runs})
    return builds
