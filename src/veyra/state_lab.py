"""Native reference observations for bundled straight-line integer helpers."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .behaviour_lab import (
    _branch_source,
    _compile_fixture,
    _Fixture,
    _native_tools,
    _path_tool,
    _run,
    _toolchain,
)
from .branch_bench import _evidence
from .branch_corpus import _observe_branch
from .branch_trace import TraceAnswer, validate_trace

# family, expression, signed JL threshold, taken writes, hand-calculated (input, return).
# Two pairs have the same outcome. The last two require variable multiplication.
_PROGRAMS = (
    ('xor-debit', '(input ^ 13) - 7', 12, True, ((6, 4), (19, 23))),
    ('quarter-sum', '(input & 31) + (input >> 2)', 20, False, ((12, 15), (37, 14))),
    ('two-offsets', '(input - 7) * (input + 2)', 5, True, ((3, -20), (11, 52))),
    ('masked-factor', '(input ^ 5) * (input & 7) - 9', 12, False, ((10, 21), (21, 71))),
)


# Selected after the v4 checkpoint. Exercise equality at JL, non-monotone outcomes,
# and bitwise operations both before and after multiplication.
_TRANSFER = (
    ('shift-debit', '(input >> 2) - 6', 4, True, ((23, -1), (42, 4))),
    ('offset-fold', '(input - 17) ^ (input >> 2)', 20, False, ((33, 24), (58, 39))),
    ('lane-product', '(input & 47) * (input ^ 22)', 1400, False, ((25, 135), (51, 1295))),
    ('product-window', '((input - 9) * (input + 4)) & 103', 19, True, ((14, 66), (44, 0))),
)


def capture_state(*, transfer: bool = False) -> dict:
    """Compile only fixed sources. Compare native steps, caller, jump and marker to references."""
    gcc, objdump = _native_tools()
    gdb = _path_tool('gdb.exe')
    if gdb is None:
        raise ValueError('State capture requires GNU GDB on PATH.')
    builds = []
    with TemporaryDirectory(prefix='veyra-state-') as temp:
        root = Path(temp)
        toolchain = _toolchain(gcc, objdump, root)
        debugger = _run([gdb, '--version'], root, 'Checking GDB', keep_stdout=True)
        programs = _TRANSFER if transfer else _PROGRAMS
        for family, expression, threshold, on_taken, targets in programs:
            source = _branch_source('jl', threshold, expression, on_taken)
            fixture = _Fixture(family, source, 0, tuple(x for x, _ in targets),
                               ('transform_input', 'should_report'))
            for variant in ('o0', 'o2'):
                exe, digest, assembly = _compile_fixture(gcc, objdump, root, fixture, variant)
                listing, _ = _evidence(assembly, 'jl')
                runs = []
                for x, expected in targets:
                    run = _observe_branch(gdb, exe, exe.parent / f'run-{x}', x, assembly,
                                          'jl', trace=True)
                    taken = expected < threshold
                    write = taken == on_taken
                    if not (run['helper_return'] == run['operand'] == expected
                            and run['taken'] == taken and run['report_return'] == int(write)
                            and run['outcome'] == ('write' if write else 'no_write')):
                        raise ValueError(f'{family}/{variant}: inconsistent native observation.')
                    runs.append({'input': x, 'steps': run['steps'], 'taken': taken, 'write': write})
                trace = TraceAnswer(id=family, predictions=[
                    {'input': row['input'], 'steps': row['steps']} for row in runs
                ])
                validate_trace(listing.split('\n\n')[1], trace, dict(targets))
                for run in runs:
                    run['steps'] = dict(run['steps'])
                builds.append({'family': family, 'variant': variant, 'binary_sha256': digest,
                               'disassembly': listing, 'runs': runs})
    return {'version': 1, 'toolchain': toolchain,
            'debugger': debugger.decode(errors='replace').splitlines()[0], 'builds': builds}
