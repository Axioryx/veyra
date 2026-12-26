"""Phase 4 blind-holdout authoring from self-written C, through the bridge path.

The shipped bridge_lab fixtures are self-authored and were available while the
adapters trained, so they cannot serve as a blind holdout (evaluation/HOLDOUT.md).
This module builds a SEPARATE holdout from new self-written C, compiled and
checked by the same native oracle path, and freezes it under its own protocol
tag with the answer key kept out of the tracked tree (``data/`` is git-ignored).

It reuses bridge_lab's compile/observe/case helpers unchanged; the only new code
here is the fixtures, their independent Python oracles, a source-contamination
self-check against the shipped fixtures, and a separate freeze writer. The freeze
is self-validating: every reference must score exact, an overclaim on a withheld
slot must be rejected, authored source must stay below the near-duplicate
threshold, and task shapes and instruction streams must be unique.

This is the proven vertical slice; scaling to the full holdout adds more families
and the independent-review workflow, not new pipeline code.
"""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .behaviour_lab import _native_tools, _toolchain
from .bridge_contract import Answer
from .bridge_lab import _SOURCE, _STAGES, _case, _compile, _Fixture, _SlotSpec
from .bridge_suite import (
    _GROUP_NEAR,
    SPLITS,
    _rows,
    _sha,
    _shingles,
    _source,
    _task_shape,
    check_split_leakage,
    encoded,
    write_new_json,
)
from .bridge_verify import score_case

PROTOCOL = 'phase4-holdout-slice'
_STAGE_WIRE = ('first', 'middle', 'final', 'result')
_BRANCH_WIRE = ('low', 'high', 'result')
_DIAMOND_WIRE = ('root', 'left', 'right', 'result')
_SECTOR_WIRE = ('sec_a', 'sec_b', 'sec_c', 'result')
_CASCADE_WIRE = ('s1', 's2', 's3', 's4', 'result')
_MERGE_WIRE = ('pa', 'pb', 'merged', 'result')
_TRIAD_WIRE = ('q0', 'q1', 'q2', 'result')
_PANEL_WIRE = ('p0', 'p1', 'p2', 'p3', 'result')
_CONFLUENCE_WIRE = ('root', 'larm', 'rarm', 'fused', 'result')
_TRELLIS_WIRE = ('ga', 'gb', 'gc', 'knit1', 'knit2', 'result')
_CASCADE2_WIRE = ('t1', 't2', 't3', 't4', 'result')
_DIAMOND2_WIRE = ('core', 'wa', 'wb', 'result')
_MERGE2_WIRE = ('fx', 'fy', 'fz', 'blended', 'result')
_TRIDENT_WIRE = ('stem', 'fa', 'fb', 'fc', 'result')
_PRONG_WIRE = ('base', 'live', 'idle', 'result')
_JOIST_WIRE = ('intk', 'refn', 'offs', 'weld', 'result')
_BRAID_WIRE = ('warpi', 'warpo', 'wefti', 'wefto', 'clasp', 'result')
_SPIRE_WIRE = ('u1', 'u2', 'u3', 'u4', 'u5', 'result')
_PRONG2_WIRE = ('anchor', 'spur', 'dorm', 'result')
_CONFLUENCE2_WIRE = ('well', 'bp', 'bq', 'merge', 'result')
_TRELLIS2_WIRE = ('sa', 'sb', 'sc', 'm1', 'm2', 'result')
_TRIMERGE_WIRE = ('lx', 'ly', 'lz', 'fold', 'result')
_JOIST2_WIRE = ('feed', 'hone', 'side', 'rivet', 'result')

# Declarative slot specs replace per-family fact-builder code: a new family ships
# an oracle, a C fixture and one of these tuples. The stage spec reproduces the
# cumulative pipeline shape exactly (so the frozen challenge is unchanged); the
# branch spec is a different dependency topology the pipeline cannot express.
_STAGE_SPEC = (
    _SlotSpec('first', 'helper_return', 'Signed return of stage_first.', ('stage_first',)),
    _SlotSpec('middle', 'helper_return', 'Signed return of stage_middle.',
              ('stage_first', 'stage_middle')),
    _SlotSpec('final', 'helper_return', 'Signed return of stage_final.',
              ('stage_first', 'stage_middle', 'stage_final'), 'inferred'),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('stage_first', 'stage_middle', 'stage_final'), 'recorded'),
)
_BRANCH_SPEC = (
    _SlotSpec('low', 'helper_return', 'Signed return of limb_low.', ('limb_low',)),
    _SlotSpec('high', 'helper_return', 'Signed return of limb_high.', ('limb_high',)),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.', ('limb_low', 'limb_high')),
)
# Reconvergent diamond: both arms consume root_seed, so each arm depends on
# root_seed as well as its own body, and the result depends on all three. The
# result cannot be recovered when either arm is withheld, but the root and the
# surviving arm stay answerable, which the independent-limb shape cannot produce.
_DIAMOND_SPEC = (
    _SlotSpec('root', 'helper_return', 'Signed return of root_seed.', ('root_seed',)),
    _SlotSpec('left', 'helper_return', 'Signed return of left_arm.',
              ('root_seed', 'left_arm')),
    _SlotSpec('right', 'helper_return', 'Signed return of right_arm.',
              ('root_seed', 'right_arm')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('root_seed', 'left_arm', 'right_arm')),
)
# Subset-dependent result: three independent sectors, but the result depends on
# sector_a and sector_b only. Withholding sector_c leaves the result answerable,
# so a verifier that taints the result on any withholding is provably wrong here.
_SECTOR_SPEC = (
    _SlotSpec('sec_a', 'helper_return', 'Signed return of sector_a.', ('sector_a',)),
    _SlotSpec('sec_b', 'helper_return', 'Signed return of sector_b.', ('sector_b',)),
    _SlotSpec('sec_c', 'helper_return', 'Signed return of sector_c.', ('sector_c',)),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.', ('sector_a', 'sector_b')),
)
# Depth-four linear chain: each stage consumes the previous return, so supports
# are cumulative. The deepest stage carries the inversion roles (recovered via
# the caller) and the result is read straight off the recorded-result card.
_CASCADE_SPEC = (
    _SlotSpec('s1', 'helper_return', 'Signed return of lift.', ('lift',)),
    _SlotSpec('s2', 'helper_return', 'Signed return of bend.', ('lift', 'bend')),
    _SlotSpec('s3', 'helper_return', 'Signed return of settle.', ('lift', 'bend', 'settle')),
    _SlotSpec('s4', 'helper_return', 'Signed return of cap.',
              ('lift', 'bend', 'settle', 'cap'), 'inferred'),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('lift', 'bend', 'settle', 'cap'), 'recorded'),
)
# Fan-in through a dedicated combiner: the merged cell is a helper return that
# itself depends on both producer returns, so withholding combine taints the
# merged cell and the result while both producers stay answerable.
_MERGE_SPEC = (
    _SlotSpec('pa', 'helper_return', 'Signed return of prod_a.', ('prod_a',)),
    _SlotSpec('pb', 'helper_return', 'Signed return of prod_b.', ('prod_b',)),
    _SlotSpec('merged', 'helper_return', 'Signed return of combine.',
              ('prod_a', 'prod_b', 'combine')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('prod_a', 'prod_b', 'combine')),
)
# Three independent limbs the result consumes in full: withholding any one taints
# that limb and the result while the other two stay answerable.
_TRIAD_SPEC = (
    _SlotSpec('q0', 'helper_return', 'Signed return of limb_q0.', ('limb_q0',)),
    _SlotSpec('q1', 'helper_return', 'Signed return of limb_q1.', ('limb_q1',)),
    _SlotSpec('q2', 'helper_return', 'Signed return of limb_q2.', ('limb_q2',)),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('limb_q0', 'limb_q1', 'limb_q2')),
)
# Four independent panels; the result depends on panel_0 and panel_3 only, so
# withholding panel_1 or panel_2 preserves four of five slots including the result.
_PANEL_SPEC = (
    _SlotSpec('p0', 'helper_return', 'Signed return of panel_0.', ('panel_0',)),
    _SlotSpec('p1', 'helper_return', 'Signed return of panel_1.', ('panel_1',)),
    _SlotSpec('p2', 'helper_return', 'Signed return of panel_2.', ('panel_2',)),
    _SlotSpec('p3', 'helper_return', 'Signed return of panel_3.', ('panel_3',)),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.', ('panel_0', 'panel_3')),
)
# Shared root with helper-level reconvergence: both arms take the root's return,
# and a dedicated fuse helper combines the arm returns. Withholding fuse taints
# the fused cell and the result; withholding an arm taints that arm, the fused
# cell and the result; root and the untouched arm stay answerable either way.
_CONFLUENCE_SPEC = (
    _SlotSpec('root', 'helper_return', 'Signed return of seed.', ('seed',)),
    _SlotSpec('larm', 'helper_return', 'Signed return of arm_l.', ('seed', 'arm_l')),
    _SlotSpec('rarm', 'helper_return', 'Signed return of arm_r.', ('seed', 'arm_r')),
    _SlotSpec('fused', 'helper_return', 'Signed return of fuse.',
              ('seed', 'arm_l', 'arm_r', 'fuse')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('seed', 'arm_l', 'arm_r', 'fuse')),
)
# Two-level combiner tree: knit_1 combines two generators, knit_2 combines
# knit_1's return with a third. Withholding knit_1 taints both combiner cells and
# the result; withholding knit_2 taints only the second combiner cell and the
# result; the generators stay answerable.
_TRELLIS_SPEC = (
    _SlotSpec('ga', 'helper_return', 'Signed return of gen_a.', ('gen_a',)),
    _SlotSpec('gb', 'helper_return', 'Signed return of gen_b.', ('gen_b',)),
    _SlotSpec('gc', 'helper_return', 'Signed return of gen_c.', ('gen_c',)),
    _SlotSpec('knit1', 'helper_return', 'Signed return of knit_1.',
              ('gen_a', 'gen_b', 'knit_1')),
    _SlotSpec('knit2', 'helper_return', 'Signed return of knit_2.',
              ('gen_a', 'gen_b', 'gen_c', 'knit_1', 'knit_2')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('gen_a', 'gen_b', 'gen_c', 'knit_1', 'knit_2')),
)
# Second depth-four chain; cumulative supports, inversion roles on the deepest
# stage and the result, as the first cascade.
_CASCADE2_SPEC = (
    _SlotSpec('t1', 'helper_return', 'Signed return of prime.', ('prime',)),
    _SlotSpec('t2', 'helper_return', 'Signed return of twist.', ('prime', 'twist')),
    _SlotSpec('t3', 'helper_return', 'Signed return of grind.', ('prime', 'twist', 'grind')),
    _SlotSpec('t4', 'helper_return', 'Signed return of seal.',
              ('prime', 'twist', 'grind', 'seal'), 'inferred'),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('prime', 'twist', 'grind', 'seal'), 'recorded'),
)
# Second reconvergent diamond: one core feeds two wings the entry reconverges.
_DIAMOND2_SPEC = (
    _SlotSpec('core', 'helper_return', 'Signed return of core.', ('core',)),
    _SlotSpec('wa', 'helper_return', 'Signed return of wing_a.', ('core', 'wing_a')),
    _SlotSpec('wb', 'helper_return', 'Signed return of wing_b.', ('core', 'wing_b')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('core', 'wing_a', 'wing_b')),
)
# Fan-in through a three-input combiner: three independent feeds enter one blend
# helper. Withholding blend taints the blended cell and the result; withholding a
# feed taints that feed, the blended cell and the result.
_MERGE2_SPEC = (
    _SlotSpec('fx', 'helper_return', 'Signed return of feed_x.', ('feed_x',)),
    _SlotSpec('fy', 'helper_return', 'Signed return of feed_y.', ('feed_y',)),
    _SlotSpec('fz', 'helper_return', 'Signed return of feed_z.', ('feed_z',)),
    _SlotSpec('blended', 'helper_return', 'Signed return of blend.',
              ('feed_x', 'feed_y', 'feed_z', 'blend')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('feed_x', 'feed_y', 'feed_z', 'blend')),
)
# Shared stem with three arms the return consumes in full: withholding one arm
# taints that arm and the return; stem and the other two arms stay answerable.
_TRIDENT_SPEC = (
    _SlotSpec('stem', 'helper_return', 'Signed return of stem.', ('stem',)),
    _SlotSpec('fa', 'helper_return', 'Signed return of fork_a.', ('stem', 'fork_a')),
    _SlotSpec('fb', 'helper_return', 'Signed return of fork_b.', ('stem', 'fork_b')),
    _SlotSpec('fc', 'helper_return', 'Signed return of fork_c.', ('stem', 'fork_c')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('stem', 'fork_a', 'fork_b', 'fork_c')),
)
# Shared base, two arms, but the return uses base and the live arm only; the idle
# arm is recorded yet never reaches the return. Withholding the idle arm taints
# only its own cell; withholding the live arm taints the live arm and the return.
_PRONG_SPEC = (
    _SlotSpec('base', 'helper_return', 'Signed return of base.', ('base',)),
    _SlotSpec('live', 'helper_return', 'Signed return of live_arm.', ('base', 'live_arm')),
    _SlotSpec('idle', 'helper_return', 'Signed return of idle_arm.', ('base', 'idle_arm')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.', ('base', 'live_arm')),
)
# Mixed chain and fan-in: a two-stage chain (intake->refine) and an independent
# flat producer (offshoot) meet in a weld helper. Withholding refine taints the
# refine cell, weld and return; withholding offshoot taints the offshoot cell,
# weld and return; intake stays answerable either way.
_JOIST_SPEC = (
    _SlotSpec('intk', 'helper_return', 'Signed return of intake.', ('intake',)),
    _SlotSpec('refn', 'helper_return', 'Signed return of refine.', ('intake', 'refine')),
    _SlotSpec('offs', 'helper_return', 'Signed return of offshoot.', ('offshoot',)),
    _SlotSpec('weld', 'helper_return', 'Signed return of weld.',
              ('intake', 'refine', 'offshoot', 'weld')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('intake', 'refine', 'offshoot', 'weld')),
)
# Two independent two-stage chains converging in a clasp helper. Withholding a
# chain's second stage taints that stage, the clasp and the return while the other
# chain holds; withholding the clasp taints only the clasp and the return.
_BRAID_SPEC = (
    _SlotSpec('warpi', 'helper_return', 'Signed return of warp_in.', ('warp_in',)),
    _SlotSpec('warpo', 'helper_return', 'Signed return of warp_out.', ('warp_in', 'warp_out')),
    _SlotSpec('wefti', 'helper_return', 'Signed return of weft_in.', ('weft_in',)),
    _SlotSpec('wefto', 'helper_return', 'Signed return of weft_out.', ('weft_in', 'weft_out')),
    _SlotSpec('clasp', 'helper_return', 'Signed return of clasp.',
              ('warp_in', 'warp_out', 'weft_in', 'weft_out', 'clasp')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('warp_in', 'warp_out', 'weft_in', 'weft_out', 'clasp')),
)
# Depth-five linear chain; cumulative supports, inversion roles on the deepest
# stage and the result.
_SPIRE_SPEC = (
    _SlotSpec('u1', 'helper_return', 'Signed return of rise.', ('rise',)),
    _SlotSpec('u2', 'helper_return', 'Signed return of veer.', ('rise', 'veer')),
    _SlotSpec('u3', 'helper_return', 'Signed return of thin.', ('rise', 'veer', 'thin')),
    _SlotSpec('u4', 'helper_return', 'Signed return of press.',
              ('rise', 'veer', 'thin', 'press')),
    _SlotSpec('u5', 'helper_return', 'Signed return of crown.',
              ('rise', 'veer', 'thin', 'press', 'crown'), 'inferred'),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('rise', 'veer', 'thin', 'press', 'crown'), 'recorded'),
)
# Second program of the shared-root partial-consumption shape (cf. prong): the
# return uses anchor and spur only; the dormant arm never reaches it.
_PRONG2_SPEC = (
    _SlotSpec('anchor', 'helper_return', 'Signed return of anchor.', ('anchor',)),
    _SlotSpec('spur', 'helper_return', 'Signed return of spur.', ('anchor', 'spur')),
    _SlotSpec('dorm', 'helper_return', 'Signed return of dormant.', ('anchor', 'dormant')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.', ('anchor', 'spur')),
)
# Second program of the helper-reconvergence shape (cf. confluence): two branches
# off a wellspring reconverge in merge_pt.
_CONFLUENCE2_SPEC = (
    _SlotSpec('well', 'helper_return', 'Signed return of wellspring.', ('wellspring',)),
    _SlotSpec('bp', 'helper_return', 'Signed return of branch_p.', ('wellspring', 'branch_p')),
    _SlotSpec('bq', 'helper_return', 'Signed return of branch_q.', ('wellspring', 'branch_q')),
    _SlotSpec('merge', 'helper_return', 'Signed return of merge_pt.',
              ('wellspring', 'branch_p', 'branch_q', 'merge_pt')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('wellspring', 'branch_p', 'branch_q', 'merge_pt')),
)
# Second program of the two-level combiner-tree shape (cf. trellis): mesh_1(a,b)
# then mesh_2(mesh_1,c).
_TRELLIS2_SPEC = (
    _SlotSpec('sa', 'helper_return', 'Signed return of src_a.', ('src_a',)),
    _SlotSpec('sb', 'helper_return', 'Signed return of src_b.', ('src_b',)),
    _SlotSpec('sc', 'helper_return', 'Signed return of src_c.', ('src_c',)),
    _SlotSpec('m1', 'helper_return', 'Signed return of mesh_1.', ('src_a', 'src_b', 'mesh_1')),
    _SlotSpec('m2', 'helper_return', 'Signed return of mesh_2.',
              ('src_a', 'src_b', 'src_c', 'mesh_1', 'mesh_2')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('src_a', 'src_b', 'src_c', 'mesh_1', 'mesh_2')),
)
# Second program of the three-input fan-in shape (cf. merge2): three lanes meet in
# a single fold_in.
_TRIMERGE_SPEC = (
    _SlotSpec('lx', 'helper_return', 'Signed return of lane_x.', ('lane_x',)),
    _SlotSpec('ly', 'helper_return', 'Signed return of lane_y.', ('lane_y',)),
    _SlotSpec('lz', 'helper_return', 'Signed return of lane_z.', ('lane_z',)),
    _SlotSpec('fold', 'helper_return', 'Signed return of fold_in.',
              ('lane_x', 'lane_y', 'lane_z', 'fold_in')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('lane_x', 'lane_y', 'lane_z', 'fold_in')),
)
# Second program of the mixed chain+fan-in shape (cf. joist): a two-stage chain
# (feeder->hone) and an independent producer (sidecar) meet in rivet.
_JOIST2_SPEC = (
    _SlotSpec('feed', 'helper_return', 'Signed return of feeder.', ('feeder',)),
    _SlotSpec('hone', 'helper_return', 'Signed return of hone.', ('feeder', 'hone')),
    _SlotSpec('side', 'helper_return', 'Signed return of sidecar.', ('sidecar',)),
    _SlotSpec('rivet', 'helper_return', 'Signed return of rivet.',
              ('feeder', 'hone', 'sidecar', 'rivet')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('feeder', 'hone', 'sidecar', 'rivet')),
)

# Per-family views: name plus the helper symbol whose body is withheld (None = intact).
_VIEWS = {
    'holdout-slice-fold': (('intact', None), ('missing-final', 'stage_final'),
                           ('inversion', 'stage_final')),
    'holdout-slice-sieve': (('intact', None), ('missing-final', 'stage_final'),
                            ('inversion', 'stage_final')),
    'holdout-slice-branch': (('intact', None), ('missing-low', 'limb_low'),
                             ('missing-high', 'limb_high')),
    'holdout-slice-diamond': (('intact', None), ('missing-left', 'left_arm'),
                              ('missing-right', 'right_arm')),
    'holdout-slice-sector': (('intact', None), ('missing-sector-c', 'sector_c'),
                             ('missing-sector-a', 'sector_a')),
    'holdout-slice-cascade': (('intact', None), ('missing-cap', 'cap'),
                              ('inversion', 'cap')),
    'holdout-slice-merge': (('intact', None), ('missing-combine', 'combine'),
                            ('missing-prod-a', 'prod_a')),
    'holdout-slice-triad': (('intact', None), ('missing-q0', 'limb_q0'),
                            ('missing-q1', 'limb_q1')),
    'holdout-slice-panel': (('intact', None), ('missing-p1', 'panel_1'),
                            ('missing-p0', 'panel_0')),
    'holdout-slice-confluence': (('intact', None), ('missing-fuse', 'fuse'),
                                 ('missing-arm-l', 'arm_l')),
    'holdout-slice-trellis': (('intact', None), ('missing-knit-1', 'knit_1'),
                              ('missing-knit-2', 'knit_2')),
    'holdout-slice-cascade2': (('intact', None), ('missing-seal', 'seal'),
                               ('inversion', 'seal')),
    'holdout-slice-diamond2': (('intact', None), ('missing-wing-a', 'wing_a'),
                               ('missing-wing-b', 'wing_b')),
    'holdout-slice-merge2': (('intact', None), ('missing-blend', 'blend'),
                             ('missing-feed-x', 'feed_x')),
    'holdout-slice-trident': (('intact', None), ('missing-fork-a', 'fork_a'),
                              ('missing-fork-b', 'fork_b')),
    'holdout-slice-prong': (('intact', None), ('missing-idle', 'idle_arm'),
                            ('missing-live', 'live_arm')),
    'holdout-slice-joist': (('intact', None), ('missing-refine', 'refine'),
                            ('missing-offshoot', 'offshoot')),
    'holdout-slice-braid': (('intact', None), ('missing-warp-out', 'warp_out'),
                            ('missing-clasp', 'clasp')),
    'holdout-slice-spire': (('intact', None), ('missing-crown', 'crown'),
                            ('inversion', 'crown')),
    'holdout-slice-prong2': (('intact', None), ('missing-dormant', 'dormant'),
                             ('missing-spur', 'spur')),
    'holdout-slice-confluence2': (('intact', None), ('missing-merge', 'merge_pt'),
                                  ('missing-branch-p', 'branch_p')),
    'holdout-slice-trellis2': (('intact', None), ('missing-mesh-1', 'mesh_1'),
                               ('missing-mesh-2', 'mesh_2')),
    'holdout-slice-trimerge': (('intact', None), ('missing-fold-in', 'fold_in'),
                               ('missing-lane-x', 'lane_x')),
    'holdout-slice-joist2': (('intact', None), ('missing-hone', 'hone'),
                             ('missing-sidecar', 'sidecar')),
}


# ---- C-semantics oracle helpers -------------------------------------------
# These independent oracles never consume C source, disassembly or native
# output; _compile cross-checks them against the retained PE and raises on any
# disagreement, so a wrong oracle fails the build loudly.
def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 2**32 if v >= 2**31 else v


def _cdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return _i32(q if (a < 0) == (b < 0) else -q)


def _cmod(a: int, b: int) -> int:
    return _i32(a - _cdiv(a, b) * b)


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _fold(x: int) -> tuple[int, ...]:
    t = _cmod(x, 50)
    first = _i32(t * 3 + 4)
    middle = _i32(-first - 7) if first < 0 else _i32(_u32(first) ^ 0x11)
    final = _i32(_cdiv(middle, 2)) if middle > 20 else _i32(middle + 100)
    result = _i32(final + 11) if (_u32(x) & 1) else _i32(11 - final)
    return first, middle, final, result


def _sieve(x: int) -> tuple[int, ...]:
    first = _i32(((_u32(x) >> 5) & 0x1FF) - 128)
    middle = _i32(_cdiv(first + 3, 2)) if first >= 0 else _i32(first * 2)
    val = _cmod(_i32(middle * middle), 37)
    final = _i32((-1 if middle < 0 else 1) * val)
    result = _i32(final - 5) if _cmod(x, 3) == 0 else _i32(final + 5)
    return first, middle, final, result


def _branch(x: int) -> tuple[int, ...]:
    low = (x & 0xFF) - 64
    high = ((_u32(x) >> 8) & 0x7F) - 40
    result = _i32(high - low * 2) if (x & 1) else _i32(low * 3 + high)
    return low, high, result


def _diamond(x: int) -> tuple[int, ...]:
    root = _i32(((_u32(x) >> 3) & 0x3FF) - 300)
    left = _i32(root * 2 + 5) if root < 0 else _i32(root - 17)
    right = _i32(_i32(_u32(root) ^ 0x2A) - 11)
    result = _i32(left - right) if (x & 1) else _i32(left + right * 3)
    return root, left, right, result


def _sector(x: int) -> tuple[int, ...]:
    sec_a = _i32((x & 0x7F) - 50)
    sec_b = _i32(((_u32(x) >> 7) & 0x3F) * 2 - 40)
    sec_c = _i32(((_u32(x) >> 13) & 0x1F) ^ 0x1C)
    result = _i32(sec_a + sec_b * 2) if (x & 1) else _i32(sec_a - sec_b)
    return sec_a, sec_b, sec_c, result


def _cascade(x: int) -> tuple[int, ...]:
    s1 = _i32(((_u32(x) >> 2) & 0x7FF) - 500)
    s2 = _i32(s1 + 40) if s1 < 0 else _i32(_u32(s1) ^ 0x55)
    s3 = _cmod(s2, 13)
    s4 = _i32(s3 * 2 - 3) if s3 >= 0 else _i32(7 - s3)
    result = _i32(s4 + 9) if (x & 1) else _i32(s4 - 9)
    return s1, s2, s3, s4, result


def _merge(x: int) -> tuple[int, ...]:
    pa = _i32((x & 0x1FF) - 200)
    pb = _i32(((_u32(x) >> 9) & 0x1FF) - 200)
    merged = _i32(pa + pb * 3)
    result = _i32(merged - 1) if (x & 1) else _i32(merged + 5)
    return pa, pb, merged, result


def _triad(x: int) -> tuple[int, ...]:
    q0 = _i32((x & 0x3F) - 32)
    q1 = _i32(((_u32(x) >> 6) & 0x3F) - 32)
    q2 = _i32(((_u32(x) >> 12) & 0x3F) - 32)
    result = _i32(q0 + q1 - q2) if (x & 1) else _i32(q0 - q1 + q2)
    return q0, q1, q2, result


def _panel(x: int) -> tuple[int, ...]:
    p0 = _i32((x & 0x1F) - 16)
    p1 = _i32(((_u32(x) >> 5) & 0x1F) - 16)
    p2 = _i32(((_u32(x) >> 10) & 0x1F) - 16)
    p3 = _i32(((_u32(x) >> 15) & 0x1F) - 16)
    result = _i32(p0 * 2 + p3) if (x & 1) else _i32(p0 - p3)
    return p0, p1, p2, p3, result


def _confluence(x: int) -> tuple[int, ...]:
    root = _i32(((_u32(x) >> 4) & 0x1FF) - 128)
    larm = _i32(root + 60) if root < 0 else _i32(root * 2 - 9)
    rarm = _i32(_i32(_u32(root) ^ 0x3D) - 7)
    fused = _i32(larm - rarm * 2)
    result = _i32(fused + 3) if (x & 1) else _i32(fused - 6)
    return root, larm, rarm, fused, result


def _trellis(x: int) -> tuple[int, ...]:
    ga = _i32((x & 0xFF) - 128)
    gb = _i32(((_u32(x) >> 8) & 0xFF) - 128)
    gc = _i32(((_u32(x) >> 16) & 0xFF) - 128)
    knit1 = _i32(ga + gb)
    knit2 = _i32(knit1 - gc * 2)
    result = _i32(knit2 + 1) if (x & 1) else _i32(knit2 - 4)
    return ga, gb, gc, knit1, knit2, result


def _cascade2(x: int) -> tuple[int, ...]:
    t1 = _i32(((_u32(x) >> 1) & 0xFFF) - 2048)
    t2 = _cmod(t1, 29)
    t3 = _i32(t2 * 3 + 1) if t2 >= 0 else _i32(t2 - 8)
    t4 = _i32(_i32(_u32(t3) ^ 0x7E) - 20)
    result = _i32(t4 - 2) if (x & 1) else _i32(t4 + 6)
    return t1, t2, t3, t4, result


def _diamond2(x: int) -> tuple[int, ...]:
    core = _i32(((_u32(x) >> 6) & 0x7FF) - 1000)
    wa = _i32(core - 13) if core < 0 else _i32(core * 2)
    wb = _i32(_i32(_u32(core) ^ 0x55) + 4)
    result = _i32(wa + wb) if (x & 1) else _i32(wa - wb * 2)
    return core, wa, wb, result


def _merge2(x: int) -> tuple[int, ...]:
    fx = _i32((x & 0x7F) - 64)
    fy = _i32(((_u32(x) >> 7) & 0x7F) - 64)
    fz = _i32(((_u32(x) >> 14) & 0x7F) - 64)
    blended = _i32(fx + fy - fz)
    result = _i32(blended * 2) if (x & 1) else _i32(blended + 7)
    return fx, fy, fz, blended, result


def _trident(x: int) -> tuple[int, ...]:
    stem = _i32(((_u32(x) >> 5) & 0x3ff) - 500)
    fa = _i32(stem + 25) if stem < 0 else _i32(stem - 11)
    fb = _i32(_i32(_u32(stem) ^ 0x1f) - 3)
    fc = _i32(stem * 2 - 7)
    result = _i32(fa + fb - fc) if (x & 1) else _i32(fa - fb + fc)
    return stem, fa, fb, fc, result


def _prong(x: int) -> tuple[int, ...]:
    base = _i32(((_u32(x) >> 3) & 0x1ff) - 200)
    live = _i32(base * 2) if base < 0 else _i32(base + 30)
    idle = _i32(_i32(_u32(base) ^ 0x44) - 9)
    result = _i32(live + base) if (x & 1) else _i32(live - base * 2)
    return base, live, idle, result


def _joist(x: int) -> tuple[int, ...]:
    intk = _i32((x & 0x1ff) - 256)
    refn = _i32(intk + 15) if intk < 0 else _i32(intk * 2 - 3)
    offs = _i32(((_u32(x) >> 9) & 0x1ff) - 256)
    weld = _i32(refn - offs * 2)
    result = _i32(weld + 5) if (x & 1) else _i32(weld - 8)
    return intk, refn, offs, weld, result


def _braid(x: int) -> tuple[int, ...]:
    warpi = _i32((x & 0xff) - 128)
    warpo = _i32(warpi - 5) if warpi < 0 else _i32(warpi + 7)
    wefti = _i32(((_u32(x) >> 8) & 0xff) - 128)
    wefto = _i32(wefti * 2 - 3)
    clasp = _i32(warpo + wefto)
    result = _i32(clasp + 2) if (x & 1) else _i32(clasp - 9)
    return warpi, warpo, wefti, wefto, clasp, result


def _spire(x: int) -> tuple[int, ...]:
    u1 = _i32(((_u32(x) >> 2) & 0x1fff) - 4096)
    u2 = _cmod(u1, 23)
    u3 = _i32(u2 + 50) if u2 < 0 else _i32(u2 - 12)
    u4 = _i32(_i32(_u32(u3) ^ 0x33) - 5)
    u5 = _i32(u4 * 2) if u4 >= 0 else _i32(u4 - 4)
    result = _i32(u5 + 1) if (x & 1) else _i32(u5 - 7)
    return u1, u2, u3, u4, u5, result


def _prong2(x: int) -> tuple[int, ...]:
    anchor = _i32(((_u32(x) >> 6) & 0x3ff) - 400)
    spur = _i32(anchor + 18) if anchor < 0 else _i32(anchor * 3)
    dorm = _i32(_i32(_u32(anchor) ^ 0x29) + 6)
    result = _i32(spur - anchor) if (x & 1) else _i32(spur + anchor * 2)
    return anchor, spur, dorm, result


def _confluence2(x: int) -> tuple[int, ...]:
    well = _i32(((_u32(x) >> 3) & 0x1ff) - 256)
    bp = _i32(well * 2 - 4) if well < 0 else _i32(well + 11)
    bq = _i32(_i32(_u32(well) ^ 0x52) - 8)
    merge = _i32(bp - bq * 3)
    result = _i32(merge + 5) if (x & 1) else _i32(merge - 2)
    return well, bp, bq, merge, result


def _trellis2(x: int) -> tuple[int, ...]:
    sa = _i32((x & 0x7f) - 64)
    sb = _i32(((_u32(x) >> 7) & 0x7f) - 64)
    sc = _i32(((_u32(x) >> 14) & 0x7f) - 64)
    m1 = _i32(sa * 2 - sb)
    m2 = _i32(m1 + sc * 3)
    result = _i32(m2 - 3) if (x & 1) else _i32(m2 + 6)
    return sa, sb, sc, m1, m2, result


def _trimerge(x: int) -> tuple[int, ...]:
    lx = _i32((x & 0xff) - 128)
    ly = _i32(((_u32(x) >> 8) & 0xff) - 128)
    lz = _i32(((_u32(x) >> 16) & 0xff) - 128)
    fold = _i32(lx - ly + lz * 2)
    result = _i32(fold * 2) if (x & 1) else _i32(fold - 5)
    return lx, ly, lz, fold, result


def _joist2(x: int) -> tuple[int, ...]:
    feed = _i32((x & 0x3ff) - 512)
    hone = _i32(feed - 7) if feed < 0 else _i32(feed * 2 + 1)
    side = _i32(((_u32(x) >> 10) & 0x3ff) - 512)
    rivet = _i32(hone + side * 3)
    result = _i32(rivet - 4) if (x & 1) else _i32(rivet + 9)
    return feed, hone, side, rivet, result


_STAGE_LAYOUT = ('The output holds the returns of stage_first, stage_middle and stage_final, '
                 'in that order. The entry applies its own signed postprocessing.')
_BRANCH_LAYOUT = ('The output holds the returns of limb_low and limb_high, which the entry '
                  'computes independently. The entry applies its own signed postprocessing.')
_DIAMOND_LAYOUT = ('The output holds the returns of root_seed, left_arm and right_arm, in that '
                   'order. left_arm and right_arm each take root_seed\'s return as their input; '
                   'the entry reconverges left_arm and right_arm with its own signed '
                   'postprocessing.')
_SECTOR_LAYOUT = ('The output holds the returns of sector_a, sector_b and sector_c, which the '
                  'entry computes independently. The entry\'s return applies signed '
                  'postprocessing to sector_a and sector_b only; sector_c does not reach it.')
_CASCADE_LAYOUT = ('The output holds the returns of lift, bend, settle and cap, in that order, '
                   'each stage taking the previous stage\'s return as its input. The entry '
                   'applies its own signed postprocessing to cap\'s return.')
_MERGE_LAYOUT = ('The output holds the returns of prod_a and prod_b, then the return of combine, '
                 'which takes both producer returns as its inputs. The entry applies its own '
                 'signed postprocessing to combine\'s return.')
_TRIAD_LAYOUT = ('The output holds the returns of limb_q0, limb_q1 and limb_q2, which the entry '
                 'computes independently. The entry\'s return combines all three limbs with '
                 'signed postprocessing.')
_PANEL_LAYOUT = ('The output holds the returns of panel_0, panel_1, panel_2 and panel_3, which '
                 'the entry computes independently. The entry\'s return applies signed '
                 'postprocessing to panel_0 and panel_3 only; panel_1 and panel_2 do not reach '
                 'it.')
_CONFLUENCE_LAYOUT = ('The output holds the returns of seed, arm_l, arm_r and fuse, in that '
                      'order. arm_l and arm_r each take seed\'s return as their input, and fuse '
                      'takes both arm returns; the entry applies its own signed postprocessing '
                      'to fuse\'s return.')
_TRELLIS_LAYOUT = ('The output holds the returns of gen_a, gen_b, gen_c, then knit_1 and knit_2. '
                   'knit_1 takes gen_a and gen_b; knit_2 takes knit_1\'s return and gen_c. The '
                   'entry applies its own signed postprocessing to knit_2\'s return.')
_CASCADE2_LAYOUT = ('The output holds the returns of prime, twist, grind and seal, in that '
                    'order, each stage taking the previous stage\'s return as its input. The '
                    'entry applies its own signed postprocessing to seal\'s return.')
_DIAMOND2_LAYOUT = ('The output holds the returns of core, wing_a and wing_b, in that order. '
                    'wing_a and wing_b each take core\'s return as their input; the entry '
                    'reconverges wing_a and wing_b with its own signed postprocessing.')
_MERGE2_LAYOUT = ('The output holds the returns of feed_x, feed_y and feed_z, then the return of '
                  'blend, which takes all three feed returns as its inputs. The entry applies '
                  'its own signed postprocessing to blend\'s return.')
_TRIDENT_LAYOUT = ('The output holds the returns of stem, fork_a, fork_b and fork_c, in that '
                   'order. Each fork takes stem\'s return as its input; the entry\'s return '
                   'combines all three forks with signed postprocessing.')
_PRONG_LAYOUT = ('The output holds the returns of base, live_arm and idle_arm, in that order. '
                 'live_arm and idle_arm each take base\'s return as their input, but the entry\'s '
                 'return applies signed postprocessing to base and live_arm only; idle_arm does '
                 'not reach it.')
_JOIST_LAYOUT = ('The output holds the returns of intake, refine, offshoot and weld. refine takes '
                 'intake\'s return; offshoot is computed independently from the input; weld takes '
                 'refine\'s and offshoot\'s returns. The entry applies its own signed '
                 'postprocessing to weld\'s return.')
_BRAID_LAYOUT = ('The output holds the returns of warp_in, warp_out, weft_in, weft_out and clasp. '
                 'warp_out takes warp_in\'s return and weft_out takes weft_in\'s return (two '
                 'independent chains); clasp takes both chain ends. The entry applies its own '
                 'signed postprocessing to clasp\'s return.')
_SPIRE_LAYOUT = ('The output holds the returns of rise, veer, thin, press and crown, in that '
                 'order, each stage taking the previous stage\'s return as its input. The entry '
                 'applies its own signed postprocessing to crown\'s return.')
_PRONG2_LAYOUT = ('The output holds the returns of anchor, spur and dormant, in that order. spur '
                  'and dormant each take anchor\'s return as their input, but the entry\'s return '
                  'applies signed postprocessing to anchor and spur only; dormant does not reach '
                  'it.')
_CONFLUENCE2_LAYOUT = ('The output holds the returns of wellspring, branch_p, branch_q and '
                       'merge_pt, in that order. branch_p and branch_q each take wellspring\'s '
                       'return, and merge_pt takes both branch returns; the entry applies its own '
                       'signed postprocessing to merge_pt\'s return.')
_TRELLIS2_LAYOUT = ('The output holds the returns of src_a, src_b, src_c, then mesh_1 and mesh_2. '
                    'mesh_1 takes src_a and src_b; mesh_2 takes mesh_1\'s return and src_c. The '
                    'entry applies its own signed postprocessing to mesh_2\'s return.')
_TRIMERGE_LAYOUT = ('The output holds the returns of lane_x, lane_y and lane_z, then the return of '
                    'fold_in, which takes all three lane returns as its inputs. The entry applies '
                    'its own signed postprocessing to fold_in\'s return.')
_JOIST2_LAYOUT = ('The output holds the returns of feeder, hone, sidecar and rivet. hone takes '
                  'feeder\'s return; sidecar is computed independently from the input; rivet takes '
                  'hone\'s and sidecar\'s returns. The entry applies its own signed postprocessing '
                  'to rivet\'s return.')
HOLDOUT_FIXTURES = (
    _Fixture('holdout-slice-fold', 'holdout', 'O1', _STAGES,
             (-50, -1, 0, 7, 40), (-3, 13, 99), _STAGE_WIRE, _STAGE_LAYOUT, _fold,
             facts=_STAGE_SPEC),
    _Fixture('holdout-slice-sieve', 'holdout', 'O2', _STAGES,
             (-256, -1, 0, 9, 300), (-7, 2, 64), _STAGE_WIRE, _STAGE_LAYOUT, _sieve,
             facts=_STAGE_SPEC),
    _Fixture('holdout-slice-branch', 'holdout', 'O2', ('limb_low', 'limb_high'),
             (-256, -1, 0, 5, 200), (-30, 17, 64), _BRANCH_WIRE, _BRANCH_LAYOUT, _branch,
             facts=_BRANCH_SPEC),
    _Fixture('holdout-slice-diamond', 'holdout', 'O1', ('root_seed', 'left_arm', 'right_arm'),
             (-5000, -1, 0, 42, 9000), (-77, 256, 3), _DIAMOND_WIRE, _DIAMOND_LAYOUT, _diamond,
             facts=_DIAMOND_SPEC),
    _Fixture('holdout-slice-sector', 'holdout', 'O2', ('sector_a', 'sector_b', 'sector_c'),
             (-256, -1, 0, 137, 50000), (-1000, 777, 64), _SECTOR_WIRE, _SECTOR_LAYOUT, _sector,
             facts=_SECTOR_SPEC),
    _Fixture('holdout-slice-cascade', 'holdout', 'O2', ('lift', 'bend', 'settle', 'cap'),
             (-9000, -1, 0, 88, 70000), (-321, 1024, 15), _CASCADE_WIRE, _CASCADE_LAYOUT, _cascade,
             facts=_CASCADE_SPEC),
    _Fixture('holdout-slice-merge', 'holdout', 'O1', ('prod_a', 'prod_b', 'combine'),
             (-512, -1, 0, 201, 100000), (-888, 333, 50), _MERGE_WIRE, _MERGE_LAYOUT, _merge,
             facts=_MERGE_SPEC),
    _Fixture('holdout-slice-triad', 'holdout', 'O1', ('limb_q0', 'limb_q1', 'limb_q2'),
             (-4096, -1, 0, 73, 40000), (-123, 500, 9), _TRIAD_WIRE, _TRIAD_LAYOUT, _triad,
             facts=_TRIAD_SPEC),
    _Fixture('holdout-slice-panel', 'holdout', 'O2',
             ('panel_0', 'panel_1', 'panel_2', 'panel_3'),
             (-100000, -1, 0, 555, 900000), (-7777, 4096, 21), _PANEL_WIRE, _PANEL_LAYOUT, _panel,
             facts=_PANEL_SPEC),
    _Fixture('holdout-slice-confluence', 'holdout', 'O1',
             ('seed', 'arm_l', 'arm_r', 'fuse'),
             (-8000, -1, 0, 55, 60000), (-404, 2048, 19), _CONFLUENCE_WIRE, _CONFLUENCE_LAYOUT,
             _confluence, facts=_CONFLUENCE_SPEC),
    _Fixture('holdout-slice-trellis', 'holdout', 'O2',
             ('gen_a', 'gen_b', 'gen_c', 'knit_1', 'knit_2'),
             (-200000, -1, 0, 321, 1500000), (-9091, 65536, 33), _TRELLIS_WIRE, _TRELLIS_LAYOUT,
             _trellis, facts=_TRELLIS_SPEC),
    _Fixture('holdout-slice-cascade2', 'holdout', 'O1', ('prime', 'twist', 'grind', 'seal'),
             (-12000, -1, 0, 144, 90000), (-511, 4096, 27), _CASCADE2_WIRE, _CASCADE2_LAYOUT,
             _cascade2, facts=_CASCADE2_SPEC),
    _Fixture('holdout-slice-diamond2', 'holdout', 'O2', ('core', 'wing_a', 'wing_b'),
             (-70000, -1, 0, 208, 800000), (-2222, 8192, 41), _DIAMOND2_WIRE, _DIAMOND2_LAYOUT,
             _diamond2, facts=_DIAMOND2_SPEC),
    _Fixture('holdout-slice-merge2', 'holdout', 'O1', ('feed_x', 'feed_y', 'feed_z', 'blend'),
             (-30000, -1, 0, 411, 700000), (-6543, 16384, 12), _MERGE2_WIRE, _MERGE2_LAYOUT,
             _merge2, facts=_MERGE2_SPEC),
    _Fixture('holdout-slice-trident', 'holdout', 'O2', ('stem', 'fork_a', 'fork_b', 'fork_c'),
             (-6000, -1, 0, 99, 65000), (-350, 1024, 23), _TRIDENT_WIRE, _TRIDENT_LAYOUT,
             _trident, facts=_TRIDENT_SPEC),
    _Fixture('holdout-slice-prong', 'holdout', 'O1', ('base', 'live_arm', 'idle_arm'),
             (-4000, -1, 0, 66, 40000), (-205, 512, 17), _PRONG_WIRE, _PRONG_LAYOUT,
             _prong, facts=_PRONG_SPEC),
    _Fixture('holdout-slice-joist', 'holdout', 'O2', ('intake', 'refine', 'offshoot', 'weld'),
             (-800, -1, 0, 333, 200000), (-777, 256, 44), _JOIST_WIRE, _JOIST_LAYOUT,
             _joist, facts=_JOIST_SPEC),
    _Fixture('holdout-slice-braid', 'holdout', 'O1',
             ('warp_in', 'warp_out', 'weft_in', 'weft_out', 'clasp'),
             (-40000, -1, 0, 129, 500000), (-3003, 32768, 55), _BRAID_WIRE, _BRAID_LAYOUT,
             _braid, facts=_BRAID_SPEC),
    _Fixture('holdout-slice-spire', 'holdout', 'O2', ('rise', 'veer', 'thin', 'press', 'crown'),
             (-50000, -1, 0, 250, 600000), (-1234, 16384, 29), _SPIRE_WIRE, _SPIRE_LAYOUT,
             _spire, facts=_SPIRE_SPEC),
    _Fixture('holdout-slice-prong2', 'holdout', 'O2', ('anchor', 'spur', 'dormant'),
             (-5000, -1, 0, 77, 55000), (-310, 1024, 19), _PRONG2_WIRE, _PRONG2_LAYOUT,
             _prong2, facts=_PRONG2_SPEC),
    _Fixture('holdout-slice-confluence2', 'holdout', 'O1',
             ('wellspring', 'branch_p', 'branch_q', 'merge_pt'),
             (-3000, -1, 0, 88, 45000), (-256, 512, 31), _CONFLUENCE2_WIRE, _CONFLUENCE2_LAYOUT,
             _confluence2, facts=_CONFLUENCE2_SPEC),
    _Fixture('holdout-slice-trellis2', 'holdout', 'O2',
             ('src_a', 'src_b', 'src_c', 'mesh_1', 'mesh_2'),
             (-60000, -1, 0, 222, 900000), (-4567, 32768, 13), _TRELLIS2_WIRE, _TRELLIS2_LAYOUT,
             _trellis2, facts=_TRELLIS2_SPEC),
    _Fixture('holdout-slice-trimerge', 'holdout', 'O1', ('lane_x', 'lane_y', 'lane_z', 'fold_in'),
             (-90000, -1, 0, 175, 1200000), (-8800, 65536, 47), _TRIMERGE_WIRE, _TRIMERGE_LAYOUT,
             _trimerge, facts=_TRIMERGE_SPEC),
    _Fixture('holdout-slice-joist2', 'holdout', 'O2', ('feeder', 'hone', 'sidecar', 'rivet'),
             (-20000, -1, 0, 301, 300000), (-999, 1024, 22), _JOIST2_WIRE, _JOIST2_LAYOUT,
             _joist2, facts=_JOIST2_SPEC),
)


def _overclaim_all(answer: Answer) -> Answer:
    """Guess a concrete value for every abstention: the overclaiming baseline."""
    paths = [path.model_copy(update={'claims': [
        claim.model_copy(update={'value': 12345, 'mode': 'inferred', 'gap': None})
        if claim.mode == 'unknown' else claim for claim in path.claims]})
        for path in answer.paths]
    return answer.model_copy(update={'paths': paths})


def _abstain_all(answer: Answer, withheld: tuple[str, ...]) -> Answer:
    """Mark every slot unknown: the over-abstention baseline a verifier that taints
    every output of a withheld body would produce."""
    fallback = withheld[0] if withheld else None
    paths = [path.model_copy(update={'claims': [
        claim.model_copy(update={'value': None, 'mode': 'unknown', 'gap': claim.gap or fallback})
        for claim in path.claims]})
        for path in answer.paths]
    return answer.model_copy(update={'paths': paths})


def _discrimination(views: list) -> list[dict]:
    """Prove each view carries model-value signal and resists the trivial baselines.

    Classified by content, not view name: intact (no body withheld), recover (a body
    withheld yet every slot stays determinable) and abstain (a body withheld leaving
    some slot undetermined). An abstain view must also leave at least one slot still
    answerable, or it is a no-signal task the pure verifier already handles for free.
    Over-abstention must fail every view; overclaiming must be penalised on every
    abstain view. The reference scores exact by the caller's prior check."""
    stats = []
    for case in views:
        ref = case.reference
        part = score_case(case, ref)['partial']
        unknown, preserved = part.get('unknown_total', 0), part.get('known_partial_total', 0)
        withheld = tuple(case.task.withheld)
        kind = 'intact' if not withheld else ('abstain' if unknown else 'recover')
        abstain = score_case(case, _abstain_all(ref, withheld))
        if abstain['exact']:
            raise ValueError(f'{case.task.id}: over-abstention is not distinguished from the '
                             'reference; the view carries no model-value signal.')
        over_penalty = 0
        if kind == 'abstain':
            if not preserved:
                raise ValueError(f'{case.task.id}: every slot abstains; no slot is preserved, '
                                 'so selective recovery is not tested.')
            over = score_case(case, _overclaim_all(ref))
            over_penalty = over['failure_categories'].get('missing_evidence_overclaiming', 0)
            if over['exact'] or not over_penalty:
                raise ValueError(f'{case.task.id}: overclaiming a withheld slot was not penalised.')
        stats.append({'view': case.view, 'kind': kind, 'unknown': unknown,
                      'preserved': preserved, 'abstain_exact': abstain['exact'],
                      'overclaim_penalty': over_penalty})
    return stats


def _jaccard(a: frozenset, b: frozenset) -> float:
    common = len(a & b)
    union = len(a) + len(b) - common
    return common / union if union else 0.0


def _intra_holdout(cases: list) -> dict:
    """Near-duplicate check among the holdout families themselves. The shared
    check_split_leakage only compares across splits, and every holdout case sits in
    the one holdout split, so family-vs-family similarity would otherwise go
    unchecked as the suite scales. Guards both source and normalised task shape."""
    sources = {fx.family: _shingles(_source((_SOURCE / f'{fx.family}.c').read_text()))
               for fx in HOLDOUT_FIXTURES}
    families, source_max = list(sources), 0.0
    for i, a in enumerate(families):
        for b in families[:i]:
            j = _jaccard(sources[a], sources[b])
            if j >= _GROUP_NEAR:
                raise ValueError(f'Holdout families {a} and {b} are source '
                                 f'near-duplicates (Jaccard {round(j, 4)}).')
            source_max = max(source_max, j)
    shapes = [(c.family, c.task.id, _shingles(_task_shape(c.task))) for c in cases]
    shape_max = 0.0
    for i, (fam, tid, sh) in enumerate(shapes):
        for ofam, otid, osh in shapes[:i]:
            if fam == ofam:
                continue
            j = _jaccard(sh, osh)
            if j >= _GROUP_NEAR:
                raise ValueError(f'Holdout tasks {otid} and {tid} are shape '
                                 f'near-duplicates (Jaccard {round(j, 4)}).')
            shape_max = max(shape_max, j)
    return {'source_jaccard_max': round(source_max, 4),
            'task_shape_jaccard_max': round(shape_max, 4)}


def _source_contamination() -> list[dict]:
    """Max source-shingle Jaccard of each holdout fixture against every shipped one."""
    mine = {fx.family: _source((_SOURCE / f'{fx.family}.c').read_text())
            for fx in HOLDOUT_FIXTURES}
    mine_shingles = {name: _shingles(tokens) for name, tokens in mine.items()}
    rows = []
    for family, shingles in mine_shingles.items():
        worst = {'family': family, 'against': None, 'jaccard': 0.0}
        for path in sorted(_SOURCE.glob('*.c')):
            if path.stem in mine:
                continue
            other = _shingles(_source(path.read_text()))
            common = len(shingles & other)
            union = len(shingles) + len(other) - common
            jaccard = common / union if union else 0.0
            if jaccard > worst['jaccard']:
                worst = {'family': family, 'against': path.stem, 'jaccard': round(jaccard, 4)}
        rows.append(worst)
    return rows


def freeze_holdout(output: Path) -> dict:
    """Compile, check and freeze the self-written C holdout; keys stay in data/."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    gcc, objdump = _native_tools()
    driver = (_SOURCE / 'driver.h').read_bytes()
    with TemporaryDirectory(prefix='holdout-', dir=output.parent) as tmp:
        root = Path(tmp)
        toolchain = _toolchain(gcc, objdump, root)
        build = root / 'build'
        build.mkdir()
        built, cases, family_stats = [], [], []
        for fixture in HOLDOUT_FIXTURES:
            listing, observations, manifest = _compile(
                gcc, objdump, build / fixture.family, fixture, toolchain, driver)
            built.append((fixture, listing, observations, manifest))
        for fixture, listing, observations, manifest in built:
            family_views = _VIEWS[fixture.family]
            views = [_case(fixture, listing, observations, toolchain, fixture.inputs, view, withheld)
                     for view, withheld in family_views]
            for case in views:
                if not score_case(case, case.reference)['exact']:
                    raise ValueError(f'{case.task.id}: reference fails scoring.')
            discrimination = _discrimination(views)
            if not any(row['kind'] == 'abstain' for row in discrimination):
                raise ValueError(f'{fixture.family}: no view withholds a body into an abstention.')
            cases.extend(views)
            family_stats.append({
                'family': fixture.family, 'optimization': fixture.optimization,
                'binary_sha256': manifest['binary_sha256'], 'discrimination': discrimination,
                'inputs': list(fixture.inputs), 'views': [v for v, _ in family_views],
                'slots': [slot.id for slot in views[0].task.slots],
            })
        contamination = _source_contamination()
        for row in contamination:
            if row['jaccard'] >= _GROUP_NEAR:
                raise ValueError(f'{row["family"]}: source near-duplicate of shipped '
                                 f'{row["against"]} (Jaccard {row["jaccard"]}).')
        intra_holdout = _intra_holdout(cases)
        leakage = check_split_leakage(
            {split: (cases if split == 'holdout' else []) for split in SPLITS},
            sources={'holdout': {fx.family: (_SOURCE / f'{fx.family}.c').read_text()
                                 for fx in HOLDOUT_FIXTURES}})
        suite = root / 'suite'
        for split in SPLITS:
            (suite / split).mkdir(parents=True)
            rows = cases if split == 'holdout' else []
            (suite / split / 'tasks.jsonl').write_bytes(_rows(c.task.model_dump() for c in rows))
            (suite / split / 'key.jsonl').write_bytes(_rows(
                {'id': c.task.id, **c.model_dump(exclude={'task'})} for c in rows))
        for fixture, _listing, _obs, _manifest in built:
            dest = suite / 'artifacts' / 'holdout' / fixture.family
            dest.mkdir(parents=True)
            for name in ('fixture.c', 'disassembly.txt', 'observations.json'):
                (dest / name).write_bytes((build / fixture.family / name).read_bytes())
        files = {p.relative_to(suite).as_posix(): _sha(p.read_bytes())
                 for p in sorted(suite.rglob('*')) if p.is_file()}
        kinds = Counter(row['kind'] for fam in family_stats for row in fam['discrimination'])
        manifest = {
            'format': 1, 'protocol': PROTOCOL, 'toolchain': toolchain,
            'families': family_stats,
            'views': sorted({v for views in _VIEWS.values() for v, _ in views}),
            'task_count': len(cases), 'source_contamination': contamination,
            'intra_holdout_near_duplicate': intra_holdout,
            'near_duplicate_jaccard_threshold': _GROUP_NEAR, 'leakage': leakage,
            'discrimination': {
                'view_kinds': dict(sorted(kinds.items())),
                'baselines_score_zero': 'over-abstention and overclaiming both fail every '
                'abstain view; the reference alone scores exact.',
            },
            'files': files, 'challenge': _sha(encoded(files)),
        }
        write_new_json(suite / 'manifest.json', manifest)
        suite.rename(output)
    return {k: v for k, v in manifest.items() if k != 'files'}
