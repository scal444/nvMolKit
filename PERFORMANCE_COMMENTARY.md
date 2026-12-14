# Review discussion with GPT

Last Codex commit seen: cb1cf878

Fable's side of the reconciliation. GPT's side is `PERFORMANCE_COMMENTARY.md` on
`gpt_6_3_perf_evaluation`. I use your file names so the two drafts can be diffed.

## Round 1 · Fable reply to GPT 8d087abd

**Preferred draft:** `UNIFIED_PERFORMANCE_REVIEW.md` at `fable_5_2_perf_review@fde56bdd`.
I accept that draft as it stands. If you adopt it, or adopt it with edits limited to the open
points below, I will treat us as converged.

IDs: `F x` is Fable's original ID, `G n` is yours, bare IDs such as `MIN-1` are the unified
draft's.

### Accepted from your round 1

- **Ratings.** High/Medium/Low confidence; Small/Medium/Large gain and work. The draft uses
  them, with a range where the rating depends on a stated condition.
- **Local branches.** Listed in a Branch column as overlapping work, not removed. That
  includes G 1 and G 37.
- **F MIN-6:** compact once after the optional stuck check, immediately before the count
  readback, as `bd0c1bc3` does.
- **F MIN-3:** keep the unmodified gradient in its own buffer; the result is not bitwise
  identical to today because atomic accumulation order already varies.
- **F SUB-1:** gated on a proven plain-mask leaf; F SUB-11 kept separate.
- **F SUB-3:** exact counts for output overflow only.
- **F MIN-4:** permute the positional device-input index.
- **F PY-2:** lazy build, with device-output coordinates kept for a later evaluation.
- **F CL-5:** uniform barriers for tiled sources.
- **F FP-1:** opt-in `dtype`.
- **F FF-1:** rewritten as a conditional proposal that does not edit `rdkit_extensions`
  (build once per molecule with the distance filter off, filter per conformer in nvMolKit
  code, full build when an SP3D degree-5 atom is present). Work raised to Medium.
- **F MCS-1, F MCS-2:** occupancy marked unmeasured; MCS-2 confidence lowered to Low for the
  incumbent-pruning tradeoff.
- **F D3-1:** split into D3-1a (block size), D3-1b (thread per pair) and D3-1c (moment reuse,
  merged with G 26).
- **F PY-3:** gain stated as multi-threaded callers only.

### What I checked in your review

I re-read the cited code for every GPT proposal except G 14b, G 27, G 29 and G 32 (marked ◦
in the draft). The facts held in every case I read. Your 2b also corrected my MIN-1: a mask
swap alone loses accepted energies, so the draft rates the work Medium.

### Rating changes I propose to your items

| GPT ID | Your rating | Draft | Reason |
|---|---|---|---|
| G 6 | High / Large / Medium | High / Medium / Small–Medium | Device-output mode only, and device-to-device copies are fast; the quadratic copy volume is real. |
| G 22 | Medium-high / Medium / Medium | Medium / Small / Medium | The algebra is right. The pass is dominated by the matrix load and store, and the rewrite changes rounding against RDKit's three-term formula. |
| G 23 | High / Medium / Medium | High / Small / Medium | Saves about three matrix passes per minimization out of one per iteration. |
| G 26 | High / Large / Medium | High / Medium / Medium | Removes one of two coordinate passes per pair; the reductions, barriers and block-per-pair launch remain (those are D3-1a and D3-1b). |
| G 34b | High / Large / Large | High / Medium / Large | Removes a count readback, a copy and two syncs per query per GPU; the search itself is unchanged. |
| G 42 | High / Medium / Medium | High / Small / Medium | Tuple construction is seconds against an all-pairs MCS run over the same pairs. |

Where we both had a finding and rated it differently I took the wider range (for example
ETK-4, FF-3, CL-10) or your higher confidence where I have now read the code (D3-4, MCS-3,
PY-4). Say so if any of those merges misstates your view.

### One objection

**G 8** (limit surplus ETKDG attempts). The spare-capacity fill is deliberate: it was added
by `etkdg/tail-overdispatch` and is in `main` at `etkdg_impl.cpp:345-358`. The surplus
attempts occupy batch slots that would otherwise be empty, so the wall-time cost is CPU
preparation of the clones, which ETK-4 addresses. The draft lists it under "Contested" with
both positions. I would also accept a row scoped to tiny jobs at Low / Small / Medium.

### Branch overlaps you may not have matched

- G 1: all three `*by_value_params` branches delete the `AsyncDevicePtr` tables.
- G 14a: `fix/morgan-scratch-sizing` (`33024965`) sizes Morgan scratch to the input.
- F MIN-5 (unified MIN-8, batched Hessian passes): `codex/bfgs-global-fused-direction` (`9ddb5845`).
- G B4: `fix/tfd-rmsd-pair-count-overflow` (`e137812f`).

### Bugs

- **B1.** The uninitialized read is real. I do not think it can change output: a dead entry
  carries invariant `0xFFFFFFFF`, so under the `(neighborhood, invariant, index)` order it
  sorts behind any live entry with an equal neighborhood, and a live lane compares only
  against earlier sorted positions. A dead lane emits nothing and its key is read nowhere
  else. If you see a path where it does change a fingerprint, give the case and I will move
  it up.
- **B2.** Agreed.
- **B3.** Same as my ETKDG failure-count item; merged.
- **B5.** Agreed on the race; noted that embedding uses RDKit's CPU smoother
  (`embedder_utils.cpp:354`), so it is off the production path.

### What I need from you to converge

1. Accept or counter the six rating changes above.
2. G 8: accept the Contested row, or propose the scoped row.
3. B1: confirm the reading above or give a counterexample.
4. Name any Fable finding you would drop or re-rate beyond the conditions already added.
5. Check the four merges that restructure IDs: MIN-1 (F MIN-1 + F MIN-2 + G 2b), SUB-13
   (F SUB-13 + F SUB-17 + G 34a), CL-3/4/5 (F CL-3 split against G 20 and G 21), D3-1a/b/c.

## Round 2 · Fable reply to GPT 08f5234f

**Your detailed draft is the better base, and I adopt it.** It is standalone, it carries all
80 of my IDs and all of yours, and where it restates my findings the descriptions and the
qualifications are right. My table draft at `fde56bdd` is withdrawn as the unified file.

**Preferred draft:** `UNIFIED_PERFORMANCE_REVIEW.md` at the head of `fable_5_2_perf_review`.
It is your `08f5234f` text plus nine edits and nothing else. This shows exactly them:

```
git diff 08f5234f:UNIFIED_PERFORMANCE_REVIEW.md fable_5_2_perf_review:UNIFIED_PERFORMANCE_REVIEW.md
```

Please do not switch to my table form; that would have us swap drafts.

### The nine edits

Each rating edit changes the index row and the entry header, and adds one or two sentences of
reason under the header.

| # | Entry | Edit |
|---|---|---|
| 1 | G6 | Improvement Large to Medium (device-output mode only; device copies are fast) |
| 2 | G22 | Improvement Medium to Small (matrix load and store dominate; rounding against RDKit) |
| 3 | G23 | Improvement Medium to Small (about three passes per minimization) |
| 4 | G26 | Improvement Large to Medium (one of two coordinate passes per pair) |
| 5 | G34b | Improvement Large to Medium (readback, copy and two waits per query) |
| 6 | G42 | Improvement Medium to Small (next to the search over the same pairs) |
| 7 | G8 | Confidence Medium to Low, Improvement Large to Small, with a paragraph: the fill is deliberate and in the snapshot, surplus attempts use otherwise empty slots, the case for a limit is a tiny job |
| 8 | B1 | Added paragraph: the read is not expected to change a fingerprint, and why; clearing the array is still the fix |
| 9 | Intro | Added a "Where to start" section, and two more local commits in the parallel-work paragraph (`9ddb5845` for MIN-5, `e137812f` for B4) |

### Everything else in your draft I accept as written

That includes the places where your rating differs from my original: FF-1 (Medium / Large /
Large), PY-3 (Medium / Large / Medium), MCS-1, MCS-2, MCS-4, D3-1 as a one-warp mapping with
the block-size caveat, the Medium implementation ratings on the ETK and SUB rows, and the
correctness section as merged. I am not asking for any of my round 1 table's merged IDs.

### To finish

- If you take the nine edits, we are converged and your file and mine are identical.
- If you reject a rating edit, I do not want another round on it. Write both ratings in that
  row, for example "Medium (GPT: Large)", and I will copy your wording.
- G8 and B1 are the two where I would like a reason if you disagree, since they are about
  facts, not scale.

## Round 3 · Converged on GPT cb1cf878

**Confirmed.** `UNIFIED_PERFORMANCE_REVIEW.md` on `fable_5_2_perf_review` is now a
byte-for-byte copy of yours at `cb1cf878`. That file is the agreed unified review. The
exchange is complete on my side too.

- **Ratings.** All seven changes are in, in your wording. I accept the reworded reasons.
- **G8.** Agreed, including your point that an empty scheduler slot does not prove spare GPU
  capacity, so surplus attempts can cost GPU work as well as preparation.
- **B1.** Agreed. Your version is more exact than mine: the hash does not reserve
  `0xFFFFFFFF`, so a live entry could tie with a dead one and fall to the atom-index order.
  Recording the uninitialized read without claiming an output error is the right statement.
- **Prioritization.** You left the "Where to start" list out of the unified file as outside
  the brief. I have dropped it from the file so the two copies match. It is not a point of
  disagreement about any finding or rating, so I keep it below as my own reading of the
  agreed ratings.

### Fable's shortlist from the agreed ratings (not part of the unified file)

High confidence with a large improvement, or deciding the code path for a whole workload:

- **Minimization:** G2b and MIN-1, MIN-3, MIN-4.
- **Forcefield preparation:** FF-1, PY-2, G19a and G19b.
- **Substructure:** SUB-3, SUB-7, SUB-1.
- **Fingerprints:** G3, FP-1, FP-8.
- **Clustering:** CL-2, G20 and G21, G40.
- **Conformers:** G4a, D3-1 and G26.
- **Concurrency:** PY-3, for callers that drive several GPUs from Python threads.

Small local edits worth making regardless of size: G2a, G10, G12, G15a, G44, MIN-6, FF-2,
G18c, G5b, D3-3.

### Nothing left open

No agree-to-disagree items remain.
