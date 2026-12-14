# nvMolKit performance review

Reviewed: upstream `main` at `ef273e88` ("Remove the VF2 substructure backend (#477)").

Method: source inspection only. Nothing was built, run, profiled or measured, so every
statement about the size of a gain is a judgement from reading the code.

Scope: all of `src/` and `nvmolkit/` (C++ bindings and Python), except `rdkit_extensions/`
(kept near upstream) and `src/symmetric_eigensolver.*`. Tests and benchmarks were read only
to understand workloads and routing.

Work already on unmerged performance branches was excluded (see [Excluded](#excluded-already-in-flight)).

## Labels

Every finding carries three labels.

**Confidence** — how sure I am that the change makes the affected path faster.

| Value | Meaning |
|---|---|
| High | The waste is visible in the source and the fix removes it. |
| Medium | The mechanism is real; whether it shows up in wall time depends on something the source does not tell (convergence spread, match rates, compute-bound vs. memory-bound). |
| Low | Plausible, but needs SASS or a profile before investing. |

**Improvement** — expected effect on the wall time of the affected API, for the workload named in the finding.

| Value | Meaning |
|---|---|
| Large | Plausibly 1.5x or more, or removes a term that dominates that workload. |
| Medium | Roughly 10-50%. |
| Small | Under about 10%. |

**Implementation** — size of the change.

| Value | Meaning |
|---|---|
| One-liner | About ten lines or fewer at one site. |
| Local | One file or component, no interface change. |
| Moderate | Several files, or an internal interface or contract changes. |
| Major | Restructures a kernel or a pipeline. |

A finding marked † was reported by an area reviewer and not re-read line by line by the lead
reviewer. Every other finding had its cited code re-read against the snapshot.

## Where to start

Three patterns account for most of the value:

1. **The batched minimizer does force-field work for systems that are already finished**
   (MIN-1, MIN-2, MIN-3). Three area reviewers found this independently.
2. **One large molecule decides the code path for a whole batch**
   (MIN-4, ETK-3, SUB-2).
3. **Per-molecule host work is repeated per conformer**
   (FF-1, FF-2, FF-3, ETK-4, PY-1).

One-liners with high confidence: MIN-6, MIN-7, MIN-8, FF-2, FF-3, ETK-1, FP-3, D3-3.

## Index

| ID | Finding | Confidence | Improvement | Implementation |
|---|---|---|---|---|
| MIN-1 | Batched BFGS/FIRE evaluate the force field for converged systems | High | Large | Local |
| MIN-2 | Batched BFGS line search re-evaluates the whole batch every round | Medium | Medium | Local |
| MIN-3 | FIRE batched computes a second gradient at unchanged positions | High | Large | Local |
| MIN-4 | MMFF backend is chosen per batch and batches are cut in input order | Medium | Large | Local |
| MIN-5 | Batched inverse-Hessian update makes 2-3 read passes † | Medium | Medium | Major |
| MIN-6 | FIRE compacts the active list every iteration, reads the count every 8th | High | Small | One-liner |
| MIN-7 | First line-search count each BFGS iteration can never end the loop | High | Small | One-liner |
| MIN-8 | Inverse Hessian zero-filled twice per call; `resize` copies discarded data | High | Small | One-liner |
| FF-1 | UFF rebuilds the whole force field per conformer | High | Large | Local |
| FF-2 | UFF batch flattening reallocates quadratically | High | Medium | One-liner |
| FF-3 | Full term set copied per conformer with nothing to customize | High | Small | One-liner |
| FF-4 | Term tables replicated per conformer with batch-global indices | Medium | Medium | Major |
| FF-5 | DG flattening: per-add exact `reserve` defeats geometric growth | Medium | Small | One-liner |
| ETK-1 | Preprocessing uses a static schedule over a size-sorted array | High | Medium | One-liner |
| ETK-2 | O(N²) scan maps sorted molecules back to input order (device output) | High | Small to Large | Local |
| ETK-3 | Retries of large molecules ride in small-molecule batches | Medium | Large | Local |
| ETK-4 | `EmbedArgs` deep-copied for every conformer attempt | High | Small | Local |
| ETK-5 | DG term tables uploaded twice per batch | High | Small | Local |
| ETK-6 | DG stage restarts every active system when any one is unconverged | Medium | Small | Local |
| ETK-7 | Force-field terms built serially on dispatch threads; caches never evicted | Medium | Small to Medium | Local |
| ETK-8 | Eigen-path coordinate generation: per-attempt temporaries, pageable upload | Medium | Medium | Local |
| ETK-9 | RMS pruning: serial symmetry matching; kernel recomputes per symmetry map | Medium | Small to Medium | Local |
| ETK-10 | Preprocessing and GPU phases never overlap | Medium | Medium to Large | Major |
| SUB-1 | AND-only label fast path is unreachable | High | Medium | Local |
| SUB-2 | Kernel tier chosen from the largest molecule in the batch or library | Medium | Medium to Large | Moderate |
| SUB-3 | Unlimited-match overflow falls back to serial RDKit | High | Large | Local to Moderate |
| SUB-4 | Match results: heap vector per match, then CSR rebuild under the GIL | High | Medium | Local to Major |
| SUB-5 | `uniquify` is a serial, allocation-heavy host pass | High | Medium | Local |
| SUB-6 | `SubstructLibrary` pinned pool is smaller than its executor count | Medium | Small to Medium | One-liner |
| SUB-7 | Recursive-SMARTS library queries discard the fingerprint screen | High | Large | Moderate |
| SUB-8 | Recursive sub-patterns deduplicated per query only | Medium | Medium | Moderate |
| SUB-9 | Dense worst-case match buffer transferred and pinned per call | Medium | Small to Medium | Local to Moderate |
| SUB-10 | Each target is walked twice by RDKit accessors before upload | Medium | Small to Medium | Local |
| SUB-11 | Label matrix is a separate block-per-pair kernel with a global round trip | Medium | Medium to Large | Major |
| SUB-12 | Library matches its RDKit-only molecules serially per query | Medium | Small | Local |
| SUB-13 | `hasMatch` / `maxResults` search every candidate before truncating † | Medium | Large | Moderate |
| SUB-14 | Lanes do not stop when another lane has satisfied the match limit | Low | Small | Local |
| SUB-15 | Dead per-mini-batch transfers † | High | Small | One-liner |
| SUB-16 | DFS setup: byte-wise bond decode; always-128-bit depth bitset † | Low | Small | Local |
| SUB-17 | Library result built one Python element at a time † | High | Small | Local |
| MCS-1 | 16 warp-groups per pair limit resident pairs per SM | Medium | Large | One-liner to Local |
| MCS-2 | Stage 2 re-proves failures that monotonicity already implies | Medium | Medium | Local |
| MCS-3 | Host preprocessing is per pair, mostly serial, bit at a time | Medium | Medium | Local to Major |
| MCS-4 | Seed-queue slab sized per pair in the launch, not per resident block | Medium | Small to Medium | Local |
| MCS-5 | Two small trims on the per-child path † | High | Small | One-liner |
| MCS-6 | DFS inner loop: stack top in local memory, extra dependent load † | Low | Small | Local |
| MCS-7 | Shared block state larger than needed † | Low | Small to Medium | Local to Moderate |
| FP-1 | Cross-similarity stores float64 that carries float32 precision | High | Large | Moderate |
| FP-2 | N×M host result zero-filled first; one-shot path copies to pageable memory | High | Medium | Local |
| FP-3 | Morgan dedup scans a slab that is never written; dead atoms still scan | High | Medium | One-liner |
| FP-4 | Morgan in-round dedup scans all earlier sorted positions | High | Small to Medium | Local |
| FP-5 | Tanimoto/cosine recompute the union per pair with extra tensor ops | Medium | Medium | Local |
| FP-6 | kNN tile load: runtime divide and modulo per word | Medium | Small to Medium | One-liner |
| FP-7 | Morgan CPU worker walks every molecule's atoms twice † | Medium | Small to Medium | Local |
| FP-8 | `pack_fingerprint` / `unpack_fingerprint` build int64 temporaries † | High | Medium | Local |
| FP-9 | Morgan seen-neighborhood scratch belongs in shared memory † | Medium | Small to Medium | Moderate |
| FP-10 | Morgan CPU: worst-case fill of pinned batch buffers per batch † | Medium | Small | Local |
| FP-11 | kNN scoring uses scalar popcount where tensor tiles exist † | Low | Large | Major |
| FP-12 | Bit-by-bit `FlatBitVect` / `ExplicitBitVect` conversion † | High | Small | Local |
| CL-1 | Fused Butina redoes the O(N²) pair work inside the loop | Medium | Large | Major |
| CL-2 | Matrix Butina rescans the N×N hit matrix for every large cluster | High | Large | Local to Moderate |
| CL-3 | k-means computes dead center columns; k-means++ pays for them 64 times | Medium | Medium to Large | Local |
| CL-4 | k-means update re-accumulates every row with global atomics | Medium | Medium | Moderate |
| CL-5 | DISE nearest pass re-tests leaders known to be beyond the cutoff | High | Medium | Local |
| CL-6 | Fused Butina: two single-thread kernels per round can be folded | Medium | Small | One-liner |
| CL-7 | Butina prune sorts every neighbor list every round | Medium | Small to Medium | Local |
| CL-8 | AAP host preprocessing: `std::map` and RDKit accessors inside the DFS | High | Medium | Local |
| CL-9 | Fixed-order Butina: three kernels per cluster † | Low | Small to Medium | Local |
| CL-10 | RDKit-output conversions are per-element Python † | High | Small | One-liner |
| D3-1 | Pairwise RMSD uses one 128-thread block per conformer pair | High | Large | One-liner to Major |
| D3-2 | EEM factorization: divide and modulo per matrix element | Medium | Medium | Local |
| D3-3 | EEM preprocessing copies every conformer just to kekulize | High | Small | One-liner |
| D3-4 | TFD matrix kernel: one block per molecule regardless of pair count | Medium | Large | Moderate |
| D3-5 | TFD weights: O(N³) distance matrix cached onto the caller's molecules † | Medium | Small to Medium | Local |
| D3-6 | Batch RMSD: per-molecule device allocations and Python wrappers † | Medium | Small to Medium | Local |
| D3-7 | Conformer coordinate extraction; TFD handles coordinates three times † | Medium | Small | Local |
| PY-1 | MMFF wrapper types every molecule three times, twice under the GIL | High | Medium to Large | Local |
| PY-2 | Batched forcefield `minimize()` builds a force field it never uses | High | Medium to Large | Local |
| PY-3 | Clustering, picker and CPU-similarity bindings hold the GIL | High | Large | One-liner |
| PY-4 | Anchored constraints snapshot coordinates as nested Python lists † | Medium | Medium | Local |

---

## Minimizers

Routing, which decides how hot these are:

- **BFGS, HYBRID** (the default for MMFF and ETKDG): `resolveBackend`
  (`src/minimizer/bfgs_minimize.cu:53-63`) picks the per-molecule kernel only if every
  molecule in the batch has 64 atoms or fewer. One larger molecule sends the whole batch to
  the host-driven batched path.
- **UFF**: BFGS and FIRE are hard-coded to the batched path
  (`src/minimizer/uff_minimize.cpp:250,257,470,477`).
- **Per-molecule kernels** run the whole minimization in one launch with no host round
  trips; nothing below applies to them unless stated.

Per-iteration inventory of the batched BFGS loop (`minimizeBatched`,
`bfgs_minimize.cu:1122-1162`), with L line-search rounds: roughly 12 + 5L kernel launches
and L + 2 stream syncs with a 4-byte device-to-host copy each.

### MIN-1 — Batched BFGS/FIRE evaluate the force field for converged systems

- **Confidence:** High
- **Improvement:** Large (UFF, and MMFF/ETKDG batches with a molecule over 64 atoms; grows with the spread of convergence iterations in a batch)
- **Implementation:** Local

**Location:** `src/minimizer/bfgs_minimize.cu:1193-1198` and `1208-1215`;
`src/minimizer/fire_minimizer.cu:1017-1020`, `1027-1036`. Mask early-exit in the kernels:
`src/forcefields/mmff_kernels.cu:1064-1068`, `1100-1104`.

```cpp
cudaCheckError(ff.computeGradients(gradDevice, positionsDevice, activeSystemMask, stream_));
```

**What happens:** the mask handed to the force field is the caller's stage mask, fixed for
the whole call, and it is `nullptr` from the MMFF and UFF drivers
(`src/minimizer/mmff_minimize.cpp:309`, `src/minimizer/uff_minimize.cpp:219`). The
minimizer's own kernels launch only over the compacted list of unfinished systems, but every
energy and gradient launch still does full work for systems that converged long ago, until
the slowest one finishes or `maxIters` is reached.

**Proposed change:**

- FIRE: pass `statuses_.data()` in place of the stage mask. It is already `uint8_t` with
  1 = active and is initialized from the stage mask.
- BFGS: `statuses_` is `int16_t`, so keep a `uint8_t` mirror written where statuses change,
  or add an active-index launch to the block-per-molecule kernels
  (`molIdx = activeIdx[blockIdx.x]`, `numUnfinishedSystems_` blocks).
- Keep the final `evaluateEnergy(positionsDevice)` at `bfgs_minimize.cu:1164-1165` on the
  full mask.

**Risk:** the returned gradient for converged systems becomes zero or stale. No caller found
reads it (the MMFF and UFF drivers and the ETKDG stages use positions, energies and
statuses); not confirmed for the all-in-one stage's `gradients_`.

### MIN-2 — Batched BFGS line search re-evaluates the whole batch every round

- **Confidence:** Medium
- **Improvement:** Medium (grows with batch size; how often rounds exceed one cannot be read from source)
- **Implementation:** Local

**Location:** `src/minimizer/bfgs_minimize.cu:1141-1147`.

```cpp
while (lineSearchIter < MAX_ITER_LINEAR_SEARCH && lineSearchCountFinished() < numSystems) {
  doLineSearchPerturb();
  cudaCheckError(cudaMemsetAsync(energyOutsDevice, 0, numSystems * sizeof(real), stream_));
  evaluateEnergy(scratchPositions_.data());
```

**What happens:** the number of rounds is the maximum over all systems, and each round
evaluates the energy of every stage-active system. Systems whose search already finished are
recomputed at unchanged trial positions. A search that backtracks to `lambdaMin` takes
roughly 5-23 rounds, so one such system makes the whole batch pay that many full energy
evaluations in that outer iteration. The per-molecule kernel has no such coupling.

**Proposed change:** maintain a `uint8_t` mask of `lineSearchStatus == -2` and pass it to
`evaluateEnergy`. Masked systems must keep their last evaluated energy, so drop the memset
and store each evaluated energy in a persistent per-system buffer that `updateDGrad` and the
next `doLineSearchSetup` read.

**Risk:** the status 1 / -1 bookkeeping must keep its "last evaluated energy" meaning.

### MIN-3 — FIRE batched computes a second gradient at unchanged positions

- **Confidence:** High
- **Improvement:** Large (FIRE on the batched path: UFF FIRE, the Python forcefield wrapper's FIRE, MMFF FIRE with a molecule over 64 atoms)
- **Implementation:** Local

**Location:** `src/minimizer/fire_minimizer.cu:872-879`; pre-kick position update at
`:219-228`.

```cpp
grad.zero();
evalGrad();
launchPreKick(gradTol, atomStarts, positions, grad, lastKnownNumUnfinished_, isFirstStep);
grad.zero();
evalGrad();
launchPostKick(gradTol, atomStarts, positions, grad, lastKnownNumUnfinished_);
```

**What happens:** the pre-kick kernel changes positions only for systems with negative power
on a non-first step, and only when `takeHalfStepBack` is set. For every other system the
second evaluation recomputes the same gradient at the same positions. The per-molecule FIRE
kernel already avoids this (`fire_minimize_permol_kernels.cu:181-198`).

**Proposed change:** the pre-kick writes a per-system "stepped back" flag; the second
evaluation runs with that flag as the mask into a second gradient buffer; the post-kick picks
the second buffer for flagged systems. A second buffer is needed because the masked gradient
kernels zero masked systems.

**Risk:** none to results; the same gradient values feed the same updates.

### MIN-4 — MMFF backend is chosen per batch and batches are cut in input order

- **Confidence:** Medium (assumes the per-molecule kernel is faster below the threshold, which the threshold's existence implies)
- **Improvement:** Large (inputs that mix molecules above and below 64 atoms)
- **Implementation:** Local

**Location:** `src/minimizer/bfgs_minimize.cu:57-62`; batches formed at
`src/minimizer/mmff_minimize.cpp:208-219`; kernel variant chosen by batch maximum at
`src/minimizer/bfgs_minimize_permol_kernels.cu:1015-1087`.

**What happens:** one molecule over 64 atoms sends the whole batch (default 500 conformers)
to the host-driven path. On mixed-size inputs almost no batch qualifies for the per-molecule
kernel. Within that kernel, the shared-memory variant is also set by the largest molecule in
the batch.

**Proposed change:** sort or partition conformers by atom count before cutting batches, at
least into the two groups. Results are already keyed by molecule and conformer index, and
device output is re-sorted in `src/conformer/device_coord_collector.cpp:151-176`.

### MIN-5 — Batched inverse-Hessian update makes 2-3 read passes †

- **Confidence:** Medium
- **Improvement:** Medium (molecules over 64 atoms, where the N² traffic is largest)
- **Implementation:** Major

**Location:** `src/minimizer/bfgs_hessian.cu:166-175`, `222-237` (shared kernel);
`296-305`, `348-361`, `366-373` (global kernel, any molecule over 256 atoms).

**What happens:** two reads and a write of N² per system per iteration in the shared kernel,
three reads and a write in the global one. The per-molecule kernel defers the rank-3 update
and applies it during the next iteration's single pass
(`bfgs_minimize_permol_kernels.cu:319-511`); the batched kernel never got that change.

**Proposed change:** port the deferred update. It needs per-system pending scalars and three
pending vectors kept on the device across launches.

**Risk:** FULL-precision results change at rounding level. The per-molecule path already
does this in both precisions.

### MIN-6 — FIRE compacts the active list every iteration, reads the count every 8th

- **Confidence:** High
- **Improvement:** Small
- **Implementation:** One-liner

**Location:** `src/minimizer/fire_minimizer.cu:879-883`.

**What happens:** `compactActiveAsync()` runs every iteration but the block count used for
launches only changes at a poll. Seven of eight compactions buy nothing, and they cause the
data race listed first under [Bugs](#bugs).

**Proposed change:** move `compactActiveAsync()` inside `if (poll)`. The kernels already skip
systems with status 0.

### MIN-7 — First line-search count each BFGS iteration can never end the loop

- **Confidence:** High
- **Improvement:** Small (one sync and one reduction per outer iteration; more visible on small batches)
- **Implementation:** One-liner

**Location:** `src/minimizer/bfgs_minimize.cu:1141`, `766-781`.

**What happens:** the loop is entered only when some system is unconverged, and setup marks
every unfinished system as searching, so the first `lineSearchCountFinished()` is always
below `numSystems`. That is one reduction, one device-to-host copy and one stream sync wasted
per outer iteration.

**Proposed change:** make it a do-while.

### MIN-8 — Inverse Hessian zero-filled twice per call; `resize` copies discarded data

- **Confidence:** High
- **Improvement:** Small
- **Implementation:** One-liner

**Location:** `src/minimizer/bfgs_minimize.cu:570-571`; second fill at `:668` (batched) or in
the kernel at `bfgs_minimize_permol_kernels.cu:739-743`; `src/utils/device_vector.h:99-105`.

**What happens:** the buffer is batch × N² elements, often hundreds of MB. Each `minimize()`
call does a full memset that the next step repeats. When the batch size changes, `resize`
also copies the old contents device-to-device before they are overwritten.

**Proposed change:** delete the `zero()` at line 571 and add a discard-style resize to
`AsyncDeviceVector` for buffers that get fully rewritten.

---

## MMFF and UFF host side

The per-thread ("non block-per-molecule") kernels in `src/forcefields/mmff.cu:586-939` and
the UFF equivalents are not on a production path; they were not reviewed further.

### FF-1 — UFF rebuilds the whole force field per conformer

- **Confidence:** High
- **Improvement:** Large (UFF CPU preprocessing; worst with many conformers per molecule)
- **Implementation:** Local

**Location:** `src/minimizer/uff_minimize.cpp:180-183` (BFGS) and `406-409` (FIRE); the same
pattern in `nvmolkit/batchedForcefield.cpp:625-628`.

```cpp
for (const auto& confInfo : batchConformers) {
  ...
  auto ffParams = constructForcefieldContribs(*confInfo.mol,
                                              vdwThresholds[confInfo.molIdx],
                                              confInfo.conformerId,
                                              ignoreInterfragInteractions[confInfo.molIdx]);
```

**What happens:** every conformer repeats atom typing, bonds, angles, the neighbor matrix,
the torsion substructure match and inversions, all of which depend only on topology. MMFF
already caches these per molecule (`moleculeCache`,
`src/minimizer/mmff_minimize.cpp:245-260`).

Each rebuild also calls `MolOps::getMolFrags(mol, true, &fragMapping)` at
`rdkit_extensions/uff_flattened_builder.cpp:346`. For a single-fragment molecule that
overload copies the molecule with all its conformers and sanitizes the copy, so conformer
copying is quadratic in conformers per molecule. That file is outside this review's scope and
upstream RDKit has the same call; the MMFF builder uses the cheap
`getMolFrags(mol, mapping)` overload.

**Proposed change:** cache per molecule within the batch. Keep the topology terms and the
candidate vdW pair list; per conformer apply only the `dist < threshold` filter. Fall back to
the full build when an SP3D degree-5 atom is present, since `addAngleSpecialCases` depends on
the conformer.

### FF-2 — UFF batch flattening reallocates quadratically

- **Confidence:** High
- **Improvement:** Medium (UFF host preprocessing at batch sizes of several hundred conformers)
- **Implementation:** One-liner

**Location:** `src/forcefields/uff.cu:140-145`.

```cpp
template <typename T> void appendOffsetIndices(std::vector<T>& dst, const std::vector<T>& src, const int offset) {
  dst.reserve(dst.size() + src.size());
  for (const auto value : src) {
    dst.push_back(value + offset);
  }
}
```

**What happens:** `reserve` to the exact new size on every append defeats geometric growth.
After each call capacity equals size, so the next call reallocates and copies the whole
destination. It is called for every index array of every conformer; the vdW index arrays
dominate. The sibling `appendValues` uses `insert` and is fine.

**Proposed change:** drop the `reserve`.

### FF-3 — Full term set copied per conformer with nothing to customize

- **Confidence:** High
- **Improvement:** Small
- **Implementation:** One-liner

**Location:** `src/minimizer/mmff_minimize.cpp:267` and `:558`
(`auto contribs = it->second.ffParams;`); `src/forcefields/mmff.cu:389-390`
(`EnergyForceContribsHost contribsCopy = contribs;`); `src/forcefields/uff.cu:463`.

**What happens:** `EnergyForceContribsHost` holds 39 vectors. The driver copies it even when
there are no constraints, and `addMoleculeToBatch` copies it again whenever metadata is
passed, which is always, even with no customization.

**Proposed change:** copy only when constraints are present and only when a customization is
set; otherwise pass by const reference.

### FF-4 — Term tables replicated per conformer with batch-global indices

- **Confidence:** Medium (High for host time and memory; Low for any GPU-time effect)
- **Improvement:** Medium (host flatten and upload, device memory; scales with conformers or attempts per molecule)
- **Implementation:** Major

**Location:** `src/forcefields/dist_geom.cu:292-295` and throughout
`addMoleculeToMolecularSystem*`; the MMFF and UFF `addMoleculeToBatch`; kernels subtract the
offset again at `src/forcefields/dist_geom_kernels_device.cuh:992-993`,
`src/forcefields/mmff_kernels_device.cuh:1038-1039`.

```cpp
contribHolder.distTerms.idx1.push_back(contribs.distTerms.idx1[i] + previousLastAtomIndex);
```

**What happens:** the host adds an atom offset to every index of every term for every
conformer, and the block-per-molecule kernels subtract it again. K conformers of one molecule
store, flatten and upload the same read-only table K times. Several columns are constants
(the DG distance `weight` is always 1.0 in production; ETK 1-2/1-3 force constants are 100.0).

**Proposed change:** first step, replace constant columns with scalars. Full version, store
each molecule's terms once per batch with molecule-local indices and add a per-system
indirection. Per-conformer data stays per system (constraints, UFF vdW lists, ETK reference
distances). The per-term kernels use global indices, so the full version depends on the
in-flight fused-kernel work.

### FF-5 — DG flattening: per-add exact `reserve` defeats geometric growth

- **Confidence:** Medium (the mechanism is certain; it only triggers once the up-front batch estimate is exceeded)
- **Improvement:** Small (removes a cliff in the uncommon case)
- **Implementation:** One-liner

**Location:** `src/forcefields/dist_geom.cu:286-290` and the same pattern at 308-313, 330,
391-402, 429-441, 477-481, 499-505, 527-531, 547-554; the estimate at `:134-139`.

**What happens:** same pattern as FF-2. The up-front estimate usually holds because batches
are size-sorted and the first molecule is the largest. It fails for any term family the first
molecule lacks, and can fail for the N²-sized distance array when a flexible first molecule
is followed by rigid ones. `benchmarks/etkdg_ff_bench.cpp` never preallocates, so it always
hits this.

**Proposed change:** delete the per-add `reserve` calls.

---

## ETKDG pipeline

Loop nest: once per call, all molecules are preprocessed in parallel, then dispatch threads
(`min(4, batches)` per GPU) run batches of 500 attempts through freshly built stages, then
conformers are written back.

### ETK-1 — Preprocessing uses a static schedule over a size-sorted array

- **Confidence:** High
- **Improvement:** Medium (preprocessing phase; grows with size spread and thread count)
- **Implementation:** One-liner

**Location:** `src/etkdg.cpp:187-189`, over `sortedMols` sorted at `163-166`.

```cpp
#pragma omp parallel for num_threads(numThreads) default(none) \
  shared(sortedMols, eargs, paramsCopy, prepareExceptionRegistry)
```

**What happens:** static chunks are contiguous, so thread 0 gets all the largest molecules
and the last thread the smallest. Cost per molecule is superlinear in atoms (triangle
smoothing is O(N³)). The phase ends when thread 0 ends, and the GPU is idle throughout.

**Proposed change:** add `schedule(dynamic, 8)` or similar. The write-back loop at `:577`
already uses `schedule(dynamic)`.

### ETK-2 — O(N²) scan maps sorted molecules back to input order

- **Confidence:** High
- **Improvement:** Small at 10k molecules, Large at 100k and above (device output only; seconds at 100k, minutes at 1M)
- **Implementation:** Local

**Location:** `src/etkdg.cpp:172-183`.

```cpp
for (size_t sortedIdx = 0; sortedIdx < sortedMols.size(); ++sortedIdx) {
  for (size_t originalIdx = 0; originalIdx < mols.size(); ++originalIdx) {
    if (taken[originalIdx] == 0 && mols[originalIdx] == sortedMols[sortedIdx]) {
```

**Proposed change:** sort an index permutation by atom count; `sortedMols[i] = mols[order[i]]`
and `sortedToOriginal = order`.

**Risk:** tie order among equal-size molecules may change, which changes which attempt IDs
go to equal-sized molecules.

### ETK-3 — Retries of large molecules ride in small-molecule batches

- **Confidence:** Medium
- **Improvement:** Large (inputs that straddle 64 atoms and contain a few hard large molecules)
- **Implementation:** Local

**Location:** `src/etkdg_impl.cpp:330-338`; backend resolved on the whole batch at
`src/etkdg_stage_distgeom_minimize.cu:190`, `src/etkdg_stage_etk_minimization.cu:213`,
`src/etkdg_stage_aio_minimization.cu:242`.

**What happens:** each dispatch scans molecules from index 0 in size-descending order, so
open retry slots of the largest unfinished molecules go first and smaller molecules fill the
rest. One molecule over 64 atoms flips the whole batch to the batched path for every
minimization stage. A hard molecule keeps an attempt in flight continuously, and an
unembeddable one gets `10 × numAtoms × confs` attempts. The per-molecule kernel variant and
the eigensolver padding are also keyed on the batch maximum.

**Proposed change:** make batches size-class pure in `Scheduler::dispatchAvailableLocked`.
Molecules are sorted, so classes are contiguous index ranges. Take the class of the first
molecule pushed and skip other classes; send stragglers as their own batch once nothing else
remains.

**Risk:** stragglers must not starve. This differs from the tail-overdispatch branch: it is
about which molecules share a batch throughout the run.

### ETK-4 — `EmbedArgs` deep-copied for every conformer attempt

- **Confidence:** High
- **Improvement:** Small (larger with ETKDGv4, which copies two 180-entry tables per torsion)
- **Implementation:** Local

**Location:** `src/etkdg.cpp:343`; the clone at `src/embedder_utils.cpp:74-111`.

```cpp
batchEargs.push_back(detail::cloneEmbedArgs(eargs[molId]));
```

**What happens:** each clone copies vectors of vectors, on the order of 100-200 small heap
allocations per attempt and as many frees when the batch ends, serially on the dispatch
thread while its stream is idle.

**Proposed change:** every stage only reads its args. Pass `std::vector<const EmbedArgs*>`
into the per-molecule `eargs`, which outlives all batches.

### ETK-5 — DG term tables uploaded twice per batch

- **Confidence:** High
- **Improvement:** Small
- **Implementation:** Local

**Location:** `src/etkdg_stage_distgeom_minimize.cu:193-199` (batched) and `:237`
(per-molecule), both inside `executeImpl`, which the wrapper stage calls again
(`src/etkdg_stage_distgeom_minimize.h:118-120`).

**What happens:** the first and the fourth-dimension minimizations differ only in two scalar
weights and the iteration limit, yet each re-uploads the identical term arrays from pageable
memory and re-allocates every device buffer.

**Proposed change:** upload once and keep the device buffers on the stage; make the two
weights settable.

### ETK-6 — DG stage restarts every active system when any one is unconverged

- **Confidence:** Medium
- **Improvement:** Small
- **Implementation:** Local

**Location:** `src/etkdg_stage_distgeom_minimize.cu:57-62`, used at `204-212` and `244-254`.

**What happens:** `repeatUntilConverged` calls `minimize` again with the full stage mask.
`initialize` resets every stage-active status, so converged systems restart BFGS: Hessian
reset, energy, gradient and at least one line search each.

**Proposed change:** narrow a stage-local mask to unconverged systems between cycles, as the
all-in-one stage does with `keepUnconvergedSystemsKernel`
(`src/etkdg_stage_aio_minimization.cu:235-240`).

**Risk:** results change slightly for systems that are restarted today.

### ETK-7 — Force-field terms built serially on dispatch threads; caches never evicted

- **Confidence:** Medium
- **Improvement:** Small to Medium (many molecules with few conformers)
- **Implementation:** Local

**Location:** `src/etkdg.cpp:304-307`; `src/etkdg_stage_distgeom_minimize.cu:128-144`;
`src/etkdg_stage_etk_minimization.cu:140-153`.

**What happens:** term construction is O(N²) per molecule and a pure function of the prepared
args, yet it runs on the dispatch thread at first sight, once per thread. With one conformer
per molecule the cache never hits. Entries are never erased, so each thread keeps on the
order of 80 KB per 50-atom molecule for every molecule it ever saw.

**Proposed change:** build the terms in the parallel preprocessing loop, store them beside
`eargs`, and drop the per-thread maps. Minimum fix: scope the cache to one batch.

### ETK-8 — Eigen-path coordinate generation: per-attempt temporaries, pageable upload

- **Confidence:** Medium
- **Improvement:** Medium (only with `useRandomCoords=False`, which is RDKit's default; the repository benchmark sets it to `True` and does not exercise this)
- **Implementation:** Local

**Location:** `src/forcefields/coord_gen.cu:231-285`.

**What happens:** per attempt, four heap allocations and about five N² passes through
range-checked accessors; `distMatrices` is unreserved and `SymmMatrix` only has a copy
constructor, so growth deep-copies. Per batch, a fresh zero-filled `batch × Nmax²` vector
(10-40 MB) and a pageable upload of it. The generator and its buffers are rebuilt per batch.

**Proposed change:** keep one generator per thread; sample and normalize straight into a
reused pinned packed buffer.

**Risk:** the seed-to-sample mapping must stay identical for RDKit parity.

### ETK-9 — RMS pruning: serial symmetry matching; kernel recomputes per symmetry map

- **Confidence:** Medium
- **Improvement:** Small to Medium (only when `pruneRmsThresh > 0`)
- **Implementation:** Local

**Location:** `src/conformer/device_conformer_pruning.cpp:85-97`;
`src/conformer_rmsd.cu:603-673`, `710-714`.

**What happens:**

- Host: `getMolSelfMatches` (molecule copy, `removeHs`, two substructure matches) runs in a
  serial loop over all molecules.
- Kernel: every (candidate, retained conformer, symmetry map) comparison does two gathered
  passes and 17 warp reductions. The candidate's centroid and norm are the same for every
  retained conformer and map; the retained conformer's are the same for every map. Only the
  covariance depends on the map.

**Proposed change:** parallelize the self-match loop with OpenMP. In the kernel, compute the
centroid and norm once per candidate and store them per retained conformer; the per-map work
becomes one pass and 9 reductions.

**Risk:** summation order changes, so RMSD differs in the last bits near the threshold.

### ETK-10 — Preprocessing and GPU phases never overlap

- **Confidence:** Medium
- **Improvement:** Medium to Large (many molecules with one or a few conformers; multi-GPU machines)
- **Implementation:** Major

**Location:** `src/etkdg.cpp:185-204`, then `283-566`, then `576-593`.

**What happens:** every molecule is preprocessed before the first batch is dispatched, with
the GPU idle. During the GPU phase only the dispatch threads run. All prepared args stay
alive for the whole call.

**Proposed change:** run preprocessing concurrently with dispatch behind a "prepared up to
index k" watermark, and free a molecule's args when it completes. Error handling changes,
because preparation failures currently abort before any GPU work.

---

## Substructure search

All findings are for the DFS backend, which is the Python default.

### SUB-1 — AND-only label fast path is unreachable

- **Confidence:** High
- **Improvement:** Medium (the label kernel runs for every pair, including the majority that die at the label stage)
- **Implementation:** Local

**Location:** `src/substruct/graph_labeler.cuh:100` (fast path at 122-159);
`src/substruct/molecules.cpp:1560` and `:1638`; interpreter scratch at
`src/substruct/boolean_tree.cuh:202`.

```cpp
if (query.hasQueryTrees()) {   // atomQueryTrees != nullptr
```

```cpp
atomQueryTreesVec.push_back(builder.buildTree());   // for every query atom
```

**What happens:** a tree is pushed for every query atom, so `hasQueryTrees()` is always true
and the shared-memory mask path is dead. Each (target atom, query atom) evaluation follows a
chain of dependent global loads and round-trips through a 256-byte local array. Adjacent
lanes interpret different query atoms' trees and diverge.

**Proposed change:** add a per-query "all atoms single-leaf" flag on the host and take the
existing fast path, or per atom shortcut `numInstructions == 1 && numLeaves == 1` to
`atomMatchesPacked`. Do not shortcut when `numLeaves == 0`; the stored mask is then the
match-all default.

### SUB-2 — Kernel tier chosen from the largest molecule in the batch or library

- **Confidence:** Medium (the mechanism is certain; the per-tier throughput gap was not quantified)
- **Improvement:** Medium to Large (few-query screens and every `SubstructLibrary` query)
- **Implementation:** Moderate

**Location:** `src/substruct/substruct_search.cu:161-163`; shape from the whole chunk
(`:941`) or the whole persistent library (`:123-133`).

```cpp
batch->ctx.templateConfig = selectTemplateConfig(std::max(shape.maxTargetAtoms, queryContext.maxQueryAtoms),
                                                 queryContext.maxQueryAtoms,
                                                 shape.maxBondsPerAtom);
```

**What happens:** targets are batched in input order. With few queries a chunk holds hundreds
to thousands of targets, so one molecule over 64 atoms lifts the whole mini-batch to the
128-atom kernels; in a library it lifts every query. The wide tier means 128-bit masks, four
root groups and fewer resident blocks per SM.

**Proposed change:** per preprocessing thread, keep three bins (≤32, ≤64, ≤128 atoms) and
flush a bin when it fills. For the library, partition packed targets by tier at
`finalize()` and pick the config per mini-batch. Result order is already index-mapped.

### SUB-3 — Unlimited-match overflow falls back to serial RDKit

- **Confidence:** High
- **Improvement:** Large (`getSubstructMatches` with default `maxMatches=0` or `uniquify=True`, and symmetric or generic queries)
- **Implementation:** Local (parallel drain) to Moderate (GPU retry)

**Location:** `src/substruct/minibatch_planner.cpp:30-33`;
`src/substruct/substruct_search_internal.cpp:339-343`; drain at
`src/substruct/substruct_search.cu:1303-1305`, with the only other consumers at `:925-927`
and `:972-974`.

```cpp
return ctx.maxMatches > 0 ? ctx.maxMatches * queryAtoms : (*ctx.targetAtomCounts)[targetIdx] * queryAtoms;
```

```cpp
while (fallbackQueue.tryProcessOne()) {
}
```

**What happens:** with unlimited matches a pair has room for as many matches as the target
has atoms. Embeddings are not uniquified on the GPU, so `c1ccccc1` (12 per ring) or `CC`
(2 per bond) exceed that on ordinary molecules. The GPU result is discarded and RDKit redoes
the pair. Each preprocessing thread consumes at most one fallback entry per chunk and runner
threads consume none, so the remainder runs on the calling thread after the pipeline
finishes while every other core idles. Oversized and unsupported targets enqueue one entry
per query the same way. The header comment at `substruct_search_internal.h:215-219`
describes blocking consumers that no longer exist.

**Proposed change:** when a preprocessing thread runs out of targets, have it block-pop the
fallback queue until it closes (the queue close must move to "last preprocessing thread
finished flattening"). Better: re-enqueue overflowed pairs into a follow-up GPU mini-batch
sized from the exact count the kernel already returned in `matchCounts`.

### SUB-4 — Match results: heap vector per match, then CSR rebuild under the GIL

- **Confidence:** High
- **Improvement:** Medium (match-heavy `getSubstructMatches`, 10^7-10^8 matches)
- **Implementation:** Local (binding) to Major (flat chunk storage)

**Location:** `src/substruct/substruct_results.h:70`, `:80-81`;
`src/substruct/substruct_search_internal.cpp:372-376` under the global `resultsMutex`
(`:358-363`); `nvmolkit/substructure.cpp:185-198`, after the GIL-released block ends at
`:165`.

```cpp
std::unordered_map<int64_t, std::vector<std::vector<int>>> matches;
```

```cpp
for (int t = 0; t < numTargets; ++t) {
  for (int q = 0; q < numQueries; ++q) {
    const auto& matches = results.getMatches(t, q);   // unordered_map::find
```

**What happens:** every match costs a malloc, a later copy into CSR and a free. The CSR build
does T×Q hash lookups, mostly misses, single-threaded with the GIL held, and `atomIndices`
grows without `reserve`. The bucket reserve alone is 8 bytes × T×Q/10.

**Proposed change:** in the binding, iterate the map once to scatter counts, prefix-sum, size
the arrays exactly, fill, all inside the GIL-released block. In the core, store one flat
`std::vector<int>` per pair; fully, runner-local flat chunks stitched into CSR at the end.

### SUB-5 — `uniquify` is a serial, allocation-heavy host pass

- **Confidence:** High
- **Improvement:** Medium (`uniquify=True`)
- **Implementation:** Local

**Location:** `src/substruct/substruct_search.cu:1028-1058`.

```cpp
sortedMatch.assign(match.begin(), match.end());
std::sort(sortedMatch.begin(), sortedMatch.end());
if (seenSorted.insert(sortedMatch).second) {
```

**What happens:** one thread walks all pairs; each embedding costs a sort, a vector copy and
a tree-node allocation. Uniquify mode collects all automorphic embeddings first, so the input
is several times the output, and it pushes more pairs into SUB-3.

**Proposed change:** OpenMP loop over pairs (they are independent). Replace the
`set<vector<int>>` with a 128-bit atom-set key for GPU targets, preserving first-occurrence
order.

### SUB-6 — `SubstructLibrary` pinned pool is smaller than its executor count

- **Confidence:** Medium
- **Improvement:** Small to Medium (up to 1.5x more in-flight work per library query on a GPU with spare capacity; none on a saturated one)
- **Implementation:** One-liner

**Location:** `src/substruct/substruct_search.cu:738`; library config at
`src/substruct/substruct_library.cpp:573-578`; executors at `substruct_search.cu:642-645`.

```cpp
const int poolSize = std::max(1, effectivePreprocessingThreads) * 2;
```

**What happens:** a mini-batch holds its pinned buffer until it is drained, so in-flight
batches cannot exceed the pool size. The library path sets one preprocessing thread and one
runner with three executors, so the pool is 2 and the third executor is never used, though
its device memory is counted in the workspace estimate.

**Proposed change:**
`poolSize = numRunners * executorsPerRunner + max(1, effectivePreprocessingThreads)`.

### SUB-7 — Recursive-SMARTS library queries discard the fingerprint screen

- **Confidence:** High
- **Improvement:** Large (library queries containing `$(...)`; cost is all N targets where the screen had reduced them)
- **Implementation:** Moderate

**Location:** `src/substruct/substruct_search.cu:1248-1256`; paint kernels index targets as
`firstTargetIdx + localTargetIdx` (`substruct_kernels.cu:284`, `494`, `713`).

**What happens:** the paint kernels require contiguous targets, so for any query with a
recursive pattern the screen runs, its candidate list is dropped, and the whole library is
painted and matched. The code comments this as a known limitation.

**Proposed change:** pass the mini-batch's device `pairIndices`, already uploaded, and index
the target through it.

### SUB-8 — Recursive sub-patterns deduplicated per query only

- **Confidence:** Medium
- **Improvement:** Medium (scales with how often sub-patterns repeat across queries)
- **Implementation:** Moderate

**Location:** `src/substruct/recursive_preprocessor.cu:50`, declared inside the per-query
loop.

**What happens:** the same `$(...)` appearing in N queries is label-built and searched N
times per target, because the paint bits are per pair. The paint label kernel is also a
128- or 256-thread block per (target, pattern) for 2-6-atom patterns.

**Proposed change:** deduplicate pattern molecules across queries; give each unique pattern a
list of (query, mask) outputs and run the paint search once per (target, unique pattern).

### SUB-9 — Dense worst-case match buffer transferred and pinned per call

- **Confidence:** Medium
- **Improvement:** Small to Medium (`getSubstructMatches` only)
- **Implementation:** Local (narrow type) to Moderate (device compaction)

**Location:** `src/substruct/substruct_search.cu:735`, `:755-757`;
`src/substruct/substruct_search_internal.cpp:120`.

**What happens:** the device-to-host copy is `targetAtoms × queryAtoms × 2` bytes per pair
regardless of matches found. Each pinned buffer is `batchSize × 128 × maxQueryAtoms × 2`
bytes, times the pool size, pinned and freed on every call.

**Proposed change:** store match indices as `uint8_t` (targets have at most 128 atoms), which
halves the buffer, transfer and pinned size. Further: compact on the GPU and copy only the
used bytes.

### SUB-10 — Each target is walked twice by RDKit accessors before upload

- **Confidence:** Medium
- **Improvement:** Small to Medium (few-query screens over 10^6-10^7 targets, where flattening is the CPU cost)
- **Implementation:** Local

**Location:** `src/substruct/substruct_search.cu:909`, then `:933`; the two walks are
`src/substruct/molecules.cpp:2148-2200` and `:141-199`.

**What happens:** `requiresRDKitFallback` walks all atoms and incident bonds to test the same
limits that `populateTargetMolecule` re-derives. Inside populate, `getTotalNumHs(true)`
(`molecules.cpp:78`) walks the neighbors again although the bond loop already reads each
neighbor's atomic number.

**Proposed change:** one fused non-throwing pass that appends to the batch and rolls back on
a limit violation. Count hydrogen neighbors in the existing bond loop.

**Risk:** fallback decisions must stay identical, including the `isSymmSssr()` check.

### SUB-11 — Label matrix is a separate block-per-pair kernel with a global round trip

- **Confidence:** Medium
- **Improvement:** Medium to Large
- **Implementation:** Major

**Location:** `src/substruct/substruct_kernels.cu:1004`, `:184`;
`src/substruct/graph_labeler.cuh:96-119`; reader at
`src/substruct/substruct_dfs.cuh:254-266`.

**What happens:** a 128- or 256-thread block is launched per pair to evaluate 100-500 atom
pairs. It clears the whole matrix, does a runtime divide and modulo per evaluation, sets bits
one at a time with `atomicOr`, and writes every word to global memory. The DFS warp then
reloads the rows and transposes them with one ballot per query atom.

**Proposed change:** compute labels inside the DFS warp's candidate build: lane L already
owns target atoms L + 32k. For each query atom, evaluate the predicate and ballot straight
into the depth candidates; all lanes then run the same tree, and the kernel can return at
the first empty column. Interim one-liner: bound the clear and the global copy by
`numTargetAtoms` rows.

**Risk:** register pressure in the DFS kernels. This subsumes two TODOs in the
`substruct_dfs.cuh` header.

### SUB-12 — Library matches its RDKit-only molecules serially per query

- **Confidence:** Medium (depends on library composition)
- **Improvement:** Small (potentially dominant for libraries with many peptides or macrocycles)
- **Implementation:** Local

**Location:** `src/substruct/substruct_library.cpp:637-649`.

**What happens:** molecules the GPU format rejects are matched one by one on the query
thread. They are the largest molecules, so each match is slow.

**Proposed change:** OpenMP loop writing per-ID flags, then the existing limit logic.

### SUB-13 — `hasMatch` / `maxResults` search every candidate before truncating †

- **Confidence:** Medium
- **Improvement:** Large (`hasMatch` and small `maxResults` on common substructures; none for unlimited results)
- **Implementation:** Moderate

**Location:** `src/substruct/substruct_library.cpp:377`; `gpuMatches` at `:659-707` takes no
limit; truncation at `:651-653`.

**Proposed change:** thread a hit limit into the persistent path. Mini-batches are planned in
ascending target order, so once the drained prefix has enough hits, stop planning and discard
queued batches.

### SUB-14 — Lanes do not stop when another lane has satisfied the match limit

- **Confidence:** Low
- **Improvement:** Small (only matching pairs with large fruitless subtrees)
- **Implementation:** Local

**Location:** `src/substruct/substruct_dfs.cuh:465-468`, `493-495`.

**What happens:** each lane stops only on its own count; the others exhaust their subtrees
and the warp's slot waits. The code comment acknowledges this.

**Proposed change:** in count mode, publish to the already-zeroed shared match count when a
lane hits the limit and poll it in the abort hook.

### SUB-15 — Dead per-mini-batch transfers †

- **Confidence:** High
- **Improvement:** Small
- **Implementation:** One-liner

**Location:** `src/substruct/substruct_search.cu:289`, `331` (`setQueryAtomCounts`);
`src/substruct/molecules.cpp:389-391` (`bondTypeCounts`).

**What happens:** `queryAtomCounts` is uploaded every mini-batch and no kernel reads it.
`bondTypeCounts` is uploaded per target batch and held on the device for libraries; its only
reader is a non-production evaluation path, which looks like a leftover from the removed
backend.

### SUB-16 — DFS setup: byte-wise bond decode; always-128-bit depth bitset †

- **Confidence:** Low (not checked against SASS)
- **Improvement:** Small
- **Implementation:** Local

**Location:** `src/substruct/substruct_dfs.cuh:113-129`;
`src/subgraph/candidate_tables.cuh:104-121`, `338-339`, `382-386`.

**What happens:** `packAdjacencyRow` does `1 + 2 × degree` byte loads from global memory per
target atom per surviving pair. `DepthBitset` is always 128 bits though substructure depth is
under 64, costing registers and four extra warp reductions.

### SUB-17 — Library result built one Python element at a time †

- **Confidence:** High
- **Improvement:** Small (tens of milliseconds per large result)
- **Implementation:** Local

**Location:** `nvmolkit/substructLibrary.cpp:59-62`.

**Proposed change:** fill with `PyList_New(n)` / `PyList_SET_ITEM`, or return a numpy array
(an API change from `list[int]`).

---

## Maximum common substructure

The implementation is pairwise: one MCS per pair of molecules, many pairs per call. The
kernel runs one block per pair; a block is 16 warp-groups (512 threads) for tiers up to
64 atoms and 8 (256 threads) for the 128 tier. Tests and the benchmark assert only that atom
and bond counts equal RDKit's.

### MCS-1 — 16 warp-groups per pair limit resident pairs per SM

- **Confidence:** Medium (the occupancy arithmetic is solid; per-group efficiency loss is inferred from the barrier structure)
- **Improvement:** Large (saturated batches at 79 registers per thread; at 64 registers the gain is from efficiency only)
- **Implementation:** One-liner (try 8 groups) to Local (choose at launch)

**Location:** `src/mcs/fmcs_cuda/fmcs_match.cuh:81`; launch at
`src/mcs/fmcs_cuda/fmcs.cu:433-434`.

```cpp
static constexpr int numGroups = maxAtoms <= 64 ? 16 : 8;
```

**What happens:** at 79 registers (rounded to 80) the register file holds 25 warps, so one
16-warp block fits per SM and nine warps of budget go unused. At 64 registers two fit.
Within a block the groups run bulk-synchronous rounds, so every group waits for the slowest.
Much of the per-child work is serial in lane 0, so resident pairs are the limit.

| Tiers ≤ 64 | Threads per block | Blocks per SM at 79 regs | Blocks per SM at 64 regs |
|---|---|---|---|
| 16 groups (today) | 512 | 1 | 2 |
| 8 groups | 256 | 3 | 4 |
| 4 groups | 128 | 6 | 8 |

**Proposed change:** make the group count a template parameter and choose it at launch from
the number of pairs versus SMs: small when the launch is saturated, 16 for few-pair calls.

**Risk:** a single very hard pair gets fewer warps, so tail latency of small or heavy-tailed
batches worsens; hence the launch-time choice.

### MCS-2 — Stage 2 re-proves failures that monotonicity already implies

- **Confidence:** Medium (sound; the magnitude depends on the pair mix)
- **Improvement:** Medium (hard, dissimilar pairs)
- **Implementation:** Local

**Location:** `src/mcs/fmcs_cuda/fmcs_kernel.cuh:338-380`.

```cpp
for (unsigned long long composition = maxComposition; composition != 0ULL; --composition) {
  ...
  const bool ok = checkSeedMatchAndAppendCooperative(group, S, myBiggest, groupId);
```

**What happens:** subgraph embedding is monotone: if parent + X does not embed, no superset
of X embeds. The loop keeps no record of failed subsets and iterates downward, so supersets
are visited before their subsets. Each doomed superset pays the copy, the bound, the greedy
attempt and a full exhaustive search. Only singleton failures are exploited today.

**Proposed change:** iterate upward; record failed compositions in a small per-group list
(only when the match returned false, not on a bound prune); skip any composition that
contains a recorded failure.

**Risk:** the final size is order-independent. Which same-size MCS is returned may differ,
which is already the case under the parallel schedule.

### MCS-3 — Host preprocessing is per pair, mostly serial, bit at a time

- **Confidence:** Medium (the work is redundant; whether it shows for hard-pair workloads is unknown)
- **Improvement:** Medium (large easy batches and all-pairs calls)
- **Implementation:** Local to Major

**Location:** `src/mcs/fmcs_cuda/fmcs.cu:685-686`;
`src/mcs/fmcs_cuda/fmcs_policy.cuh:112-118`, `135-146`; `src/mcs/mcs_search.cu:509-517`;
`fmcs.cu:516`.

**What happens:**

- Each runner builds every pair's descriptor serially before its first launch; the
  preprocessing pool only covers `buildLabeledGraph`.
- Compatibility matrices are filled one bit at a time, O(nQ × nT) plus O(qB × tB) per pair.
- In all-pairs mode (the Python default) each molecule's graph, including its N² edge-label
  matrix, is rebuilt once per pair it appears in.
- Results are converted three times.
- `nvmolkit/mcs.py:213-222`, `:425` materializes O(N²) Python tuples; `findMCSAllPairs`
  exists in C++ but the binding does not use it.

**Proposed change:** locally, build table rows word-wise from per-label target masks, move
the descriptor build into the preprocessing pool, drop the table copy. As a refactor,
preprocess each unique molecule once, upload molecules once, and build the compatibility
rows in the kernel's load step.

### MCS-4 — Seed-queue slab sized per pair in the launch, not per resident block

- **Confidence:** Medium (the memory arithmetic is certain; the wall-time effect is not)
- **Improvement:** Small to Medium
- **Implementation:** Local

**Location:** `src/mcs/fmcs_cuda/fmcs.cu:409`; slice taken at
`src/mcs/fmcs_cuda/fmcs_kernel.cuh:70`; capacity at
`src/mcs/fmcs_cuda/fmcs_search_support.cuh:231`.

```cpp
const size_t queueBytes = static_cast<size_t>(numPairs) * kFmcsQueueCapacity * sizeof(QueuedT);
```

**What happens:** the slab is 0.33 / 0.46 / 0.85 / 1.57 MB per pair by tier. Only the
resident blocks are ever live. With the default whole-tier batch, 2,500 tier-64 pairs is
about 2.1 GB per executor. That forces small `batchSize`, and small chunks reintroduce
per-chunk tails.

**Proposed change:** allocate one slab per resident block and have thread 0 claim and release
a slab index from an atomic free list.

### MCS-5 — Two small trims on the per-child path †

- **Confidence:** High
- **Improvement:** Small
- **Implementation:** One-liner

**Location:** `src/mcs/fmcs_cuda/fmcs_match.cuh:607-610`; `:904-909`.

**What happens:** the ordering loop recomputes a static key (three shared loads and a
popcount) per lane per depth although only the mapped-neighbor count changes. The greedy scan
walks every seed bond for every child to find the few new ones.

**Proposed change:** keep the static key bits in a register; iterate
`child.bonds & ~parent.bonds`.

### MCS-6 — DFS inner loop: stack top in local memory, extra dependent load †

- **Confidence:** Low (the compiler may already remove part of the reload; check the SASS first)
- **Improvement:** Small
- **Implementation:** Local

**Location:** `src/subgraph/warp_dfs.cuh:141-159`; `src/mcs/fmcs_cuda/fmcs_match.cuh:684-687`.

**What happens:** `Mask remaining[MaxDepth]` is dynamically indexed, so it lives in
thread-local memory and each descent stores, reloads and stores again. Each back edge costs a
chain of three dependent loads where the bond class could be resolved once.

### MCS-7 — Shared block state larger than needed †

- **Confidence:** Low (hand-computed sizes; only changes block count on the 64-register build)
- **Improvement:** Small to Medium
- **Implementation:** Local to Moderate

**Location:** `src/mcs/fmcs_cuda/fmcs_seed.cuh:36-43`;
`src/mcs/fmcs_cuda/fmcs_match.cuh:239-240`.

**What happens:** `NewBond` is 8 bytes and fits in 2. `backEdges` is the largest member
(16.4 KB at tiers 64 and 128) and a CSR layout needs about 3 KB. Shrinking them raises the
ceiling for MCS-1's smaller blocks.

**Register pressure:** no source-level cause could be pinned without ptxas or SASS output.
Untested candidates, in the order worth trying: mark the exact matcher
(`matchSeedSubstructureCooperative`, `fmcs_match.cuh:857`, force-inlined at three call sites)
`__noinline__`; move `AtomMask neighborReg[kAtomRegs]` (`fmcs_match.cuh:557`) to shared
scratch at tier 128; narrow the 64-bit `composition` counters (`fmcs_kernel.cuh:337-338`).

---

## Fingerprints and similarity

### FP-1 — Cross-similarity stores float64 that carries float32 precision

- **Confidence:** High
- **Improvement:** Large (memory-constrained path, bounded by transfer and host copies; smaller but real on the GPU-result path)
- **Implementation:** Moderate (the kernels are already templated on the output type; the public dtype changes)

**Location:** `src/load_store.cuh:253-275`; `src/similarity_kernels.cu:240`, `271`, with
`T_out = double` at `:422` and `:664`; `src/similarity.cpp:44`, `56`, `124`, `146-157`.

```cpp
smem_ptr[row * (TILE_X + 1) + col] = detail::fingerprintSimilarityFromDenominator<Metric>(
  static_cast<int>(regs_and[2 * r + c]),
  static_cast<float>(regs_and[2 * r + c] + regs_xor[2 * r + c]));
```

**What happens:** on the tensor-op path (sm_80 and later) every similarity is computed as a
float, staged in shared memory as a float, then widened to double for the global store. The
result costs 8 bytes per pair everywhere downstream and holds 4 bytes of information.

**Proposed change:** instantiate with `T_out = float` and thread the type through the
launchers, the pinned buffers and the bindings; expose it as a `dtype` option or change the
default.

**Risk:** the pre-sm_80 path computes true doubles, so a float option changes its values at
the 1e-8 level.

### FP-2 — N×M host result zero-filled first; one-shot path copies to pageable memory

- **Confidence:** High (zero-fill); Medium (one-shot transfer)
- **Improvement:** Medium (`crossTanimotoSimilarityMemoryConstrained` / cosine, multi-GB results)
- **Implementation:** Local

**Location:** `src/similarity.cpp:126-128`, `:157`; wrapped at
`nvmolkit/DataStructs.cpp:68-94`.

```cpp
std::vector<double> res(similarities_d.size());
similarities_d.copyToHost(res);
```

**What happens:** value-initializing the vector is a single-threaded write plus first-touch
page faults over the entire result, all of which is then overwritten. The one-shot branch
(taken whenever the matrix fits in free GPU memory) then does one pageable copy of the whole
matrix, while the chunked branch uses pinned double-buffering.
`src/conformer/conformer_coord_upload.cpp:68-70` documents and avoids this same pattern.

**Proposed change:** allocate uninitialized (`make_unique_for_overwrite`, with the capsule
deleter changed to match) and route the one-shot case through the pinned chunked loop.

### FP-3 — Morgan dedup scans a slab that is never written; dead atoms still scan

- **Confidence:** High
- **Improvement:** Medium (the Morgan kernel's global-memory traffic; matters when many CPU threads feed one GPU)
- **Implementation:** One-liner

**Location:** `src/morgan_fingerprint_kernels.cu:399-409`; the only write is `:414`, with
`envAndNeighborhoodOffset = radius + 1` (`:373`).

```cpp
for (int prevRadius = 0; activeThread && prevRadius < envAndNeighborhoodOffset; prevRadius++) {
```

**What happens:** slab 0 is never written, so it is always zeros and can never match a live
neighborhood. For radius 2 the rounds scan slabs {0} and {0, 1}: two of three scans are
wasted; for radius 3, three of six. The loop is not gated on `foundInPrevious`, so atoms
already dead do the full scan for no effect. The slab written in the last round is never
read.

**Proposed change:** start `prevRadius` at 1; add `!foundInPrevious &&` to the loop
condition; skip the store when `radius + 1 == maxRadius`.

**Note:** this may intersect the in-flight `fix/morgan-scratch-sizing` branch.

### FP-4 — Morgan in-round dedup scans all earlier sorted positions

- **Confidence:** High for the adjacent compare; Medium for dropping the sort
- **Improvement:** Small to Medium
- **Implementation:** Local

**Location:** `src/morgan_fingerprint_kernels.cu:318-365` (sort), `:387-390` (scan).

**What happens:** after sorting by (neighborhood, invariant, index), each thread at sorted
position p linearly scans all earlier positions, through an indirection, for an equal
neighborhood. Neighborhood is the primary key, so equal ones are contiguous and only
position p − 1 needs checking.

**Proposed change:** replace the scan with one compare against the previous sorted entry.
Larger alternative: drop the sorts; each live atom scans the tile once and is a duplicate if
another live atom has an equal neighborhood and a smaller (invariant, index).

### FP-5 — Tanimoto/cosine recompute the union per pair with extra tensor ops

- **Confidence:** Medium (cannot tell from source whether the kernel is compute-bound or output-bound)
- **Improvement:** Medium (cosine gains most)
- **Implementation:** Local

**Location:** `src/similarity_op.cuh:38-66` (AND plus XOR), `:76-120` (cosine: AND, AND-NOT,
XOR); consumed at `src/load_store.cuh:267-275`.

**What happens:** |A| and |B| are per-fingerprint constants, but they are effectively
recomputed for every pair by extra full-width tensor ops with their own accumulators.

**Proposed change:** compute per-row popcounts once and keep only the AND op;
union = |A| + |B| − and. Results are exact integer counts.

### FP-6 — kNN tile load: runtime divide and modulo per word

- **Confidence:** Medium
- **Improvement:** Small to Medium
- **Implementation:** One-liner

**Location:** `src/fingerprint_search.cu:277-282`.

```cpp
const int row  = e / chunkWords;
const int word = e % chunkWords;
```

**What happens:** `chunkWords` is a runtime value, so each element load does a real 32-bit
divide. All 256 threads pay it, including warps whose query is infeasible.

**Proposed change:** index by fixed slots:
`row = slot >> 5; word = slot & 31; if (word < chunkWords) ...`.

### FP-7 — Morgan CPU worker walks every molecule's atoms twice †

- **Confidence:** Medium
- **Improvement:** Small to Medium (preprocessing CPU time)
- **Implementation:** Local

**Location:** `src/morgan_fingerprint_gpu.cpp:127-137`, called at `:485`; then
`ComputeInvariantsInto` at `:499`.

**What happens:** the degree guard dereferences every atom of the whole batch before the
invariant pass starts, a batch apart, so the atoms have left cache by the second pass.
`ComputeInvariantsInto` already counts per-atom bonds and detects the same overflow.

**Proposed change:** drop the pre-pass; have the overflow branch flag the molecule for the
CPU fallback.

### FP-8 — `pack_fingerprint` / `unpack_fingerprint` build int64 temporaries †

- **Confidence:** High
- **Improvement:** Medium (about 8x less peak memory; these helpers are the documented ingestion route for RDKit fingerprints)
- **Implementation:** Local

**Location:** `nvmolkit/fingerprints.py:43-47`, `:78-81`.

**What happens:** unpack creates two n × fp_size int64 tensors to produce bools; pack creates
an n × fp_size int64 product. At 10^6 fingerprints that is 16-32 GB of GPU temporaries.
`benchmarks/kmeans_clustering_bench.py:155-162` already batches around it.

**Proposed change:** work in bytes with an 8-entry mask. Assumes a little-endian host.

### FP-9 — Morgan seen-neighborhood scratch belongs in shared memory †

- **Confidence:** Medium
- **Improvement:** Small to Medium
- **Implementation:** Moderate

**Location:** `src/morgan_fingerprint_kernels.cu:220-221`, `399-414`;
`src/morgan_fingerprint_gpu.cpp:228-240`, `530-538`.

**What happens:** the needed state is at most 2 KB per slab per block, but it lives in three
global buffers per CPU thread, cleared with a memset every batch and read from global memory
in the hottest loop.

**Note:** directly overlaps `fix/morgan-scratch-sizing`; treat as a follow-on to that branch.

### FP-10 — Morgan CPU: worst-case fill of pinned batch buffers per batch †

- **Confidence:** Medium
- **Improvement:** Small
- **Implementation:** Local

**Location:** `src/morgan_fingerprint_common.cpp:83-86`.

**What happens:** 1.3-5.1 KB per molecule is written across the whole batch buffer first,
then touched again by the per-molecule writes. The kernel only needs a terminator after each
atom's last bond.

**Risk:** changes the documented "unused entries are zeroed / -1" contract in
`morgan_fingerprint_common.h`.

### FP-11 — kNN scoring uses scalar popcount where tensor tiles exist †

- **Confidence:** Low (no measurement; do FP-6 first)
- **Improvement:** Large (when popcount pruning is weak)
- **Implementation:** Major

**Location:** `src/fingerprint_search.cu:284-290`.

**What happens:** a tile is 64 library rows × 8 queries, exactly four m16×n8 tensor tiles per
256 bits, but scoring is a scalar loop of shared loads and popcounts.

### FP-12 — Bit-by-bit `FlatBitVect` / `ExplicitBitVect` conversion †

- **Confidence:** High
- **Improvement:** Small (C++ `GetFingerprints` API and the over-128-atom CPU fallback only; not the Python path)
- **Implementation:** Local

**Location:** `src/morgan_fingerprint_gpu.cpp:305-309`, `:322-324`, `:594-596`.

---

## Clustering and pickers

### CL-1 — Fused Butina redoes the O(N²) pair work inside the loop

- **Confidence:** Medium
- **Improvement:** Large
- **Implementation:** Major

**Location:** `src/fused_butina.cu:343-389` (update), `:273-315` (extract), loop body
`:537-574`.

```cpp
for (int memberSlot = *clusterStart; memberSlot < *outputCount; ++memberSlot) {
  ...
  decrement += fingerprintsWithinThreshold<Metric>(...);
```

**What happens:** every unordered pair not removed in the same round is re-tested once in the
update kernel, when the first of the two is removed: about N²/2 pair tests again, the same
count as the initial neighbor count, but through a per-thread loop with two global-memory
streams. `extractClusterKernel` also tests every active row against the centroid each round.
Rounds equal the number of non-singleton clusters, so the long tail of small clusters each
pays two N-thread kernels and five graph nodes.

**Proposed change:** the sum of neighbor counts gives the exact edge count. If it fits a
memory budget, materialize the neighbor graph once; the loop then only touches adjacency.
Once the maximum count is small enough, hand off to the existing
`innerButinaLoopWithPruning` (`src/butina.cu:757-786`). Keep the current path as the
fallback for dense graphs.

**Risk:** needs a parity test of cluster IDs against the current output.

### CL-2 — Matrix Butina rescans the N×N hit matrix for every large cluster

- **Confidence:** High
- **Improvement:** Large (many clusters larger than the neighbor-list size; thousands of rounds at small list sizes)
- **Implementation:** Local to Moderate

**Location:** `src/butina.cu:56-80`, launched per iteration at `:739` inside the loop at
`:895-913`. The file's own TODO at `:29-32` points at this.

**What happens:** counts are recomputed from scratch each round, N_active × N byte loads
plus a gather per hit, although only the just-assigned points changed anything. Each round
reads about 1.6 GB at N = 40k.

**Proposed change:** two options that compose. Decremental: take the initial counts once,
append newly assigned indices to a member list, and run a row-driven decrement kernel.
Bit-pack the hit matrix and count with `popc(rowWord & activeWord)`.

**Risk:** none to results; counts stay exact, so the pinned tie-breaking is unaffected.

### CL-3 — k-means computes dead center columns; k-means++ pays for them 64 times

- **Confidence:** Medium (dead warps only help if the SM is tensor-throughput bound)
- **Improvement:** Medium to Large (K up to about 4k; k-means++ is the default init)
- **Implementation:** Local

**Location:** `src/kmeans.cu:312`, `:762-813`; `src/kmeans_mma.cu:149`, `:243-252`; `live`
is consulted only in the epilogue at `:261-262`.

**What happens:** every stage runs all tensor tiles in all warps regardless of how many of
the 256 columns are real. k-means++ calls `assign` with a small batch of centers per round,
so each of up to 64 rounds costs a full 256-center pass over N rows. The same loop
radix-sorts all N (key, id) pairs each round to take the top 1-16.

**Proposed change:** predicate the tile loads and tensor ops on the column being below
`numClusters` (bit-identical). Replace the sort with an argmax or top-k selection.

### CL-4 — k-means update re-accumulates every row with global atomics

- **Confidence:** Medium
- **Improvement:** Medium
- **Implementation:** Moderate

**Location:** `src/kmeans.cu:131-156`, driven by `:516-535`.

```cpp
atomicAdd(&clusterSums[word * 32 + bit], increment);
```

**What happens:** N × (set bits, about 50) global `atomicAdd`s per iteration into K × bits
counters, contended at small K, though after the first few iterations only a few percent of
labels change.

**Proposed change:** keep integer sums and sizes persistent plus the labels used at the last
update; add or subtract only rows whose label changed. Tanimoto needs a separate sums buffer
because it currently accumulates in place.

### CL-5 — DISE nearest pass re-tests leaders known to be beyond the cutoff

- **Confidence:** High
- **Improvement:** Medium (up to about half of the nearest pass; for AAP each skipped pair is a full Sinkhorn solve)
- **Implementation:** Local

**Location:** `src/diversity_picker_algorithms.cuh:114-131`, `:343-351`; source loops at
`src/diversity_pickers.cu:180`, `242`, `283` and `src/aap.cu:570`.

**What happens:** on entry `labels[c]` is the ordinal of the first leader that excluded c
(`src/diversity_pickers.cu:119-122`). Every leader with a smaller ordinal was tested against
c while c was active and was beyond the cutoff, so the nearest leader has ordinal at least
`labels[c]`.

**Proposed change:** start each candidate's source loop at `labels[candidate]`.

**Note:** complementary to the in-flight cutoff-prefilter branch, which skips by a bit-count
bound; this version is metric-agnostic and covers AAP.

### CL-6 — Fused Butina: two single-thread kernels per round can be folded

- **Confidence:** Medium
- **Improvement:** Small (moot if CL-1 is done)
- **Implementation:** One-liner

**Location:** `src/fused_butina.cu:319-321`, `:325-338`, launched at `:538` and `:551`.

**What happens:** `copyClusterStartKernel` and `recordClusterKernel` are separate graph nodes
each iteration; both can run in thread 0 of `selectNextCentroidKernel`. Five nodes become
three.

### CL-7 — Butina prune sorts every neighbor list every round

- **Confidence:** Medium (the phase-2 round count is unknown)
- **Improvement:** Small to Medium
- **Implementation:** Local

**Location:** `src/butina.cu:653-726`, launched per iteration at `:780-781`.

**What happens:** a full warp merge sort per unassigned point per round, with keys in
{0, 1}, to move valid neighbors to the front. Lists are already compact from the previous
round and most are unchanged.

**Proposed change:** count valid entries first; return if nothing changed, otherwise do a
ballot / popcount prefix compaction.

### CL-8 — AAP host preprocessing: `std::map` and RDKit accessors inside the DFS

- **Confidence:** High (for host time)
- **Improvement:** Medium (the file itself says this dominates host time)
- **Implementation:** Local

**Location:** `src/aap.cu:100-135`, `:224-255`.

```cpp
++counts[bin];   // std::map<std::int16_t, std::int32_t>
```

**What happens:** every enumerated path step does a tree-map lookup or insert plus six RDKit
accessor calls and a bond-code switch, although the per-edge token is constant per molecule.

**Proposed change:** build a flat (neighbor, token) adjacency per molecule once and run the
DFS on arrays; count into a reusable dense histogram with a touched list, sorted before emit.

### CL-9 — Fixed-order Butina: three kernels per cluster †

- **Confidence:** Low
- **Improvement:** Small to Medium (`reordering=False`, a non-default path)
- **Implementation:** Local

**Location:** `src/butina.cu:830-851`.

### CL-10 — RDKit-output conversions are per-element Python †

- **Confidence:** High
- **Improvement:** Small (`OutputMode.RDKIT` only)
- **Implementation:** One-liner

**Location:** `nvmolkit/clustering.py:89-93`; `nvmolkit/pickers.py:42`;
`nvmolkit/clustering.cpp:57-59`.

**Proposed change:** `members[members != centroid].tolist()`,
`tuple(indices.numpy().tolist())`.

---

## Conformer RMSD, 3D descriptors, TFD

No new kernel-level items were found in the descriptor families already covered by in-flight
branches. The moments, USR and DCLV kernels and the descriptor launch orchestration had
nothing worth reporting.

### D3-1 — Pairwise RMSD uses one 128-thread block per conformer pair

- **Confidence:** High
- **Improvement:** Large (drug-like sizes; little change for molecules of several hundred atoms)
- **Implementation:** One-liner (interim) to Major (thread-per-pair)

**Location:** `src/conformer_rmsd.cu:82`, `:836` (and `:815`); `:110-254`, `:412-451`.

```cpp
constexpr int kRmsdBlockSize = 128;
...
conformerRmsdBatchKernel<<<totalPairs, kRmsdBlockSize, 0, stream>>>(...)
```

**What happens:** each pair gets a 128-thread block whose atom loop is
`for (atom = tid; atom < numAtoms; atom += kRmsdBlockSize)`. For molecules under 128 atoms
every thread with `tid >= numAtoms` does no atom work, yet all 128 run 17 warp reductions and
several barriers. Centroids and centered squared norms depend on one conformer only, but they
are recomputed for each of the C − 1 pairs that conformer appears in.
`benchmarks/conformer_rmsd_bench.py` defaults to about 39.8M blocks.

**Proposed change:** interim, `kRmsdBlockSize = 32`; every use is expressed through the
constant. Fully: a per-conformer pre-pass that writes centered coordinates once; one thread
per pair with a serial atom loop for small molecules; the cooperative path only above an
atom-count threshold.

**Risk:** summation order changes, so results differ in the last bits. The interim constant
is shared with the first-conformer alignment kernels.

### D3-2 — EEM factorization: divide and modulo per matrix element

- **Confidence:** Medium
- **Improvement:** Medium (the EEM kernel, the only O(n³) per-conformer family)
- **Implementation:** Local

**Location:** `src/descriptors3d_eem.cuh:120-124`; the same pattern in the system build at
`:317-320`.

```cpp
for (int idx = static_cast<int>(threadIdx.x); idx < trailing; idx += blockDim.x) {
  const int row = k + 1 + idx / trailingCols;
  const int col = k + 1 + idx % trailingCols;
```

**What happens:** `trailingCols` and `blockDim.x` are runtime values, so each element pays an
integer divide and modulo, likely several times the cost of the three shared-memory accesses
and one multiply-subtract that are the real work.

**Proposed change:** keep the flattened layout but carry `(row, col)` incrementally, with the
row and column steps computed once per pivot step.

### D3-3 — EEM preprocessing copies every conformer just to kekulize

- **Confidence:** High
- **Improvement:** Small
- **Implementation:** One-liner

**Location:** `src/descriptors3d_mol.cpp:102`.

```cpp
RDKit::RWMol kekule(mol);
```

**Proposed change:** `RDKit::RWMol kekule(mol, /*quickCopy=*/true);`. Kekulization needs only
atoms, bonds and ring info, which a quick copy keeps.

### D3-4 — TFD matrix kernel: one block per molecule regardless of pair count

- **Confidence:** Medium (limited by regime)
- **Improvement:** Large (one or a few molecules with thousands of conformers; none for many-molecule batches)
- **Implementation:** Moderate

**Location:** `src/tfd/tfd_kernels.cu:217`, `:109`.

**What happens:** all conformer pairs of a molecule run on the 256 threads of one block, so a
single-molecule call uses one SM. The device-side `tfdWorkStarts` prefix array that a
pair-indexed grid needs is already built and uploaded (`src/tfd/tfd_transfer.cu:59`) but no
kernel reads it.

**Proposed change:** size the grid by pairs. While there, precompute `weight / maxDev` and
the per-molecule weight sum on the host.

### D3-5 — TFD weights: O(N³) distance matrix cached onto the caller's molecules †

- **Confidence:** Medium
- **Improvement:** Small to Medium (first calls only; repeat calls hit RDKit's cache)
- **Implementation:** Local

**Location:** `src/tfd/tfd_common.cpp:452`.

**What happens:** RDKit's `getDistanceMat` runs Floyd-Warshall and stores N² doubles and N²
ints as properties on the input molecule, which is also why `buildTFDSystem` must reject
duplicate molecules.

**Proposed change:** compute all-pairs bond distances with a BFS per atom into a local
buffer, emulating RDKit's value for unreachable atoms.

### D3-6 — Batch RMSD: per-molecule device allocations and Python wrappers †

- **Confidence:** Medium
- **Improvement:** Small to Medium (many molecules with few conformers; square output adds five torch ops per molecule)
- **Implementation:** Local

**Location:** `src/conformer_rmsd_mol.cpp:139-151`; `nvmolkit/conformerRmsd.cpp:69-73`;
`nvmolkit/conformerRmsd.py:243-246`.

**Proposed change:** one flat output buffer written at the existing pair offsets; return one
array and build per-molecule results as slices, as TFD does (`nvmolkit/tfd.py:70-78`).

### D3-7 — Conformer coordinate extraction; TFD handles coordinates three times †

- **Confidence:** Medium
- **Improvement:** Small
- **Implementation:** Local

**Location:** `src/conformer/conformer_coord_upload.cpp:99-104`;
`src/tfd/tfd_common.cpp:662-670`, `:781`, `:806-809`.

**What happens:** `Conformer::getAtomPos` re-validates per atom where `getPositions()`
validates once. TFD additionally fills a per-molecule vector, zero-fills the full batch
array serially, then copies into it.

---

## Python layer

Most of the binding layer is dispatch that runs once per call and is confirmed negligible:
fingerprints, GPU similarity, the search index, `hasSubstructMatch` /
`countSubstructMatches`, MCS, `EmbedMolecules`, TFD and descriptors all return flat buffers
with the GIL released. The exceptions are below, plus SUB-4 (the `getSubstructMatches` CSR
build), which is listed under substructure.

### PY-1 — MMFF wrapper types every molecule three times, twice under the GIL

- **Confidence:** High
- **Improvement:** Medium to Large (many molecules with 1-10 conformers each; diluted at hundreds of conformers)
- **Implementation:** Local

**Location:** `nvmolkit/mmffOptimization.py:167-171`, `:191-193`;
`nvmolkit/_mmff_bridge.py:40-45`; third typing at
`src/minimizer/mmff_minimize.cpp:75-77`, `:252`.

```python
elif not AllChem.MMFFHasAllMoleculeParams(mol):
...
return [default_rdkit_mmff_properties(mol) for mol in molecules]
```

**What happens:** `MMFFHasAllMoleculeParams` copies the whole molecule, all conformers
included, then builds a full `MMFFMolProperties` and discards both. With the default
`properties=None`, a second full `MMFFMolProperties` is built per molecule only so that
scalar settings, which equal the defaults, can be read back. Both run in a serial Python
loop. C++ then types a third time, in parallel. `nvmolkit/batchedForcefield.py:589-598` has
the same default-properties typing, and `nvmolkit/uffOptimization.py:113` runs
`UFFHasAllMoleculeParams` per molecule in Python although C++ rechecks.

**Proposed change:** for `properties=None`, build the default transport directly. Move
validation into one parallel, GIL-released C++ pass that returns the invalid indices, keeping
the `ValueError` payload, and reuse the properties it builds.

### PY-2 — Batched forcefield `minimize()` builds a force field it never uses

- **Confidence:** High
- **Improvement:** Medium to Large (the object API, which is the only route to constrained minimization)
- **Implementation:** Local

**Location:** `nvmolkit/batchedForcefield.py:494`; `nvmolkit/batchedForcefield.cpp:294-318`
(constructor), `:428-456` (MMFF build), `:611-640` (UFF), `:328-363` (minimize).

**What happens:** the constructor runs `buildForcefield()` under the GIL, single-threaded:
typing and full terms per molecule, a deep copy per conformer, and an upload of the whole
system to one GPU. `minimize()` then calls `MMFFMinimizeMoleculesConfs(mols_, ...)`, which
redoes all of that in parallel batches and never touches the built object. Only
`computeEnergy` / `computeGradients` use it, and the docs call those the non-performant path.
After a host-output minimize, all conformers are re-read and re-uploaded. Every added
constraint marks the object dirty, so the whole build repeats.

**Proposed change:** build the force field and device buffers lazily on the first
`computeEnergy` / `computeGradients`; mark positions stale after `minimize`.

### PY-3 — Clustering, picker and CPU-similarity bindings hold the GIL

- **Confidence:** High (on the facts)
- **Improvement:** Large for multi-threaded callers (these APIs are one GPU per call, so Python threads are the only route to multi-GPU); none for single-threaded callers
- **Implementation:** One-liner per binding

**Location:** `nvmolkit/clustering.cpp`: `bitbirch` (170-190), the leader / maxmin / dise
family (391-548), `butina` (551-578), `fused_butina` (587-619), k-means (626-708).
`nvmolkit/DataStructs.cpp`: the CPU raw-buffer functions (289-321) and the search index
build and search (147-185). Only the AAP entry points release it (`clustering.cpp:261`,
`296`, `336`, `375`).

**Proposed change:** parse the dicts and first picks first, wrap the native call in
`ScopedGilRelease`, build Python objects after. Related:
`nvmolkit/fingerprints.cpp:83` uses a function-static mutex per bit count, which serializes
distinct generator objects of the same size across threads.

### PY-4 — Anchored constraints snapshot coordinates as nested Python lists †

- **Confidence:** Medium
- **Improvement:** Medium (constrained workloads only; zero for unconstrained use)
- **Implementation:** Local

**Location:** `nvmolkit/batchedForcefield.py:420-428`;
`nvmolkit/batchedForcefield.cpp:238-255`; `nvmolkit/boost_python_utils.h:75-88`.

**What happens:** every position constraint, and every relative distance, angle or torsion
constraint, rebuilds a conformers × 3·atoms list of Python floats and compares it to the
previous snapshot; at build time C++ extracts each float individually.

**Proposed change:** keep each snapshot as one contiguous float64 array and hand C++ a
buffer.

---

## Bugs

Not the focus of this review. Items in the first group had their code re-read; the second
group was reported by area reviewers and not re-read.

### Re-read

| Location | Issue |
|---|---|
| `src/minimizer/fire_minimizer.cu:876-906` | **Data race in FIRE batched.** The active list is compacted every iteration but the block count is refreshed only at a poll (every 8th iteration). `cub::DeviceSelect::Flagged` writes only the selected prefix, so the tail keeps stale entries: `[0,1,2,3]` becomes `[0,2,3,3]` and two blocks update system 3 concurrently. Tests set the poll interval to 1, which hides it. MIN-6 fixes it. |
| `nvmolkit/substructure.cpp:183-195` | CSR offsets and counters are `int32_t`; they wrap silently once total matched atom indices exceed 2³¹ − 1. |
| `src/substruct/substruct_search.cu:740`, `757` | `static_cast<int>(maxMatchIndicesPerMiniBatch)` truncates for large `batchSize × 128 × maxQueryAtoms`; the pinned-RAM guard uses the truncated value. |
| `src/minimizer/bfgs_common.cpp:55-57` | The `batchesPerGpu == -1 ? 4` default is dead. With −1 the next line picks `omp_get_max_threads()` concurrent GPU batch threads for MMFF/UFF, where ETKDG uses 4 per GPU. |
| `src/etkdg.cpp:549-556` | Failure counts are indexed by size-sorted molecule index, not input order, and every attempt lands in the molecule's first slot. Only reachable through the C++ `failures` pointer. |
| `src/minimizer/mmff_minimize.cpp:253-257` | MMFF passes `confId=-1`, so the non-bonded cutoff filter uses the first conformer for all conformers. Harmless at the default of 100 Å. |
| `src/minimizer/bfgs_minimize.cu:559-567` | `hessianStarts` accumulates `(dim × N)²` in `int`; overflows for large batches of large molecules. |

### Reported, not re-read

| Location | Issue |
|---|---|
| `src/substruct/molecules.cpp:762`, `775` | The limit check is `> 256` but `numInstructions` is `uint8_t`; a query atom with exactly 256 instructions wraps to 0 and evaluates as a wildcard. |
| `src/substruct/substruct_search_internal.cpp:83` | `miniBatchSize * numBuffersPerBlock * kOverflowEntriesPerBuffer` in `int`; overflows for the GSI backend at batch ≥ 524,288. |
| `src/substruct/substruct_search.cu:246` | The depth-0 label kernel is handed `recursiveMatchBits` while another stream zeroes and paints it. Benign today; pass `nullptr`. |
| `src/minimizer/mmff_minimize.cpp:71-83`, `252` | If the same `ROMol*` appears twice in the input, two threads can construct `MMFFMolProperties` on it concurrently, and its conformers are optimized twice. |
| `src/minimizer/fire_minimize_permol_kernels.cu:133` | `const double fi = molGrad[i];` makes the power and gradient-norm products fp64 in the SINGLE kernel. |
| `src/minimizer/bfgs_minimize_permol_kernels.cu:169`, `857-860` | When lambda falls below `lambdaMin` the per-molecule kernel keeps the sub-minimum trial point; the batched path and RDKit restore the old point. |
| `src/tfd/tfd_common.cpp:89-100` | `getMorganGenerator` returns an owning raw pointer that is never deleted: one generator leaks per molecule per call. |
| `src/tfd/tfd_common.cpp:750-771` | `totalPos`, `totalDiheds`, `totalTfdOuts` are unchecked `int` sums. |
| `nvmolkit/conformerRmsd.cpp:70-71` | `nc * (nc - 1) / 2` in `int` overflows above about 46,341 conformers. |
| `src/utils/device_vector.h:130`, `171` | `size > size_ - firstElementDevice` underflows when `firstElementDevice > size_`, so the bounds check passes. |
| `src/mcs/fmcs_cuda/fmcs_kernel.cuh:177-180` | The MCS timeout is checked only at the top of a round; the stage-2 loop and the exact DFS are not interruptible. |
| `src/mcs/mcs_search.cu:620-624` | Overflowed MCS pairs are re-run through RDKit one at a time on the runner thread. |
| `src/forcefields/dist_geom.cu:37` | The SINGLE upload passes a temporary vector to an async copy and destroys it at once. Safe only because pageable copies are staged before the call returns. |
| `src/forcefields/dist_geom_kernels_device.cuh:54-66` and others | The fp64 instantiation computes several DG gradient terms in `float`. Looks deliberate. |
| `src/utils/macros_ptx.cuh:71`, `99` | Tests `__CUDA__ARCH__` (extra underscore), so the `cp.async` path never compiles in. The helpers are currently unused. |
| `nvmolkit/similarity.py:317-318` | Docstring says search scores match `crossTanimotoSimilarity` exactly; on sm_80+ the cross-similarity values are float32 widened to double. |

---

## Excluded: already in flight

Not reported because an unmerged branch already covers it:

- **MMFF block-per-molecule kernels:** by-value parameters, layout, fused angle-bend and
  stretch-bend, vector loads, block size from wave count, multiple-angle torsions, fp64
  reciprocals, molecule ordering, gradient accumulation schemes.
- **UFF block-per-molecule kernels:** block size, bonded list, by-value parameters, energy
  staging, fp64 reciprocals, planar gradient, vdW fold.
- **DG/ETK kernels:** by-value parameters, fp64 division, fused evaluation, pair gradients,
  vector reductions, removal of unused per-term energy kernels.
- **Descriptors:** GETAWAY (clustering, launch overlap, shared memory), pairwise
  RDF/MORSE/AUTOCORR (pair records, FP64 accumulation), WHIM/PBF (block per conformer,
  symmetry search, batching, PCA reuse, Jacobi).
- **AAP:** shared-memory sizing, Sinkhorn forms, sorted join.
- **Pickers and fused Butina:** sparse hit tables, cutoff prefilter, vector pair tests.
- **Other:** CUDA memory pool release threshold; substructure overflow-buffer skip; the
  lock-free MCS seed queue and seed dedup experiments; warp reductions; the nanobind port.

## Reviewed with nothing to report

- **Minimizers:** the per-molecule BFGS and FIRE kernels (already a single device-side loop
  with the deferred Hessian pass); CUDA graph use (none in the minimizers).
- **Force fields:** fp32 kernel helpers (no double-precision leakage found);
  `forcefield_constraints`; per-batch upload mechanics (real but well under 1% of batch
  time).
- **ETKDG:** stereochemistry check kernels; per-stage failure bookkeeping; RDKit-mode
  write-back; scheduler lock contention.
- **Substructure:** `pattern_screen.cu`; preprocessing-thread contention; the mini-batch
  planner; query-side flattening; GIL handling during search.
- **MCS:** pair load, phase 1 and phase 3; stream use; the incumbent lock.
- **Fingerprints:** Morgan invariant extraction; work dispatch; the chunked device-to-host
  design; kNN top-k merge and pruning logic.
- **Clustering:** BitBIRCH (no obvious algorithmic waste); MaxMin (already incremental); the
  tensor assign kernel body apart from CL-3.
- **Descriptors:** moments, USR and DCLV kernels; launch orchestration; result conversion.
- **Utilities:** `AsyncDeviceVector` / `PinnedHostVector` hot-path use; `ThreadSafeQueue`;
  the executor ring; OpenMP helpers; `duplicate_molecules.h`.
