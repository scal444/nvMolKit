# nvMolKit performance review: unified proposal

Fable's draft of the merged list. It combines Fable's review
(`fable_5_2_perf_review:PERFORMANCE_REVIEW.md`, IDs such as `F MIN-1`) and GPT's review
(`gpt_6_3_perf_evaluation:PERFORMANCE_REVIEW.md`, IDs such as `G 2b`). Both cover upstream
`main` at `ef273e88`, exclude `rdkit_extensions` and the eigensolver, and come from source
inspection only: nothing was built, run or measured. Line numbers refer to that commit.

The detailed write-up of each finding stays in the two source reviews; this file is the
agreed list, the agreed ratings and the conditions each change must meet. Points still under
discussion are in `PERFORMANCE_COMMENTARY.md` on each branch.

## Ratings

- **Conf** (confidence that the change is a net gain on the workload named): High, Medium,
  Low.
- **Gain** (size of the gain on that workload): Large, Medium, Small. Gains of overlapping
  proposals do not add.
- **Work** (size of a behavior-preserving implementation): Small (a line to one function),
  Medium (a new kernel or coordinated edits), Large (changes data ownership, scheduling or
  several interacting paths).

A range such as `S–L` means the rating depends on a condition given in the row.

Other marks:

- **†** on a Fable ID: reported by one of Fable's area reviewers; Fable did not re-read the
  code line by line.
- **◦** on a GPT ID: Fable has not re-read the code. Every other GPT item listed here was
  re-read by Fable and the facts hold.
- **Branch**: a local branch that already touches the same mechanism. A branch is overlapping
  work, not proof of a measured gain or of complete coverage.

## Where to start

These are the entries with High confidence and Large gain, or that set the code path for a
whole workload.

1. **MIN-1** — batched minimizers evaluate the force field for systems that are finished.
2. **MIN-4** — batched FIRE computes each gradient twice.
3. **FF-1** — UFF rebuilds the force field for every conformer.
4. **SUB-3**, **SUB-7** — unlimited-match overflow and recursive-SMARTS library queries fall
   off the fast path.
5. **FP-1**, **FP-13** — cross-similarity stores float64 that holds float32; a top-k search
   with few queries runs on one block.
6. **CL-2**, **D3-1a**, **D3-4** — matrix Butina recount, RMSD block size, TFD one block per
   molecule.
7. **PY-1**, **PY-2**, **PY-3** — MMFF wrapper typing, the unused force-field build, the GIL.

One-line changes worth doing regardless of size: MIN-3, MIN-6, MIN-7, MIN-9, MIN-15, FF-2,
FF-6, ETK-1, FP-3, D3-3.

## Minimizers (BFGS and FIRE)

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| MIN-1 | Batched BFGS and FIRE evaluate the force field for systems that have converged, and every line-search trial re-evaluates the whole batch. The mask passed down is the caller's fixed mask. | `bfgs_minimize.cu:1141-1166`, `1192-1231`; `fire_minimizer.cu:1017-1036` | F MIN-1, F MIN-2, G 2b | High | Large | Medium | |
| MIN-2 | Each line-search trial waits on a count read back to the host. A conditional graph would keep the loop on the device. | `bfgs_minimize.cu:766-780`, `1135-1149` | G 2c | Medium | Medium | Large | |
| MIN-3 | The first line-search completion check cannot succeed; a post-tested loop saves a reduction, readback and sync per outer iteration. | `bfgs_minimize.cu:1141` | F MIN-7, G 2a | High | Small | Small | |
| MIN-4 | Batched FIRE evaluates the gradient twice per step; for most systems the second is at unchanged positions. | `fire_minimizer.cu:872-879`, `219-228` | F MIN-3 | High | Large | Small–Medium | |
| MIN-5 | The MMFF backend (per-molecule or batched) is chosen per batch, and batches are cut in input order, so one large molecule moves a whole batch to the slower path. | `bfgs_minimize.cu:57-62`; `mmff_minimize.cpp:208-219` | F MIN-4 | Medium | Large | Small–Medium | `perf-campaign-mmff-molecule_ordering` orders blocks inside the kernel, a different mechanism |
| MIN-6 | Batched FIRE compacts the active list every iteration but reads the count every eighth. | `fire_minimizer.cu:879-883` | F MIN-6 | High | Small | Small | `fix/fire-batched-active-count` (`bd0c1bc3`) |
| MIN-7 | The inverse Hessian is zeroed twice at initialization, and `resize` copies contents that are then overwritten. | `bfgs_minimize.cu:570-571`; `device_vector.h:88-108` | F MIN-8, G 10 | High | Small | Small | |
| MIN-8 | The batched inverse-Hessian update makes two to three passes over the matrix. | `bfgs_hessian.cu` | F MIN-5 † | Medium | Medium | Large | `codex/bfgs-global-fused-direction` (`9ddb5845`) |
| MIN-9 | Batched BFGS clears energies and gradients before evaluations that overwrite them (MMFF and UFF assign every output). | `bfgs_minimize.cu:1108-1110`, `1143`, `1154`; `mmff_kernels.cu:1055-1129` | G 12 | High | Small | Small | |
| MIN-10 | Line-search kernels store each coordinate through two pointers that alias the same buffer. | `bfgs_minimize.cu:234-287` | G 11 | Medium | Small | Small | |
| MIN-11 | Both backends update the inverse Hessian and build a direction after the last permitted step. | `bfgs_minimize.cu:1156-1158`; `bfgs_minimize_permol_kernels.cu:905-921` | G 24 | High | Small | Small | |
| MIN-12 | The per-molecule kernel reduces six dot products with six sequential block reductions. | `bfgs_minimize_permol_kernels.cu:446-472` | G 25 | Medium | Small | Small | |
| MIN-13 | The per-molecule kernel writes an identity matrix and then reads it back for the first products. | `bfgs_minimize_permol_kernels.cu:739-753` | G 23 | High | Small | Medium | |
| MIN-14 | The pending per-molecule update uses three vectors where two suffice (the two `hh^T` terms cancel). | `bfgs_minimize_permol_kernels.cu:329-420`, `438-511` | G 22 | Medium | Small | Medium | |
| MIN-15 | FIRE gathers per-atom masses even when `useMass` is false. | `mmff_minimize.cpp:551`, `570`; `uff_minimize.cpp:400`, `435` | G 44 | High | Small | Small | |

Conditions:

- **MIN-1:** masked MMFF kernels write zero for masked systems and the loop clears the output
  before each trial, so accepted energies need their own storage, and the final gradient of
  a system that has just converged must be kept.
- **MIN-4:** keep the first gradient in its own buffer and use the second only for systems
  the pre-kick moved. Atomic accumulation order already makes a recomputed gradient differ in
  the last bits, so reuse is not bitwise identical to today.
- **MIN-5:** the positional device-input index must be permuted with the molecules.
- **MIN-6:** compact once, after the optional stuck check and immediately before the count
  readback, as `bd0c1bc3` does.
- **MIN-13, MIN-14:** MIN-14 changes rounding relative to RDKit's three-term formula; decide
  on it with the RDKit parity tests in hand. Both save a fraction of one pass per iteration
  or a few passes per minimization, in a kernel dominated by the matrix load and store.

## Force-field setup and transfers (MMFF, UFF, DG)

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| FF-1 | UFF rebuilds the whole force field for every conformer; topology terms depend only on the molecule. | `uff_minimize.cpp:180-183`, `406-409`; `batchedForcefield.cpp:625-628` | F FF-1 | High | Large | Medium | |
| FF-2 | `appendOffsetIndices` reserves the exact new size on every append, which defeats geometric growth. | `uff.cu:140-145` | F FF-2 | High | Medium | Small | |
| FF-3 | Force-field contributions are deep-copied per conformer, twice on the MMFF path. | `mmff_minimize.cpp:267`, `558`; `mmff.cu:389-390`; `uff.cu:463` | F FF-3, G 7 | High | Small–Medium | Small | |
| FF-4 | Interaction tables are replicated per conformer with batch-global indices, on the host and on the GPU. | `mmff.cu:402-517`; `dist_geom.cu:292-295` | F FF-4, G 28 | Medium | Medium–Large | Large | |
| FF-5 | DG term tables reserve the exact size on every add. | `dist_geom.cu:286-290` | F FF-5 | Medium | Small | Small | |
| FF-6 | Device-input minimization uploads host coordinates, then overwrites all of them. | `mmff_minimize.cpp:293-303`, `324-335`; `uff_minimize.cpp:190-211` | G 15a | High | Small | Small | |
| FF-7 | The device-input broadcast issues one device copy per conformer. | `ff_device_collect.cpp:240-268` | G 15b | High | Small–Medium | Medium | |
| FF-8 | Device coordinate collectors reallocate and copy everything collected so far on each append. | `device_vector.h:88-108`; `ff_device_collect.cpp:83-85`; `etkdg_device_collect.cu:143` | G 6 | High | Medium | Small–Medium | |
| FF-9 | Device-output convergence flags go device to host to device, with two stream syncs per batch. | `ff_device_collect.cpp:98-166` | G 16 | High | Small | Small | |
| FF-10 | Batched energy and gradient launchers allocate, upload and free two pointer tables per evaluation. | `mmff_kernels.cu:1132-1172`; `uff_kernels.cu:608-648`; `dist_geom_kernels.cu:1073-1107` | G 1 | High | Medium | Medium | `perf-campaign-mmff-batched_1_by_value_params`, `perf-campaign-uff-by_value_params`, `perf-campaign-dg_etk-by_value_params` remove them |
| FF-11 | MMFF van der Waals and electrostatic terms walk separate lists of largely the same atom pairs. | `mmff_kernels_device.cuh:185-232`, `570-648` | G 29 ◦ | Medium | Medium | Large | the `perf-campaign-mmff-batched_*` branches edit the same kernels |
| FF-12 | UFF van der Waals takes a square root and four divides per pair where one reciprocal of the squared distance serves. | `uff_kernels_device.cuh:517-572` | G 30 | Medium | Small–Medium | Small | `perf-campaign-uff-fp64_rcp` (`d405bf67`) and `perf-campaign-uff-vdw_fold` (`21f79382`) edit the same function for other reasons |

Conditions:

- **FF-1:** `constructForcefieldContribs` lives in `rdkit_extensions`, which is to stay near
  upstream. Without editing it, the version available is: build once per molecule with the
  distance filter off, then apply the per-conformer `dist < threshold` filter in nvMolKit
  code, and fall back to the full build when an SP3D degree-5 atom is present.
- **FF-8:** device-output mode only. The copy volume is quadratic in appends per collector,
  but device-to-device copies are fast, so the rating is Medium, not Large.

## ETKDG pipeline

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| ETK-1 | Preprocessing runs with a static schedule over a size-sorted array, so the first threads get all the large molecules. | `etkdg.cpp:187-189` | F ETK-1, G 18c | High | Medium | Small | |
| ETK-2 | Device output maps sorted molecules back to input slots with a quadratic scan. | `etkdg.cpp:172-183` | F ETK-2, G 18a | High | Small–Large (grows with molecule count) | Small | |
| ETK-3 | Retries of large molecules ride in batches of small molecules. | `etkdg_impl.cpp:330-338` | F ETK-3 | Medium | Large | Small | |
| ETK-4 | `EmbedArgs` is deep-copied for every conformer attempt. | `etkdg.cpp:343`; `embedder_utils.cpp:74-111` | F ETK-4, G 18b | High | Small–Medium | Small–Medium | |
| ETK-5 | DG term tables are uploaded twice per batch. | `etkdg_stage_distgeom_minimize.cu:193-199`, `237` | F ETK-5 | High | Small | Small | |
| ETK-6 | The DG stage restarts every active system when any one is unconverged. | `etkdg_stage_distgeom_minimize.cu:57-62`, `204-212` | F ETK-6 | Medium | Small | Small | |
| ETK-7 | Force-field terms are built serially on dispatch threads; the caches are never evicted. | `etkdg.cpp:304-307` | F ETK-7 | Medium | Small–Medium | Small | |
| ETK-8 | Eigen-path coordinate generation allocates per-attempt temporaries and uploads from pageable memory (`useRandomCoords=False` only). | `coord_gen.cu:231-285` | F ETK-8 | Medium | Medium | Small | |
| ETK-9 | RMS pruning runs `getMolSelfMatches` serially, and the kernel recomputes centroid and norm for every symmetry map. | `device_conformer_pruning.cpp:85-97`; `conformer_rmsd.cu:603-714` | F ETK-9, G 26 (second part) | Medium | Small–Medium | Small | |
| ETK-10 | Preprocessing and GPU phases never overlap. | `etkdg.cpp` | F ETK-10 | Medium | Medium–Large | Large | |

Not in the list: **G 8** (limit surplus ETKDG attempts). See "Contested" below.

## Substructure search

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| SUB-1 | The AND-only label fast path is unreachable because every query atom is given a tree. | `graph_labeler.cuh:100`; `molecules.cpp:1560`, `1638` | F SUB-1 | High | Medium | Small | |
| SUB-2 | The kernel tier is picked from the largest molecule in the batch or library. | `substruct_search.cu:161-163` | F SUB-2 | Medium | Medium–Large | Medium | |
| SUB-3 | Unlimited-match searches that overflow the output buffer fall back to serial RDKit. | `minibatch_planner.cpp:30-33`; `substruct_search_internal.cpp:339-343`; `substruct_search.cu:1303-1305` | F SUB-3 | High | Large | Small–Medium | `perf/substruct-dfs-skip-overflow-buffers` |
| SUB-4 | Results use one heap vector per match, and the CSR arrays are rebuilt under the GIL. | `substruct_results.h:70`; `substruct_search_internal.cpp:372-376`; `nvmolkit/substructure.cpp:185-198` | F SUB-4 | High | Medium | Small–Large | |
| SUB-5 | `uniquify` runs serially with `std::set<std::vector<int>>`. | `substruct_search.cu:1028-1058` | F SUB-5 | High | Medium | Small | |
| SUB-6 | The library pinned pool is smaller than the executor count. | `substruct_search.cu:738` | F SUB-6 | Medium | Small–Medium | Small | |
| SUB-7 | Library queries with recursive SMARTS discard the fingerprint screen. | `substruct_search.cu:1248-1256` | F SUB-7 | High | Large | Medium | |
| SUB-8 | Recursive sub-patterns are deduplicated per query only. | `recursive_preprocessor.cu:50` | F SUB-8 | Medium | Medium | Medium | |
| SUB-9 | The match buffer is dense and sized for the worst case. | `substruct_search.cu:735` | F SUB-9 | Medium | Small–Medium | Small–Medium | |
| SUB-10 | Each target is walked twice on the host. | `substruct_search.cu:909`, `933` | F SUB-10 | Medium | Small–Medium | Small | |
| SUB-11 | Simple queries could build candidate masks inside the DFS warp, removing the label launch and the matrix traffic. | `graph_labeler.cuh:91-160`; `substruct_dfs.cuh:248-284` | F SUB-11, G 31 | Medium | Medium–Large | Medium–Large | |
| SUB-12 | Library molecules that only RDKit can match are searched serially. | `substruct_library.cpp:637-649` | F SUB-12 | Medium | Small | Small | |
| SUB-13 | `hasMatch`, `countMatches` and `maxResults` search every candidate and build sorted ID lists before truncating; the Python list is built per element. | `substruct_library.cpp:368-377`, `604-706` | F SUB-13 †, F SUB-17 †, G 34a | High | Medium–Large | Medium | |
| SUB-14 | In a Boolean search, lanes keep exploring after another lane has found a match. | `substruct_dfs.cuh:457-500` | F SUB-14, G 33 | Medium | Small–Medium | Small | |
| SUB-15 | Dead per-mini-batch transfers. | | F SUB-15 † | High | Small | Small | |
| SUB-16 | DFS setup decodes bonds byte-wise and always uses a 128-bit depth bitset. | | F SUB-16 † | Low | Small | Small | |
| SUB-17 | Candidate masks admit two cheap necessary conditions before DFS (neighbor count, union size). | `graph_labeler.cuh:129-160`; `warp_dfs.cuh:103-127` | G 32 ◦ | Medium | Medium | Small | |
| SUB-18 | The library screen compacts survivors on the GPU, then copies them to the host to plan the search. | `pattern_screen.cu:161-179`; `substruct_library.cpp:659-706` | G 34b | High | Medium | Large | |

Conditions:

- **SUB-1:** gate the fast path on a proven plain-mask leaf. SUB-11 is a separate, larger
  change.
- **SUB-3:** exact counts cover output overflow only. Overflow of a partial search is a
  different case and keeps its fallback.
- **SUB-14:** a warp collective inside divergent backtracking is unsafe; publish success in
  a per-warp flag and poll it. Existence queries only.

## Maximum common substructure

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| MCS-1 | Sixteen warp-groups per pair. | `fmcs_match.cuh:81` | F MCS-1 | Medium | Large | Small | |
| MCS-2 | Stage 2 re-proves failures that monotonicity already implies. | `fmcs_kernel.cuh:338-380` | F MCS-2 | Low | Medium | Small | `mcs_phase2_lockfree` edits the same stage |
| MCS-3 | Host preprocessing rebuilds both molecular graphs and label maps for every pair, mostly serially. | `fmcs.cu:685-736`; `fmcs_policy.cuh:112-118`; `mcs_search.cu:489-554` | F MCS-3, G 9a | High | Medium–Large | Medium | |
| MCS-4 | A seed-queue slab is allocated per pair. | `fmcs.cu:409` | F MCS-4 | Medium | Small–Medium | Small | |
| MCS-5 | Two small trims on the per-child path. | | F MCS-5 † | High | Small | Small | |
| MCS-6 | The DFS stack top lives in local memory. | | F MCS-6 † | Low | Small | Small | |
| MCS-7 | Shared block state is larger than needed. | | F MCS-7 † | Low | Small–Medium | Small–Medium | |
| MCS-8 | All pair preparation finishes before any GPU runner starts. | `mcs_search.cu:702-755` | G 9b | Medium | Medium | Large | |
| MCS-9 | Python builds every all-pairs tuple and the binding converts each back. | `nvmolkit/mcs.py:384-427`; `nvmolkit/mcs.cpp:90-104` | G 42 | High | Small | Medium | |

Conditions:

- **MCS-1:** the occupancy argument is unmeasured.
- **MCS-2:** iterating upward may give up early incumbent pruning; that is why confidence is
  Low.

## Fingerprints and similarity

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| FP-1 | Cross-similarity computes float32 and stores float64. | `load_store.cuh:253-275`; `similarity_kernels.cu:240`, `271` | F FP-1 | High | Large | Medium | |
| FP-2 | The N×M host result is zero-filled before being overwritten; the one-shot path copies to pageable memory. | `similarity.cpp:126-128`, `157` | F FP-2 | High | Medium | Small | |
| FP-3 | The Morgan history search scans a slab that is never written, a dead-atom scan, and lanes that are already dead; the last radius writes history nothing reads. | `morgan_fingerprint_kernels.cu:399-414` | F FP-3, G 5b | High | Medium | Small | |
| FP-4 | Morgan in-round deduplication searches all earlier sorted entries where an adjacent comparison suffices. | `morgan_fingerprint_kernels.cu:387-390` | F FP-4, G 5a | High | Medium | Small | |
| FP-5 | Tensor-core similarity recomputes the union per fragment where row popcounts give it. | `similarity_op.cuh:38-66` | F FP-5, G 17 | Medium | Medium | Medium | |
| FP-6 | The top-k tile load divides and takes a modulus per element. | `fingerprint_search.cu:277-282` | F FP-6 | Medium | Small–Medium | Small | |
| FP-7 | The Morgan CPU worker walks every molecule's atoms twice. | | F FP-7 † | Medium | Small–Medium | Small | |
| FP-8 | `pack_fingerprint` and `unpack_fingerprint` build int64 temporaries. | `fingerprints.py:43-47`, `78-81` | F FP-8 † | High | Medium | Small | |
| FP-9 | Morgan seen-neighborhood scratch belongs in shared memory. | | F FP-9 † | Medium | Small–Medium | Medium | |
| FP-10 | The Morgan CPU side fills pinned batch buffers to the worst case each batch. | | F FP-10 † | Medium | Small | Small | |
| FP-11 | Top-k scoring uses scalar popcount where tensor tiles exist. | | F FP-11 † | Low | Large | Large | |
| FP-12 | `FlatBitVect` and `ExplicitBitVect` convert bit by bit. | | F FP-12 † | High | Small | Small | |
| FP-13 | The top-k search launches `ceil(queries / 8)` blocks whatever the library size, so a search with few queries uses one block. | `fingerprint_search.cu:36-48`, `411-412` | G 3 | High | Large (few queries) | Medium | |
| FP-14 | One lane clears and writes each Morgan fingerprint. | `morgan_fingerprint_kernels.cu:245-247`, `430-432` | G 13 | High | Small | Small | |
| FP-15 | Morgan provisions all three size-class buffers, and pinned staging at 128 atoms per molecule, for every worker. | `morgan_fingerprint_gpu.cpp:215-275` | G 14a | High | Small–Medium | Medium | `fix/morgan-scratch-sizing` (`33024965`) |
| FP-16 | Each Morgan dispatch clears and uploads full capacity where only a live prefix is used. | `morgan_fingerprint_gpu.cpp:449-545` | G 14b ◦ | High | Small | Small | |
| FP-17 | Morgan adjacency uses two 16-bit arrays at a 16-byte stride per lane; packing and transposing halves it. | `morgan_fingerprint_kernels.cu:104-129`, `198-215` | G 27 ◦ | Medium | Small–Medium | Medium | |

Conditions:

- **FP-1:** opt-in through a `dtype` option. The path before sm_80 computes true doubles, so
  a float result changes its values at the 1e-8 level.
- **FP-13:** preserve the exact ranking, lower-index tie break, threshold, self exclusion and
  padding.

## Clustering and pickers

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| CL-1 | Fused Butina discards the neighbor masks after counting and redoes pair comparisons each round. | `fused_butina.cu:137-252`, `343-389` | F CL-1, G 35 | Medium | Large | Large | |
| CL-2 | Matrix Butina recounts the N×N hit matrix for each large cluster. | `butina.cu:56-80` | F CL-2 | High | Large | Small–Medium | |
| CL-3 | k-means assignment multiplies center columns that are dead. | `kmeans_mma.cu:243-252` | F CL-3 (first part) | Medium | Medium | Small | |
| CL-4 | k-means++ seeding runs the general 256-center assignment kernel for one to sixteen centers per round. | `kmeans.cu:762-782`; `kmeans_mma.cu:148-257` | F CL-3, G 20 | High | Medium–Large | Medium | |
| CL-5 | k-means++ seeding radix-sorts every row each round to pick a handful of seeds. | `kmeans.cu:793-803` | F CL-3, G 21 | High | Medium–Large | Medium | |
| CL-6 | The k-means update uses global atomics every iteration. | `kmeans.cu:131-156` | F CL-4 | Medium | Medium | Medium | |
| CL-7 | The DISE nearest pass can start at `labels[candidate]`. | `diversity_picker_algorithms.cuh:114-131` | F CL-5 | High | Medium | Small | `rework/perf-campaign-pickers-hit_tables_3_cutoff_prefilter` uses a different bound |
| CL-8 | Fused Butina launches two single-thread kernels per round. | | F CL-6 | Medium | Small | Small | |
| CL-9 | Butina prune sorts every neighbor list every round. | `butina.cu:653-726` | F CL-7 | Medium | Small–Medium | Small | |
| CL-10 | AAP path enumeration walks RDKit objects and a `std::map` per extension. | `aap.cu:85-144` | F CL-8, G 40 | High | Medium–Large | Medium | |
| CL-11 | Fixed-order Butina uses three kernels per cluster. | | F CL-9 † | Low | Small–Medium | Small | |
| CL-12 | RDKit-output conversions are per-element Python. | | F CL-10 † | High | Small | Small | |
| CL-13 | The fused Butina initial count loads the same 64 rows for each of two column groups. | `fused_butina.cu:150-190` | G 36 | Medium | Small–Medium | Small | |
| CL-14 | AAP normalization exponentiates every cell on every row and column pass. | `aap.cu:449-469` | G 37 | Medium | Large | Medium | `rework/perf-campaign-aap-pair_kernel_2_scaling_sinkhorn` (`7ecae81f`) implements it |
| CL-15 | The AAP transport plan carries identical padded rows or columns that one representative with a multiplicity could replace. | `aap.cu:482-548` | G 38 | Medium | Medium–Large | Medium | to be built on the AAP Sinkhorn branches |

Conditions:

- **CL-7:** tiled sources need uniform barriers.
- **CL-4, CL-5:** a small change in a score can change a seed and every later round; keep
  the seed, round and row inputs to the random key.

## Conformer RMSD, 3D descriptors and TFD

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| D3-1a | Pairwise RMSD uses a 128-thread block per pair; below 128 atoms most threads only run reductions and barriers. Interim: `kRmsdBlockSize = 32`. | `conformer_rmsd.cu:82`, `836` | F D3-1 | High | Medium–Large | Small | |
| D3-1b | One thread per pair, with the cooperative path kept only above an atom-count threshold. | `conformer_rmsd.cu:110-254`, `412-451` | F D3-1 | High | Large | Large | |
| D3-1c | Centroids and centered norms are recomputed for every pair a conformer appears in. | `conformer_rmsd.cu:107-224` | F D3-1, G 26 | High | Medium | Medium | |
| D3-2 | EEM factorization divides and takes a modulus per matrix element. | `descriptors3d_eem.cuh:120-124` | F D3-2 | Medium | Medium | Small | |
| D3-3 | EEM kekulization copies the molecule with all its conformers. | `descriptors3d_mol.cpp:102` | F D3-3 | High | Small | Small | |
| D3-4 | The TFD matrix kernel uses one block per molecule, however many conformer pairs it has. | `tfd_kernels.cu:93-170`, `217` | F D3-4, G 4a | High | Large | Medium | |
| D3-5 | TFD recomputes each conformer's ring average for every pair it appears in. | `tfd_kernels.cu:140-152` | G 4b | High | Medium | Medium | |
| D3-6 | TFD weights compute an O(N³) distance matrix that is cached onto the caller's molecules. | `tfd_common.cpp:452` | F D3-5 † | Medium | Small–Medium | Small | |
| D3-7 | Batch RMSD makes per-molecule device allocations and Python wrappers. | | F D3-6 † | Medium | Small–Medium | Small | |
| D3-8 | TFD preprocessing stages coordinates in a second host array. | `tfd_common.cpp:641-671`, `712-737` | F D3-7 †, G 43 | High | Small | Small | |
| D3-9 | DCLV tests two spheres per neighbor per direction with separate distance calculations. | `descriptors3d_dclv.cuh:498-520` | G 39 | Medium | Small–Medium | Small | |

Conditions:

- **D3-1a:** the constant is shared with the first-conformer alignment kernels.
- **D3-9:** exposed-dot counts must not change under rounding; keep a fallback near the
  boundary.

## Python layer

| ID | Finding | Where | Sources | Conf | Gain | Work | Branch |
|---|---|---|---|---|---|---|---|
| PY-1 | The MMFF wrapper types every molecule three times, twice under the GIL; UFF validation is also serial Python. | `mmffOptimization.py:165-225`; `uffOptimization.py:108-125` | F PY-1, G 19a, G 19b | High | Medium–Large | Small–Medium | |
| PY-2 | The batched force-field object builds a force field in its constructor that `minimize()` never uses. | `batchedForcefield.cpp:294-318`, `428-456`, `611-640` | F PY-2 | High | Medium–Large | Small–Medium | |
| PY-3 | Clustering, picker, k-means and CPU-similarity bindings hold the GIL for the whole call. | `clustering.cpp`; `DataStructs.cpp:147-185`, `289-321` | F PY-3 | High | Large (multi-threaded callers only) | Small | |
| PY-4 | Each anchored constraint converts every conformer of the molecule to Python floats. | `batchedForcefield.py:420-428` | F PY-4 †, G 41 | High | Medium–Large (constraint-heavy callers) | Medium | |

Conditions:

- **PY-2:** build lazily on the first `computeEnergy` or `computeGradients`, and keep
  device-output coordinates available for that later evaluation.

## Contested

| Item | GPT's proposal | Fable's position |
|---|---|---|
| G 8 | Limit the surplus ETKDG attempts that fill spare batch capacity. | The spare-capacity fill was added on purpose by `etkdg/tail-overdispatch` and is in `main`. The surplus attempts ride in a batch that would otherwise be part empty, so the wall-time cost is small. If listed, Fable would rate it Low / Small / Medium and scope it to tiny jobs (the first dispatch of one molecule and one conformer). |

## Potential correctness issues

Separate from the performance ratings. None was reproduced at runtime.

| Location | Issue | Sources | Note |
|---|---|---|---|
| `fire_minimizer.cu:876-906` | Batched FIRE compacts the active list every iteration but refreshes the block count every eighth, so two blocks can update one system. | F | `fix/fire-batched-active-count` |
| `nvmolkit/substructure.cpp:183-195` | `int32` CSR offsets wrap past 2³¹ − 1 matched atom indices. | F | |
| `substruct_search.cu:740`, `757` | `static_cast<int>(maxMatchIndicesPerMiniBatch)` truncates; the pinned-RAM guard uses the truncated value. | F | `fix/substruct-match-index-overflow` |
| `bfgs_common.cpp:55-57` | The `-1 ? 4` default is dead; MMFF and UFF get one GPU batch thread per CPU thread. | F | |
| `etkdg.cpp:537-557` | Failure counts are indexed by size-sorted molecule index and every attempt lands in the molecule's first slot. C++ `failures` pointer only. | F, G B3 | |
| `mmff_minimize.cpp:253-257` | The non-bonded cutoff uses the first conformer for all conformers. Harmless at the default 100 Å. | F | |
| `bfgs_minimize.cu:559-567` | `hessianStarts` is `int` and overflows for large batches of large molecules. | F | `fix/bfgs-hessian-offset-overflow` |
| `etkdg_kernels.cu:36-63` | `getFinishedKernels` calls a full-warp reduction from only the lanes below `numTerms`. Affects the aggregate count that drives the driver's loop exit. | G B2 | |
| `conformer_rmsd.cu:513-523`; `tfd_kernels.cu:98-123`; `tfd_common.cpp:750-772`; `nvmolkit/conformerRmsd.cpp:70-71` | `n * (n - 1) / 2` and cumulative totals overflow in 32-bit arithmetic. | G B4, F † | `fix/tfd-rmsd-pair-count-overflow` |
| `morgan_fingerprint_kernels.cu:274-278` | A dead lane builds its sort key from `roundAtomNeighborhoodsArray`, which is uninitialized in the first round. | G B1 | Fable reads this as unable to change output; see commentary |
| `triangle_smooth.cu:28-50`, `118-131` | Threads read and write one molecule's `needSmoothing` byte without synchronization. | G B5 | Not on the production path: embedding calls RDKit's CPU smoother (`embedder_utils.cpp:354`) |

Reported by one of Fable's area reviewers and not re-read by either lead:

- `molecules.cpp:762`, `775`: a query atom with exactly 256 tree instructions wraps to 0
  (`fix/substruct-bool-tree-instruction-limit`).
- `substruct_search_internal.cpp:83`: `int` overflow for the GSI backend at large batches
  (`fix/substruct-gsi-count-overflow`).
- `substruct_search.cu:246`: the depth-0 label kernel is handed `recursiveMatchBits` while
  another stream writes it. Benign today.
- `mmff_minimize.cpp:71-83`: the same `ROMol*` twice in one call can be typed concurrently.
- `fire_minimize_permol_kernels.cu:133`: fp64 arithmetic in the SINGLE per-molecule kernel.
- `bfgs_minimize_permol_kernels.cu:169`, `857-860`: the per-molecule kernel keeps the
  sub-minimum trial point when lambda falls below `lambdaMin`
  (`fix/bfgs-permol-failed-linesearch`).
- `tfd_common.cpp:89-100`: a Morgan generator leaks per molecule per call.
- `device_vector.h:130`, `171`: an unsigned underflow lets a bounds check pass.
- `fmcs_kernel.cuh:177-180`: the MCS timeout is not checked inside the stage-2 loop or the
  DFS (`fix/mcs-timeout-clock`).
- `mcs_search.cu:620-624`: overflowed MCS pairs re-run through RDKit one at a time.
- `dist_geom.cu:37`: the SINGLE upload passes a temporary to an async copy.
- `macros_ptx.cuh:71`, `99`: `__CUDA__ARCH__` typo; the helpers are unused.
- `nvmolkit/similarity.py:317-318`: the docstring claims an exact match that does not hold
  on sm_80 and later.

Branch names in this section are matches by name and commit subject; their contents were not
compared against the issue line by line.
