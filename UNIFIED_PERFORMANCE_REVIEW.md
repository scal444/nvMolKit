# nvMolKit unified performance review

Source inspection of [upstream main at ef273e88](https://github.com/NVIDIA-BioNeMo/nvMolKit/commit/ef273e88a7c0aca45138ac9638aed4847f7b47ad)
covers GPU execution, orchestration, preprocessing and bindings. It excludes
changes inside rdkit_extensions and the eigensolver. No builds, tests,
profiling or compiler measurements were performed. Counts describe source
work. Actual speedups are unknown.

G identifiers refer to the review at 2788364f. Area identifiers refer to
Fable's review at e249e689. Parenthesized IDs indicate overlapping evidence.
A shared ID across rows denotes distinct parts of an original proposal.
Overlapping gains cannot be summed. The correctness section is separate.

- **Confidence** is the likelihood of a net gain on the named workload.
  High indicates a directly removable cost, medium a material dependence on
  workload or implementation, and low a hardware-sensitive hypothesis.
- **Improvement** estimates the effect on the affected workload. Small
  removes a limited cost, medium reduces a meaningful portion of a stage,
  and large can change scaling or substantially shorten a major stage.
- **Implementation** estimates change scope. Small is a local edit, medium
  involves coordinated changes or a new kernel, and large restructures a
  data layout, algorithm or pipeline.

Local parallel work includes by-value forcefield parameters (G1), Morgan
buffer sizing (G14a), ETKDG dispatch (G8) and the AAP scaling implementation
at 7ecae81f (G37). Coverage varies by path. The UFF gradient fold in 21f79382
groups atomic updates and can coexist with G30. Sparse fingerprint hit
tables for initial Butina counts and the retained neighbor graph in G35
represent different data. The batched Hessian deferral in MIN-5
overlaps local commit 9ddb5845, and local commit e137812f concerns the pair-count
overflow in B4.

## Where to start

These entries combine high confidence with a large improvement, or decide the
code path for a whole workload.

- **Minimization.** G2b and MIN-1 (finished systems still evaluated), MIN-3
  (second FIRE gradient), MIN-4 (backend chosen per batch).
- **Forcefield preparation.** FF-1 (UFF rebuilt per conformer), PY-2 (unused
  object forcefield), G19a and G19b (MMFF wrapper typing and validation).
- **Substructure.** SUB-3 (overflow falls back to serial RDKit), SUB-7
  (recursive SMARTS lose the fingerprint screen), SUB-1 (simple-query fast path).
- **Fingerprints.** G3 (top-k search with few queries uses one block), FP-1
  (FP32 values stored as double), FP-8 (int64 intermediates).
- **Clustering.** CL-2 (matrix Butina recount), G20 and G21 (K-means++ seeding),
  G40 (AAP path enumeration).
- **Conformers.** G4a (TFD one block per molecule), D3-1 and G26 (pairwise RMSD).
- **Concurrency.** PY-3 (GIL held), for callers that drive several GPUs from
  Python threads.

Small local edits worth making regardless of size: G2a, G10, G12, G15a, G44,
MIN-6, FF-2, G18c, G5b, D3-3.

## Comparison by workload

| Description | Confidence | Improvement | Implementation |
| --- | --- | --- | --- |
| [G1. Reuse batched forcefield pointer tables](#g1-reuse-batched-forcefield-pointer-tables) | High | Medium | Medium |
| [G2a. Skip the first BFGS completion check](#g2a-skip-the-first-bfgs-completion-check) (MIN-7) | High | Small | Small |
| [G2b. Restrict forcefield evaluations to unfinished systems](#g2b-restrict-forcefield-evaluations-to-unfinished-systems) (MIN-1, MIN-2) | High | Large | Medium |
| [G2c. Run the BFGS line search in a conditional graph](#g2c-run-the-bfgs-line-search-in-a-conditional-graph) | Medium | Medium | Large |
| [G10. Remove the redundant BFGS Hessian clear](#g10-remove-the-redundant-bfgs-hessian-clear) (MIN-8) | High | Small | Small |
| [G11. Remove duplicate BFGS coordinate stores](#g11-remove-duplicate-bfgs-coordinate-stores) | Medium | Small | Small |
| [G12. Skip clears for forcefields that overwrite outputs](#g12-skip-clears-for-forcefields-that-overwrite-outputs) | High | Small | Small |
| [G22. Express the BFGS update with two vectors](#g22-express-the-bfgs-update-with-two-vectors) | Medium | Small | Medium |
| [G23. Keep the initial inverse Hessian implicit](#g23-keep-the-initial-inverse-hessian-implicit) | High | Small | Medium |
| [G24. Skip the last BFGS direction at the iteration limit](#g24-skip-the-last-bfgs-direction-at-the-iteration-limit) | High | Small | Small |
| [G25. Combine six BFGS block reductions](#g25-combine-six-bfgs-block-reductions) | Medium | Small | Small |
| [G44. Skip mass collection when FIRE mass weighting is off](#g44-skip-mass-collection-when-fire-mass-weighting-is-off) | High | Small | Small |
| [MIN-1. FIRE still evaluates gradients for converged systems](#min-1-fire-still-evaluates-gradients-for-converged-systems) | High | Large | Medium |
| [MIN-3. Reuse the first FIRE gradient when positions stay fixed](#min-3-reuse-the-first-fire-gradient-when-positions-stay-fixed) | High | Large | Medium |
| [MIN-4. Group MMFF conformers by backend eligibility](#min-4-group-mmff-conformers-by-backend-eligibility) | Medium | Large | Medium |
| [MIN-5. Defer the batched BFGS inverse-Hessian update](#min-5-defer-the-batched-bfgs-inverse-hessian-update) | Medium | Medium | Large |
| [MIN-6. Compact the FIRE active list only at a poll](#min-6-compact-the-fire-active-list-only-at-a-poll) | High | Small | Small |
| [G7. Avoid deep copies of forcefield contributions](#g7-avoid-deep-copies-of-forcefield-contributions) (FF-3) | High | Medium | Small |
| [G19a. Pass native MMFF defaults directly](#g19a-pass-native-mmff-defaults-directly) (PY-1) | High | Medium | Small |
| [G19b. Parallelize MMFF and UFF validation](#g19b-parallelize-mmff-and-uff-validation) (PY-1) | Medium | Medium | Medium |
| [G28. Share MMFF interaction tables across conformers](#g28-share-mmff-interaction-tables-across-conformers) (FF-4) | High | Large | Large |
| [G29. Combine overlapping MMFF nonbonded interactions](#g29-combine-overlapping-mmff-nonbonded-interactions) | Medium | Medium | Large |
| [G30. Evaluate UFF van der Waals terms using squared distance](#g30-evaluate-uff-van-der-waals-terms-using-squared-distance) | Medium | Medium | Small |
| [G41. Capture only the atoms used by anchored constraints](#g41-capture-only-the-atoms-used-by-anchored-constraints) (PY-4) | High | Large | Medium |
| [FF-1. Reuse topology-only UFF preparation across conformers](#ff-1-reuse-topology-only-uff-preparation-across-conformers) | Medium | Large | Large |
| [FF-2. Let UFF index arrays grow geometrically](#ff-2-let-uff-index-arrays-grow-geometrically) | High | Medium | Small |
| [FF-5. Keep geometric growth when DG batch estimates fall short](#ff-5-keep-geometric-growth-when-dg-batch-estimates-fall-short) | High | Small | Small |
| [PY-2. Build the persistent object forcefield only for direct evaluation](#py-2-build-the-persistent-object-forcefield-only-for-direct-evaluation) | High | Large | Medium |
| [PY-3. Release the GIL during independent native operations](#py-3-release-the-gil-during-independent-native-operations) | Medium | Large | Medium |
| [G6. Grow device coordinate collectors geometrically](#g6-grow-device-coordinate-collectors-geometrically) | High | Medium | Medium |
| [G8. Limit surplus ETKDG attempts](#g8-limit-surplus-etkdg-attempts) | Low | Small | Medium |
| [G15a. Skip the initial host upload for device coordinates](#g15a-skip-the-initial-host-upload-for-device-coordinates) | High | Small | Small |
| [G15b. Combine device coordinate transfers across conformers](#g15b-combine-device-coordinate-transfers-across-conformers) | High | Medium | Medium |
| [G16. Convert convergence flags on the GPU](#g16-convert-convergence-flags-on-the-gpu) | High | Small | Small |
| [G18a. Carry original ETKDG indices through sorting](#g18a-carry-original-etkdg-indices-through-sorting) (ETK-2) | High | Large | Small |
| [G18b. Share immutable embedding data across attempts](#g18b-share-immutable-embedding-data-across-attempts) (ETK-4) | High | Medium | Medium |
| [G18c. Balance ETKDG preprocessing across CPU threads](#g18c-balance-etkdg-preprocessing-across-cpu-threads) (ETK-1) | Medium | Medium | Small |
| [ETK-3. Keep large ETKDG retries out of small-molecule batches](#etk-3-keep-large-etkdg-retries-out-of-small-molecule-batches) | Medium | Large | Medium |
| [ETK-5. Retain DG parameter buffers across the two minimizations](#etk-5-retain-dg-parameter-buffers-across-the-two-minimizations) | High | Small | Medium |
| [ETK-6. Restart only unconverged DG systems](#etk-6-restart-only-unconverged-dg-systems) | Medium | Small | Medium |
| [ETK-7. Share reusable ETKDG contribution construction across workers](#etk-7-share-reusable-etkdg-contribution-construction-across-workers) | Medium | Medium | Medium |
| [ETK-8. Reuse host coordinate-generation staging buffers](#etk-8-reuse-host-coordinate-generation-staging-buffers) | Medium | Medium | Medium |
| [ETK-9. Parallelize host symmetry-map construction for RMS pruning](#etk-9-parallelize-host-symmetry-map-construction-for-rms-pruning) | Medium | Medium | Medium |
| [ETK-10. Overlap ETKDG preparation and GPU dispatch](#etk-10-overlap-etkdg-preparation-and-gpu-dispatch) | Medium | Large | Large |
| [G31. Build simple query masks directly in DFS](#g31-build-simple-query-masks-directly-in-dfs) (SUB-11) | Medium | Large | Medium |
| [G32. Reject infeasible structural matches before DFS](#g32-reject-infeasible-structural-matches-before-dfs) | Medium | Medium | Small |
| [G33. Stop Boolean DFS when any lane finds a match](#g33-stop-boolean-dfs-when-any-lane-finds-a-match) (SUB-14) | Medium | Medium | Small |
| [G34a. Reduce SubstructLibrary counts and existence flags](#g34a-reduce-substructlibrary-counts-and-existence-flags) | High | Medium | Medium |
| [G34b. Feed GPU screening results directly into search](#g34b-feed-gpu-screening-results-directly-into-search) | High | Medium | Large |
| [SUB-1. Route simple query atoms to packed mask comparisons](#sub-1-route-simple-query-atoms-to-packed-mask-comparisons) | High | Medium | Small |
| [SUB-2. Partition substructure targets by kernel tier](#sub-2-partition-substructure-targets-by-kernel-tier) | Medium | Large | Medium |
| [SUB-3. Avoid serial CPU recomputation of overflowing match searches](#sub-3-avoid-serial-cpu-recomputation-of-overflowing-match-searches) | High | Large | Medium |
| [SUB-4. Flatten substructure matches directly into CSR storage](#sub-4-flatten-substructure-matches-directly-into-csr-storage) | High | Medium | Medium |
| [SUB-5. Use atom-set keys for substructure uniquification](#sub-5-use-atom-set-keys-for-substructure-uniquification) | High | Medium | Medium |
| [SUB-6. Size the pinned pool with the executor count](#sub-6-size-the-pinned-pool-with-the-executor-count) | Medium | Small | Small |
| [SUB-7. Retain recursive SMARTS fingerprint screening](#sub-7-retain-recursive-smarts-fingerprint-screening) | High | Large | Medium |
| [SUB-8. Share repeated recursive patterns across queries](#sub-8-share-repeated-recursive-patterns-across-queries) | Medium | Medium | Large |
| [SUB-9. Shrink substructure mapping transfers](#sub-9-shrink-substructure-mapping-transfers) | High | Medium | Medium |
| [SUB-10. Combine target eligibility checks with molecule packing](#sub-10-combine-target-eligibility-checks-with-molecule-packing) | Medium | Medium | Medium |
| [SUB-12. Parallelize library matching of CPU-only targets](#sub-12-parallelize-library-matching-of-cpu-only-targets) | Medium | Small | Medium |
| [SUB-13. Stop planning library work once a result limit is settled](#sub-13-stop-planning-library-work-once-a-result-limit-is-settled) | Medium | Large | Medium |
| [SUB-15. Remove unused substructure transfers](#sub-15-remove-unused-substructure-transfers) | Medium | Small | Small |
| [SUB-16. Narrow DFS depth masks and prepack adjacency](#sub-16-narrow-dfs-depth-masks-and-prepack-adjacency) | Low | Small | Medium |
| [SUB-17. Preallocate the Python library result list](#sub-17-preallocate-the-python-library-result-list) | Medium | Small | Small |
| [G9a. Cache MCS graphs and label keys per molecule](#g9a-cache-mcs-graphs-and-label-keys-per-molecule) (MCS-3) | High | Large | Medium |
| [G9b. Overlap MCS pair preparation and GPU execution](#g9b-overlap-mcs-pair-preparation-and-gpu-execution) (MCS-3) | Medium | Medium | Large |
| [G42. Generate MCS pair indices in native code](#g42-generate-mcs-pair-indices-in-native-code) (MCS-3) | High | Small | Medium |
| [MCS-1. Vary the number of warps assigned to each MCS pair](#mcs-1-vary-the-number-of-warps-assigned-to-each-mcs-pair) | Medium | Medium | Medium |
| [MCS-2. Prune MCS supersets of failed bond subsets](#mcs-2-prune-mcs-supersets-of-failed-bond-subsets) | Medium | Medium | Medium |
| [MCS-3. Build compatibility rows from per-label masks](#mcs-3-build-compatibility-rows-from-per-label-masks) | Medium | Medium | Medium |
| [MCS-4. Bound MCS seed queue memory by concurrent work](#mcs-4-bound-mcs-seed-queue-memory-by-concurrent-work) | Medium | Medium | Large |
| [MCS-5. Hoist invariant keys and scan only new MCS bonds](#mcs-5-hoist-invariant-keys-and-scan-only-new-mcs-bonds) | Medium | Small | Small |
| [MCS-6. Cache the MCS DFS stack top](#mcs-6-cache-the-mcs-dfs-stack-top) | Low | Small | Medium |
| [MCS-7. Reduce shared MCS state per group](#mcs-7-reduce-shared-mcs-state-per-group) | Low | Small | Medium |
| [G3. Split fingerprint top-k searches across library partitions](#g3-split-fingerprint-top-k-searches-across-library-partitions) | High | Large | Medium |
| [G5a. Compare adjacent Morgan neighborhoods after sorting](#g5a-compare-adjacent-morgan-neighborhoods-after-sorting) (FP-4) | High | Medium | Small |
| [G5b. Skip unnecessary Morgan history reads and writes](#g5b-skip-unnecessary-morgan-history-reads-and-writes) (FP-3) | High | Small | Small |
| [G13. Distribute Morgan fingerprint clearing and output](#g13-distribute-morgan-fingerprint-clearing-and-output) | High | Small | Small |
| [G14a. Allocate Morgan buffers for active size classes](#g14a-allocate-morgan-buffers-for-active-size-classes) | High | Medium | Medium |
| [G14b. Clear and upload only live Morgan data](#g14b-clear-and-upload-only-live-morgan-data) | High | Small | Small |
| [G17. Reuse row popcounts in tensor-core similarity](#g17-reuse-row-popcounts-in-tensor-core-similarity) (FP-5) | Medium | Medium | Medium |
| [G27. Pack and transpose Morgan adjacency data](#g27-pack-and-transpose-morgan-adjacency-data) | High | Medium | Medium |
| [FP-1. Offer FP32 cross-similarity output](#fp-1-offer-fp32-cross-similarity-output) | High | Large | Medium |
| [FP-2. Avoid initializing and copying large similarity results unnecessarily](#fp-2-avoid-initializing-and-copying-large-similarity-results-unnecessarily) | High | Medium | Medium |
| [FP-6. Specialize full-word chunks in fingerprint search](#fp-6-specialize-full-word-chunks-in-fingerprint-search) | Medium | Small | Small |
| [FP-7. Combine Morgan degree validation with adjacency construction](#fp-7-combine-morgan-degree-validation-with-adjacency-construction) | Medium | Small | Medium |
| [FP-8. Pack and unpack fingerprints without expanded int64 intermediates](#fp-8-pack-and-unpack-fingerprints-without-expanded-int64-intermediates) | High | Large | Small |
| [FP-9. Keep bounded Morgan history in shared memory](#fp-9-keep-bounded-morgan-history-in-shared-memory) | Medium | Medium | Medium |
| [FP-10. Initialize only observable Morgan staging entries](#fp-10-initialize-only-observable-morgan-staging-entries) | Medium | Small | Medium |
| [FP-11. Use binary tensor tiles in broad fingerprint searches](#fp-11-use-binary-tensor-tiles-in-broad-fingerprint-searches) | Low | Large | Large |
| [FP-12. Convert explicit fingerprints a word at a time](#fp-12-convert-explicit-fingerprints-a-word-at-a-time) | Medium | Small | Small |
| [G20. Compute K-means++ distances from packed fingerprints](#g20-compute-k-means-distances-from-packed-fingerprints) (CL-3) | High | Large | Medium |
| [G21. Select K-means++ winners without a full sort](#g21-select-k-means-winners-without-a-full-sort) (CL-3) | High | Large | Medium |
| [G35. Retain sparse Butina neighbor lists](#g35-retain-sparse-butina-neighbor-lists) (CL-1) | Medium | Large | Large |
| [G36. Reuse Butina tile rows across column groups](#g36-reuse-butina-tile-rows-across-column-groups) | Medium | Medium | Small |
| [G37. Normalize AAP transport in the linear domain](#g37-normalize-aap-transport-in-the-linear-domain) | Medium | Large | Medium |
| [G38. Compress identical AAP transport rows and columns](#g38-compress-identical-aap-transport-rows-and-columns) | Medium | Large | Medium |
| [G40. Simplify CPU enumeration of AAP paths](#g40-simplify-cpu-enumeration-of-aap-paths) (CL-8) | High | Large | Medium |
| [CL-2. Maintain active neighbor counts in matrix Butina](#cl-2-maintain-active-neighbor-counts-in-matrix-butina) | High | Large | Medium |
| [CL-3. Skip dead center tiles in the general K-means assignment kernel](#cl-3-skip-dead-center-tiles-in-the-general-k-means-assignment-kernel) | Medium | Medium | Medium |
| [CL-4. Update K-means sums for changed labels only](#cl-4-update-k-means-sums-for-changed-labels-only) | Medium | Medium | Medium |
| [CL-5. Skip earlier leaders in DISE nearest assignment](#cl-5-skip-earlier-leaders-in-dise-nearest-assignment) | High | Medium | Medium |
| [CL-6. Fold two bookkeeping nodes into Butina centroid selection](#cl-6-fold-two-bookkeeping-nodes-into-butina-centroid-selection) | Medium | Small | Small |
| [CL-7. Compact pruned Butina lists with ballots](#cl-7-compact-pruned-butina-lists-with-ballots) | Medium | Medium | Medium |
| [CL-9. Reduce launches in fixed-order Butina](#cl-9-reduce-launches-in-fixed-order-butina) | Low | Small | Medium |
| [CL-10. Bulk-convert large RDKit-style outputs](#cl-10-bulk-convert-large-rdkit-style-outputs) | Medium | Small | Small |
| [G4a. Distribute large TFD matrices across blocks](#g4a-distribute-large-tfd-matrices-across-blocks) (D3-4) | High | Large | Medium |
| [G4b. Precompute TFD ring averages and weight sums](#g4b-precompute-tfd-ring-averages-and-weight-sums) (D3-4) | High | Medium | Medium |
| [G26. Cache conformer centroids and norms for RMSD](#g26-cache-conformer-centroids-and-norms-for-rmsd) (ETK-9, D3-1) | High | Medium | Medium |
| [G39. Share DCLV occlusion dot products across surfaces](#g39-share-dclv-occlusion-dot-products-across-surfaces) | Medium | Medium | Small |
| [G43. Write TFD coordinates directly into the final buffer](#g43-write-tfd-coordinates-directly-into-the-final-buffer) (D3-7) | High | Small | Small |
| [D3-1. Map small RMSD pairs to one warp](#d3-1-map-small-rmsd-pairs-to-one-warp) | Medium | Medium | Medium |
| [D3-2. Increment row and column indices during EEM factorization](#d3-2-increment-row-and-column-indices-during-eem-factorization) | Medium | Medium | Small |
| [D3-3. Avoid copying every conformer for EEM typing](#d3-3-avoid-copying-every-conformer-for-eem-typing) | Medium | Small | Small |
| [D3-5. Compute uncached TFD bond distances with graph traversal](#d3-5-compute-uncached-tfd-bond-distances-with-graph-traversal) | Medium | Medium | Medium |
| [D3-6. Consolidate batched RMSD output allocation](#d3-6-consolidate-batched-rmsd-output-allocation) | Medium | Medium | Medium |

## Minimization

### G1. Reuse batched forcefield pointer tables

**Confidence** High · **Improvement** Medium · **Implementation** Medium

The MMFF, UFF, and distance-geometry energy and gradient launchers construct
two temporary `AsyncDevicePtr` objects for the term and index tables.
Each object allocates device storage, copies a host structure containing device
pointers, and frees its storage after launch. That adds two allocations, two
host-to-device transfers, and two frees to each evaluation. An asynchronous
memory pool may reduce allocation cost, but the API calls and copies remain.

Batched minimization repeats this work for every gradient evaluation and every
line-search trial. The overhead should be most visible for short kernels.
Pass the tables as kernel arguments where practical, or keep device copies
with the forcefield for the lifetime of the batch. Cached tables must be
refreshed whenever an address or an embedded parameter changes. This finding
concerns the batched evaluation paths. A per-molecule kernel that runs a
whole minimization amortizes its launch setup differently.

Sources — [device_vector.h L219–226](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/utils/device_vector.h#L219-L226),
[mmff_kernels.cu L1132–1172](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels.cu#L1132-L1172),
[uff_kernels.cu L608–648](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/uff_kernels.cu#L608-L648),
[dist_geom_kernels.cu L1073–1107](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/dist_geom_kernels.cu#L1073-L1107),
[dist_geom_kernels.cu L1286–1323](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/dist_geom_kernels.cu#L1286-L1323).

### G2a. Skip the first BFGS completion check

**Confidence** High · **Improvement** Small · **Implementation** Small (MIN-7)

The outer loop breaks when `compactAndCountConverged()` finds no unfinished
systems. Otherwise, setup assigns `-2` to the line-search status of every
unfinished system. The first call to `lineSearchCountFinished()` therefore
cannot find all systems finished. It still runs a CUB reduction, copies the
count to the host, and synchronizes the stream.

A post-tested loop removes one reduction, scalar readback, and synchronization
per entered outer iteration. Keep the 1,000-trial limit and the special
first-iteration interpolation logic.

Sources — [bfgs_minimize.cu L195–231](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L195-L231),
[bfgs_minimize.cu L766–805](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L766-L805),
[bfgs_minimize.cu L1122–1149](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1122-L1149).

### G2b. Restrict forcefield evaluations to unfinished systems

**Confidence** High · **Improvement** Large · **Implementation** Medium (MIN-1, MIN-2)

The perturbation and post-energy kernels skip systems whose line-search
status has changed from `-2`. Energy evaluation still receives the original
stage activity mask. One system that continues backtracking can cause the
rest of the batch to repeat energy calculations at unchanged coordinates.
The same mismatch exists between the original stage mask and the shrinking
set of systems needing gradients across outer iterations.

A trial-specific mask could restrict energy evaluations to pending systems.
Accepted energies need separate storage or explicit preservation. The current
loop clears the output before each trial, and MMFF writes zero for masked
systems. A mask substitution alone would lose accepted values. Gradient
skipping also needs to preserve the final gradient contract, including systems
that just converged. The benefit depends on variation in convergence times.

Sources — [bfgs_minimize.cu L254–286](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L254-L286),
[bfgs_minimize.cu L302–318](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L302-L318),
[bfgs_minimize.cu L1141–1166](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1141-L1166),
[bfgs_minimize.cu L1192–1231](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1192-L1231),
[mmff_kernels.cu L1061–1068](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels.cu#L1061-L1068).

### G2c. Run the BFGS line search in a conditional graph

**Confidence** Medium · **Improvement** Medium · **Implementation** Large

Even after eliminating the first check, subsequent trials still wait for a
host-visible count. A conditional CUDA graph could keep the loop condition,
trial counter, and convergence reduction on the device. Butina already uses
a conditional loop graph. BFGS would need capture-compatible evaluations,
stable buffer lifetimes, and device-side handling of the first trial and limit.
Graph construction and reuse costs determine the payoff for short runs.

Sources — [bfgs_minimize.cu L766–780](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L766-L780),
[bfgs_minimize.cu L1135–1149](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1135-L1149),
[butina.cu L931–949](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/butina.cu#L931-L949).

### G10. Remove the redundant BFGS Hessian clear

**Confidence** High · **Improvement** Small · **Implementation** Small (MIN-8)

Common initialization resizes and clears `inverseHessian_`. The batched
backend then clears it again before writing the diagonal. The per-molecule
kernel explicitly clears each active matrix and writes its diagonal.
The first clear can be removed for these paths. If the total matrix size
changes, a discard-on-resize allocation would also avoid copying old contents
that the identity initialization overwrites.

For 500 systems of 50 atoms in four dimensions, one full double-precision
clear writes 500 × 200² × 8 = 160,000,000 bytes. Savings accrue per
minimization initialization, not per Hessian update. Inactive matrices must
remain unread until initialized.

Sources — [bfgs_minimize.cu L559–584](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L559-L584),
[bfgs_minimize.cu L647–673](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L647-L673),
[bfgs_minimize.cu L1104–1107](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1104-L1107),
[bfgs_minimize_permol_kernels.cu L739–747](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L739-L747),
[device_vector.h L88–108](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/utils/device_vector.h#L88-L108).

### G11. Remove duplicate BFGS coordinate stores

**Confidence** Medium · **Improvement** Small · **Implementation** Small

The perturbation kernel writes each trial coordinate to `statePositions`
and `evalPositions`. The launcher passes `scratchPositions_.data()` for
both arguments. The post-loop kernel repeats this pattern when restoring
old coordinates. A single destination removes the duplicate source-level
stores. The perturbation loop runs on every trial. The exact instruction
savings depend on compiler optimization.

Sources — [bfgs_minimize.cu L234–287](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L234-L287),
[bfgs_minimize.cu L366–409](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L366-L409).

### G12. Skip clears for forcefields that overwrite outputs

**Confidence** High · **Improvement** Small · **Implementation** Small

The minimizer clears energies before each evaluation and gradients before
each gradient calculation. The combined MMFF and UFF kernels assign each
energy, explicitly zero inactive outputs, and initialize the gradient
accumulator. For small molecules they copy the completed shared accumulator
to global memory. For larger molecules they initialize global memory directly.

An overwrite guarantee for these evaluators would allow the minimizer to skip
the corresponding memsets, including the energy clear on every backtracking
trial. Evaluators that accumulate into their output still need initialization.
Precision-conversion paths need the same distinction for the actual destination
of each evaluation.

Sources — [bfgs_minimize.cu L1104–1112](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1104-L1112),
[bfgs_minimize.cu L1141–1165](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1141-L1165),
[bfgs_minimize.cu L1218–1235](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1218-L1235),
[mmff_kernels.cu L1055–1129](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels.cu#L1055-L1129),
[uff_kernels.cu L244–331](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/uff_kernels.cu#L244-L331).

### G22. Express the BFGS update with two vectors

**Confidence** Medium · **Improvement** Small · **Implementation** Medium

The improvement is small because the pass is dominated by the matrix load and
store, which remain. The rewrite also changes rounding relative to RDKit's
three-term formula, so it should be judged against the RDKit parity tests.

The current inverse-Hessian pass applies three outer products while computing
two matrix-vector products. Let $s$ be `xi`, $y$ be `dGrad`, $h=Hy$,
$\rho=1/(s^T y)$ and $b=y^T h$. For an accepted update with finite,
nonzero denominators the implemented formula is

$$
\Delta H = \rho ss^T - hh^T/b + b(\rho s-h/b)(\rho s-h/b)^T.
$$

The two $hh^T/b$ terms cancel. Defining
$v=\tfrac{1}{2}\rho(1+\rho b)s-\rho h$ gives

$$
\Delta H = \rho(1+\rho b)ss^T-\rho(sh^T+hs^T) = sv^T+vs^T.
$$

The inner update becomes `s_i * v[c] + v_i * s[c]`. This removes one of
three pending vector operands per element, one product and one addition,
and one scratch vector per system. It also eliminates the reciprocal of
$b$. The direction calculation can reuse the existing dot products to form
$v^T g$ and apply $s(v^T g)+v(s^T g)$ to the current gradient $g$.

The dense matrix read and write remain. Cached or broadcast vector loads may
limit the time saved. The algebra changes cancellation and rounding, especially
for small curvature. The acceptance criterion and behavior for exceptional
denominators need to be considered separately from the algebraic identity.

Sources — [bfgs_minimize_permol_kernels.cu L329–420](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L329-L420),
[bfgs_minimize_permol_kernels.cu L438–511](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L438-L511),
[bfgs_minimize_permol_kernels.cu L705–709](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L705-L709),
[bfgs_minimize.cu L724–739](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L724-L739).

### G23. Keep the initial inverse Hessian implicit

**Confidence** High · **Improvement** Small · **Implementation** Medium

The improvement is small: about three matrix passes per minimization, against
one pass per iteration.

After removing the duplicate clear in G10, the kernel still writes an identity
matrix and streams it to calculate two products. While $H=I$, the two results
are simply `dGrad` and `grad`. When the first accepted pending update is
applied, generate the base element with `row == col` and add the update
before storing. A separate flag must track whether the matrix exists.
A later rejected update also sets `pending.active` to false.

For 200 double-precision coordinates, a dense matrix occupies 320,000 bytes.
A run reaching the first materialization can avoid the initial matrix write,
the first product's matrix read and the read of the base matrix during that
materialization. These are logical accesses. Cache behavior determines DRAM
traffic. Short minimizations benefit most, and a system that converges before
materialization needs no matrix access inside the kernel.

Sources — [bfgs_minimize_permol_kernels.cu L341–404](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L341-L404),
[bfgs_minimize_permol_kernels.cu L438–446](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L438-L446),
[bfgs_minimize_permol_kernels.cu L500–511](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L500-L511),
[bfgs_minimize_permol_kernels.cu L739–753](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L739-L753),
[bfgs_minimize_permol_kernels.cu L890–920](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L890-L920).

### G24. Skip the last BFGS direction at the iteration limit

**Confidence** High · **Improvement** Small · **Implementation** Small

Both backends update the inverse Hessian and construct the next direction
after the final permitted gradient and convergence check if work is still
active. No subsequent line search consumes that direction. Skipping the
update saves one quadratic pass for systems that exhaust their budget.

The batched loop can omit `updateHessian()` on its final global iteration.
The per-molecule kernel knows its own `iterLimit`. It must still advance
`currIter` so a shorter per-system budget receives the correct status.
The gradient, convergence checks, final energy and debug records remain
observable. Early convergence already bypasses the per-molecule update.

Sources — [bfgs_minimize.cu L1052–1091](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1052-L1091),
[bfgs_minimize.cu L1122–1167](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L1122-L1167),
[bfgs_minimize_permol_kernels.cu L797–805](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L797-L805),
[bfgs_minimize_permol_kernels.cu L891–940](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L891-L940).

### G25. Combine six BFGS block reductions

**Confidence** Medium · **Improvement** Small · **Implementation** Small

Threads already accumulate all six partial sums in one vector traversal.
The kernel then reuses one CUB block reduction buffer six times with an
explicit block barrier after each reduction. Reduce the six sums within
each warp, publish all warp partials together, synchronize, and let separate
groups of lanes finish the sums concurrently. A second barrier makes the six
totals available to the entire block.

This reduces block synchronization on each Hessian update. Extra live
registers and shared storage can offset the benefit. A different reduction
order can affect the curvature decision near its threshold.

Source — [bfgs_minimize_permol_kernels.cu L446–485](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L446-L485).

### G44. Skip mass collection when FIRE mass weighting is off

**Confidence** High · **Improvement** Small · **Implementation** Small

Both MMFF and UFF fetch and append a mass for every atom of every conformer.
Only the call to `setMasses` is guarded by `fireOptions.useMass`, which
defaults to false. Guard the collection itself to avoid the repeated RDKit
lookups and vector growth in that mode. For mass-weighted runs the same
ordered mass vector can be reused for conformers of a molecule, retaining
the batch's conformer order and isotope-specific masses.

Sources — [fire_options.h L53](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/fire_options.h#L53),
[mmff_minimize.cpp L525–572](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L525-L572),
[uff_minimize.cpp L393–436](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/uff_minimize.cpp#L393-L436).

### MIN-1. FIRE still evaluates gradients for converged systems

**Confidence** High · **Improvement** Large · **Implementation** Medium

The stage mask stays fixed even while the active list shrinks. Feed FIRE's live
status mask to repeated gradient evaluations and preserve the public gradient
and energy outputs. The spread of convergence times sets the benefit. See also
G2b for BFGS.

Source — [fire_minimizer.cu L1017–1036](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/fire_minimizer.cu#L1017-L1036).

### MIN-3. Reuse the first FIRE gradient when positions stay fixed

**Confidence** High · **Improvement** Large · **Implementation** Medium

Batched FIRE evaluates gradients twice per iteration. Only a negative-power
half-step back after the first step can move coordinates between evaluations.
Skip the second evaluation altogether on the first step or when backtracking is
disabled. Otherwise evaluate just the systems that moved. Masked kernels can
zero outputs, so retain unchanged gradients in separate storage or skip those
stores. Reuse may change atomic summation rounding.

Sources — [fire_minimizer.cu L219–229](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/fire_minimizer.cu#L219-L229),
[fire_minimizer.cu L872–879](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/fire_minimizer.cu#L872-L879).

### MIN-4. Group MMFF conformers by backend eligibility

**Confidence** Medium · **Improvement** Large · **Implementation** Medium

One system over 64 atoms routes a HYBRID BFGS batch through the host-driven
path. Partition before slicing mixed inputs. Carry original flattened indices
into deviceInputIndex.conformerIndexBy and retain output order. Smaller tail
batches and backend-dependent numeric behavior limit the gain.

Sources — [mmff_minimize.cpp L208–230](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L208-L230),
[bfgs_minimize.cu L53–63](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L53-L63).

### MIN-5. Defer the batched BFGS inverse-Hessian update

**Confidence** Medium · **Improvement** Medium · **Implementation** Large

The batched kernels traverse the dense matrix separately for products and
updates. Apply a pending update while reading the next iteration's matrix, as in
per-molecule BFGS. Carry pending state only for active systems and preserve
rejected-update semantics. This changes rounding and adds per-system scratch.
G22 simplifies the update itself.

Sources — [bfgs_hessian.cu L166–175](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_hessian.cu#L166-L175),
[bfgs_hessian.cu L222–237](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_hessian.cu#L222-L237),
[bfgs_hessian.cu L296–305](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_hessian.cu#L296-L305),
[bfgs_hessian.cu L348–373](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_hessian.cu#L348-L373).

### MIN-6. Compact the FIRE active list only at a poll

**Confidence** High · **Improvement** Small · **Implementation** Small

The loop compacts every iteration while the default count readback interval is
eight. Keep the list stable between polls. After any stuck check, compact once
immediately before reading the count. Kick kernels already skip inactive
statuses. This also fixes a race, covered by local commit bd0c1bc3.

Source — [fire_minimizer.cu L872–905](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/fire_minimizer.cu#L872-L905).

## Forcefield evaluation and host preparation

### G7. Avoid deep copies of forcefield contributions

**Confidence** High · **Improvement** Medium · **Implementation** Small (FF-3)

Both MMFF minimizers copy the cached `ffParams` into a local object before
checking constraints. The metadata-aware append function then copies that
object again, even if the caller only records metadata and provides no
customization. These copies include many independently allocated vectors
and potentially quadratic nonbonded interaction lists. UFF has the second
copy in its metadata-aware overload.

Record metadata independently of mutation. In the unconstrained MMFF path,
append directly from the cached const reference. A conformer with constraints
or a mutating customization needs its own mutable contributions so changes
cannot leak into the cache or another conformer. An empty per-molecule
constraint entry should also qualify for the fast path.

Sources — [mmff_minimize.cpp L241–271](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L241-L271),
[mmff_minimize.cpp L529–562](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L529-L562),
[mmff.cu L382–415](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff.cu#L382-L415), [uff.cu L456–469](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/uff.cu#L456-L469),
[uff_minimize.cpp L174–187](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/uff_minimize.cpp#L174-L187), [uff_minimize.cpp L413](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/uff_minimize.cpp#L413).

### G19a. Pass native MMFF defaults directly

**Confidence** High · **Improvement** Medium · **Implementation** Small (PY-1)

The Python optimizer checks parameter availability for every molecule.
For default entries it then calls `MMFFGetMoleculeProperties` per molecule.
The bridge reads scalar settings and term flags from each object into
`MMFFProperties`. Native minimization constructs RDKit properties from those
settings, with `SharedMolProperties` already protecting one construction
per molecule across batches.

For default entries, directly populate the native settings after confirming
they match the supported RDKit defaults. Retain the conversion for explicit
property objects, including mixed lists. Per-molecule thresholds and
interfragment options must survive either path.

Sources — [mmffOptimization.py L165–225](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mmffOptimization.py#L165-L225),
[_mmff_bridge.py L40–64](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/_mmff_bridge.py#L40-L64), [mmff_python_utils.h L68–95](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mmff_python_utils.h#L68-L95),
[mmff_properties.h L23–36](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_properties.h#L23-L36),
[mmff_minimize.cpp L62–83](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L62-L83),
[uffOptimization.py L108–125](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/uffOptimization.py#L108-L125).

### G19b. Parallelize MMFF and UFF validation

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium (PY-1)

MMFF and UFF both perform serial Python validation over all molecules.
Native parallel preprocessing could incorporate these checks while preserving
the aggregated error details and input indices. MMFF typing mutates molecular
state, so validation and construction need to respect ownership and avoid
concurrent mutation of the same molecule. This work scales with molecule
count and chemistry, unlike fixed Python dispatch overhead.

Sources — [mmffOptimization.py L165–225](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mmffOptimization.py#L165-L225),
[_mmff_bridge.py L40–64](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/_mmff_bridge.py#L40-L64), [mmff_python_utils.h L68–95](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mmff_python_utils.h#L68-L95),
[mmff_properties.h L23–36](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_properties.h#L23-L36),
[mmff_minimize.cpp L62–83](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L62-L83),
[uffOptimization.py L108–125](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/uffOptimization.py#L108-L125).

### G28. Share MMFF interaction tables across conformers

**Confidence** High · **Improvement** Large · **Implementation** Large (FF-4)

Even after the temporary host copies in G7 are removed, MMFF still appends
and uploads the same immutable parameter arrays once per conformer. The
minimizer already caches contributions constructed with `confId=-1`.
Batch construction adds global offsets to the indices, and per-molecule
evaluation subsequently subtracts the conformer's atom start.

Store one set of local interaction indices and parameters per distinct
molecule and parameterization. A conformer can reference that set through
an offset table while retaining independent coordinates, gradients and
constraints. For 100 conformers sharing one parameterization in a batch,
the shareable portion of the interaction data falls from 100 copies to one.
This reduces packing, transfers and device storage. Reuse in cache depends
on the scheduling of conformers.

The table lookup and any flat term-to-system mappings must distinguish
parameter ownership from coordinate ownership. Customized terms that vary
by conformer need separate storage. The scope here is the MMFF path that
already shares the original contributions.

Sources — [mmff_minimize.cpp L241–272](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L241-L272),
[mmff_minimize.cpp L309–319](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L309-L319),
[mmff_minimize.cpp L529–562](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L529-L562),
[mmff.cu L402–517](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff.cu#L402-L517),
[mmff_kernels_device.cuh L1254–1294](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels_device.cuh#L1254-L1294).

### G29. Combine overlapping MMFF nonbonded interactions

**Confidence** Medium · **Improvement** Medium · **Implementation** Large

Van der Waals and electrostatic terms traverse separate atom-pair lists.
Each shared pair incurs two coordinate gathers, two reciprocal square roots,
two distance calculations and twelve gradient atomic additions. Both forces
are radial. The common geometry can serve both energy terms, and the summed
radial derivatives need six atomic additions for the two atoms.

Match the lists by atom pair during preparation and retain separate entries
for unmatched interactions. The gain depends on the actual overlap and on
amortizing the join over many evaluations. Optional terms, pair orientation,
1–4 scaling, dielectric models and the two functions' distinct behavior at
zero separation require explicit handling. Combining contributions also
changes accumulation order.

Sources — [mmff_kernels_device.cuh L185–232](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels_device.cuh#L185-L232),
[mmff_kernels_device.cuh L570–648](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels_device.cuh#L570-L648),
[mmff_kernels_device.cuh L1099–1127](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels_device.cuh#L1099-L1127),
[mmff_kernels_device.cuh L1260–1285](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/mmff_kernels_device.cuh#L1260-L1285).

### G30. Evaluate UFF van der Waals terms using squared distance

**Confidence** Medium · **Improvement** Medium · **Implementation** Small

Let $s=\lVert\Delta x\rVert^2$, where the displacement points from atom
2 to atom 1, and let $q=(x_{ij}^2/s)^3$. For positive separation and
positive equilibrium distance the existing energy and atom 1 gradient are

$$
E=\epsilon q(q-2), \qquad
\nabla_1 E=12\epsilon q(1-q)\Delta x/s.
$$

One reciprocal of $s$ supplies both $q$ and the gradient multiplier. This
avoids forming the seventh and thirteenth powers separately and dividing
each gradient component by distance. Comparing squared cutoffs can also
eliminate the square root where thresholds are nonnegative and safe to square.

The existing zero-distance gradient uses explicit signed values of 100.
Retain that branch and the energy's zero-distance behavior. Cutoff rounding,
overflow and the FP32 range may require the original comparison for some
inputs. Actual division savings depend on compiler transformations.

Sources — [uff_kernels_device.cuh L517–572](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/uff_kernels_device.cuh#L517-L572),
[uff_kernels_device.cuh L638–652](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/uff_kernels_device.cuh#L638-L652),
[uff_kernels_device.cuh L775–789](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/uff_kernels_device.cuh#L775-L789).

### G41. Capture only the atoms used by anchored constraints

**Confidence** High · **Improvement** Large · **Implementation** Medium (PY-4)

Every anchored constraint calls `GetPositions().ravel().tolist()` for all
conformers of the molecule. Comparing the resulting lists with the last
snapshot deduplicates storage only after conversion. The binding later
extracts the retained snapshots back into native vectors.

For 100 position constraints, 100 atoms and 100 conformers, that creates
three million Python coordinate values even if no positions change.
Capture only the referenced atoms per conformer in native code, or store
the resolved reference position, distance, angle or dihedral at addition
time. Each constraint uses at most four atoms. Preserve add-time anchoring
across subsequent coordinate edits, conformer-count validation and the
treatment of absolute constraints that need no snapshot.

Sources — [batchedForcefield.py L420–428](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.py#L420-L428),
[batchedForcefield.cpp L238–258](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.cpp#L238-L258),
[forcefield_constraints.h L112–134](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/forcefield_constraints.h#L112-L134),
[forcefield_constraints.cpp L58–113](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/forcefield_constraints.cpp#L58-L113),
[forcefield_constraints.cpp L130–170](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/forcefield_constraints.cpp#L130-L170).

### FF-1. Reuse topology-only UFF preparation across conformers

**Confidence** Medium · **Improvement** Large · **Implementation** Large

Both minimizers and the object binding construct contributions for each
conformer. Only cache work proven independent of coordinates and options.
Conformer-dependent van der Waals cutoffs and any geometry-dependent angle
choices still require evaluation. The extent of reusable work exposed outside
the excluded builder is uncertain. Caching the entire first conformer's terms is
unsafe.

Sources — [uff_minimize.cpp L174–187](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/uff_minimize.cpp#L174-L187),
[uff_minimize.cpp L400–413](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/uff_minimize.cpp#L400-L413),
[batchedForcefield.cpp L611–640](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.cpp#L611-L640).

### FF-2. Let UFF index arrays grow geometrically

**Confidence** High · **Improvement** Medium · **Implementation** Small

Every append reserves exactly the next size before pushing offset indices. Where
the allocator grants that exact capacity, 500 equal appends copy 249.5 times the
final index volume. Remove this reserve or reserve a batch total once. Nonbonded
arrays have the greatest exposure.

Source — [uff.cu L140–149](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/uff.cu#L140-L149).

### FF-5. Keep geometric growth when DG batch estimates fall short

**Confidence** High · **Improvement** Small · **Implementation** Small

The initial estimate comes from one molecule. A term family missing there can
exceed the estimate repeatedly. Drop exact per-add reservations after the
initial estimate to avoid successive copies of the growing prefix.

Sources — [dist_geom.cu L134–149](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/dist_geom.cu#L134-L149),
[dist_geom.cu L286–306](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/dist_geom.cu#L286-L306),
[dist_geom.cu L391–402](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/dist_geom.cu#L391-L402).

### PY-2. Build the persistent object forcefield only for direct evaluation

**Confidence** High · **Improvement** Large · **Implementation** Medium

The object constructor builds and uploads a full forcefield before minimize
calls a separate driver that prepares its own batches. Defer unused preparation.
Retain constraint snapshots, validation and the latest coordinate state for
later energy and gradient calls. Device-output coordinates may be newer than the
host molecule. A stale flag alone cannot reconstruct them.

Sources — [batchedForcefield.py L480–510](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.py#L480-L510),
[batchedForcefield.cpp L294–363](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.cpp#L294-L363),
[batchedForcefield.cpp L408–456](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.cpp#L408-L456),
[batchedForcefield.cpp L513–545](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.cpp#L513-L545),
[batchedForcefield.cpp L594–640](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/batchedForcefield.cpp#L594-L640).

### PY-3. Release the GIL during independent native operations

**Confidence** Medium · **Improvement** Large · **Implementation** Medium

Independent threaded GPU or CPU callers can otherwise serialize across a long
native call. Finish Python argument conversion before release, retain storage
owners and reacquire before constructing results. Shared state and thread safety
still matter. There is no expected single-caller speedup. Related GIL work
exists locally, with coverage varying by entry point.

Sources — [clustering.cpp L391–425](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/clustering.cpp#L391-L425),
[clustering.cpp L551–578](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/clustering.cpp#L551-L578),
[clustering.cpp L626–664](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/clustering.cpp#L626-L664),
[DataStructs.cpp L147–185](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/DataStructs.cpp#L147-L185),
[DataStructs.cpp L289–321](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/DataStructs.cpp#L289-L321).

## Embedding and device coordinates

### G6. Grow device coordinate collectors geometrically

**Confidence** High · **Improvement** Medium · **Implementation** Medium

The improvement is medium because this affects device-output runs only and
device-to-device copies are fast. The copy volume below is still quadratic.

`AsyncDeviceVector::resize()` allocates a new buffer and copies the old prefix
on every size change. ETKDG grows positions to the exact new length after
each nonempty append. Forcefield collection does the same for positions,
energies, and convergence flags. It also requests exact new capacities for
three host metadata vectors.

For B equal-sized nonempty appends of S bytes each to one collector, growth
alone copies S × B(B−1)/2 bytes. Relative to the final B × S bytes, the extra
copy volume is as follows.

| Appends per collector | Extra device copy volume |
| ---: | ---: |
| 10 | 4.5× final size |
| 100 | 49.5× final size |
| 1,000 | 499.5× final size |

Separate logical length from capacity and grow geometrically, preallocate
where the final size is known, or retain chunks until the final gather.
Logical length matters because ETKDG derives the next atom offset from
`positions.size()`. Finalization also uses sizes for peer staging. Keep
the ordering by molecule and conformer, attempt filtering, and stream
dependencies intact.

Sources — [device_vector.h L88–108](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/utils/device_vector.h#L88-L108),
[ff_device_collect.cpp L81–118](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/ff_device_collect.cpp#L81-L118),
[etkdg_device_collect.cu L97–155](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/etkdg_device_collect.cu#L97-L155),
[device_coord_collector.cpp L151–220](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/device_coord_collector.cpp#L151-L220).

### G8. Limit surplus ETKDG attempts

**Confidence** Low · **Improvement** Small · **Implementation** Medium

The spare-capacity fill is deliberate. It was added to shorten the tail of
large runs and is part of the reviewed snapshot. Surplus attempts occupy batch
slots that would otherwise be empty, so their main cost is host preparation,
which G18b reduces. The case for a limit is a tiny job, such as the example
below. Confidence is low and the improvement small for that reason.

The scheduler first issues attempts for outstanding conformers. It then
fills the remaining batch round-robin, ignoring the in-flight cap while
respecting each molecule's total attempt budget.

For one 30-atom molecule, one requested conformer, a batch size of 500,
and the default limit of ten attempts per atom, the first dispatch can
contain all 300 attempts. Even if attempt zero succeeds, the batch has
already incurred preparation and coordinate generation for the other 299.
Attempts that survive early checks also incur minimization and later checks.
Writeback discards surplus successes.

A bounded speculative allowance could account for remaining demand,
observed failure rates, and available parallelism. The tradeoff is additional
dispatch latency for hard molecules or an underfilled GPU. The scheduler must
retain per-molecule attempt budgets, deterministic attempt IDs for seeded
runs, and the rule that the lowest successful attempt IDs win even when
workers finish out of order. Changing speculation can also change reported
failure totals.

Sources — [etkdg.cpp L82–91](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L82-L91), [etkdg.cpp L128–144](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L128-L144),
[etkdg.cpp L206–209](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L206-L209), [etkdg_impl.cpp L273–288](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_impl.cpp#L273-L288),
[etkdg_impl.cpp L322–369](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_impl.cpp#L322-L369), [etkdg_stage_update_conformers.cu L45–60](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_update_conformers.cu#L45-L60),
[etkdg_device_collect.cu L101–120](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/etkdg_device_collect.cu#L101-L120).

### G15a. Skip the initial host upload for device coordinates

**Confidence** High · **Improvement** Small · **Implementation** Small

The MMFF and UFF BFGS paths upload initial host positions even when a device
input is supplied. The device-input index validates coverage and atom counts.
The subsequent broadcast replaces all destination coordinates, issuing one
copy per conformer. A cross-GPU copy also creates and records a source event
and enqueues a destination wait for each call.

Skip the host upload for validated device input. Host conformer data may
still be needed to construct the forcefield.

Sources — [mmff_minimize.cpp L288–303](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L288-L303),
[mmff_minimize.cpp L320–341](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L320-L341),
[uff_minimize.cpp L190–211](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/uff_minimize.cpp#L190-L211),
[ff_device_collect.cpp L216–269](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/ff_device_collect.cpp#L216-L269), [p2p.cpp L56–85](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/utils/p2p.cpp#L56-L85).

### G15b. Combine device coordinate transfers across conformers

**Confidence** High · **Improvement** Medium · **Implementation** Medium

Combine consecutive source ranges into single copies. For fragmented
layouts, gather on the source GPU and transfer a packed batch, or gather
directly when local. Preserve source readiness, destination stream ordering,
and the lifetime of temporary buffers.

Sources — [mmff_minimize.cpp L288–303](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L288-L303),
[mmff_minimize.cpp L320–341](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L320-L341),
[uff_minimize.cpp L190–211](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/uff_minimize.cpp#L190-L211),
[ff_device_collect.cpp L216–269](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/ff_device_collect.cpp#L216-L269), [p2p.cpp L56–85](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/utils/p2p.cpp#L56-L85).

### G16. Convert convergence flags on the GPU

**Confidence** High · **Improvement** Small · **Implementation** Small

Both forcefield collector overloads copy device statuses to a host vector
and synchronize. The CPU converts each status to an 8-bit flag using
`status == 0`, uploads that vector, and synchronizes again to protect its
lifetime.

A device conversion writing directly to the collector's appended range
would eliminate the round trip and both local waits. The two input types
are `int16_t` and `uint8_t`. The conversion must observe the producing
stream and complete before the source is reused or the result is consumed.
Any completion guarantee currently provided by these waits must be
preserved at the consumer boundary.

Sources — [ff_device_collect.cpp L81–166](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/ff_device_collect.cpp#L81-L166),
[device_coord_collector.cpp L243–276](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/device_coord_collector.cpp#L243-L276).

### G18a. Carry original ETKDG indices through sorting

**Confidence** High · **Improvement** Large · **Implementation** Small (ETK-2)

For device output, each sorted pointer searches the original array from
index zero for the first unused match. The matched indices form a permutation,
so N inputs require N(N+1)/2 inner-loop visits. That is 50,005,000 visits for
10,000 inputs and 5,000,050,000 for 100,000.

Carry original indices through sorting or build a per-pointer queue of
original slots consumed in input order. Repeated pointers are allowed in
device mode. The mapping must preserve first-unmatched occurrence semantics
and the association between returned coordinates and input slots.

Sources — [etkdg.cpp L123–126](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L123-L126), [etkdg.cpp L163–183](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L163-L183),
[etkdg.cpp L497–505](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L497-L505).

### G18b. Share immutable embedding data across attempts

**Confidence** High · **Improvement** Medium · **Implementation** Medium (ETK-4)

Batch assembly calls `cloneEmbedArgs` for each attempt. This copies vectors
for stereochemistry and forcefield details. With the all-in-one RDKit API,
it can also allocate and copy internal coordinates. Bounds and topological
distances already use shared ownership. Multiple conformers of the same
molecule and retries repeat the remaining copies.

The stages accept const embedding arguments. A batch of indices or const
references into the prepared data could share immutable fields. Any mutable
state reachable through pointers still needs isolation between attempts and
workers. Prepared data must outlive the stages that reference it.

Sources — [etkdg.cpp L330–355](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L330-L355), [embedder_utils.h L68–84](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/embedder_utils.h#L68-L84),
[embedder_utils.cpp L74–111](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/embedder_utils.cpp#L74-L111), [etkdg_stage_distgeom_minimize.cu L85–125](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L85-L125),
[etkdg_stage_aio_minimization.cu L156–208](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_aio_minimization.cu#L156-L208).

### G18c. Balance ETKDG preprocessing across CPU threads

**Confidence** Medium · **Improvement** Medium · **Implementation** Small (ETK-1)

The preparation loop receives molecules in descending atom-count order and
does not specify an OpenMP schedule. With contiguous static scheduling,
workers receiving the first ranges may have substantially more preparation
work. Interleaved static scheduling or dynamic scheduling would spread large
molecules across workers without changing output slots. The expected benefit
depends on input heterogeneity and the runtime's existing schedule.

Source — [etkdg.cpp L163–204](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L163-L204).

### ETK-3. Keep large ETKDG retries out of small-molecule batches

**Confidence** Medium · **Improvement** Large · **Implementation** Medium

Dispatch revisits earlier, larger molecules before filling the batch with
smaller ones. A single retry can repeatedly force batched minimization. Separate
the two sides of the 64-atom boundary where HYBRID routing applies. Preserve
deterministic attempt order, fairness, utilization and the remaining-attempt
budget. This addresses composition independently of G8.

Sources — [etkdg_impl.cpp L322–369](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_impl.cpp#L322-L369),
[etkdg_stage_distgeom_minimize.cu L184–200](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L184-L200).

### ETK-5. Retain DG parameter buffers across the two minimizations

**Confidence** High · **Improvement** Small · **Implementation** Medium

The conventional first and fourth-dimension stages share host terms but execute
the upload path twice. Retain the device terms across both calls. Refresh
weights, masks, iteration limits, coordinates and mutable evaluation state for
the second call.

Sources — [etkdg.cpp L410–434](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L410-L434),
[etkdg_stage_distgeom_minimize.cu L184–200](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L184-L200),
[etkdg_stage_distgeom_minimize.cu L233–254](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L233-L254).

### ETK-6. Restart only unconverged DG systems

**Confidence** Medium · **Improvement** Small · **Implementation** Medium

A repeated minimization can reset the entire stage because one system remains
active. Narrow the retry mask to survivors, preserving final energies and the
outer stage's activity state. This changes which already converged coordinates
receive extra optimization, so exact parity is uncertain.

Sources — [etkdg_stage_distgeom_minimize.cu L57–62](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L57-L62),
[etkdg_stage_distgeom_minimize.cu L204–212](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L204-L212),
[etkdg_stage_distgeom_minimize.cu L244–254](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L244-L254).

### ETK-7. Share reusable ETKDG contribution construction across workers

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Each dispatch worker builds and retains its own cache of molecular terms.
Prepare reusable immutable data per molecule or lazily initialize it once, and
release it after the last attempt completes. Retain attempt-dependent fields
separately. Upfront construction can increase peak storage and delay the first
dispatch.

Sources — [etkdg.cpp L304–307](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L304-L307),
[etkdg_stage_distgeom_minimize.cu L128–144](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_distgeom_minimize.cu#L128-L144),
[etkdg_stage_etk_minimization.cu L140–153](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_stage_etk_minimization.cu#L140-L153).

### ETK-8. Reuse host coordinate-generation staging buffers

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

With random coordinates disabled, host sampling builds temporary distance
matrices and packs a fresh padded batch. Reserve the collection, reuse
worker-local staging and write normalized samples directly where possible.
Preserve seeded sample order and transfer lifetimes. This concerns host
preparation only and excludes the eigensolver.

Source — [coord_gen.cu L231–285](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/forcefields/coord_gen.cu#L231-L285).

### ETK-9. Parallelize host symmetry-map construction for RMS pruning

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Host self-matches are collected serially for molecules with multiple conformers.
Produce per-molecule results concurrently before flattening in deterministic
order. Duplicate input pointers require safe handling of any mutable RDKit
state. G26 addresses the GPU work.

Source — [device_conformer_pruning.cpp L83–98](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/device_conformer_pruning.cpp#L83-L98).

### ETK-10. Overlap ETKDG preparation and GPU dispatch

**Confidence** Medium · **Improvement** Large · **Implementation** Large

All preparation finishes before dispatch begins. A bounded stream of prepared
molecules could hide CPU work on large inputs. Release data after its final
in-flight attempt, maintain deterministic scheduling and preserve failure
behavior when later preparation fails.

Sources — [etkdg.cpp L185–204](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L185-L204),
[etkdg.cpp L283–310](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L283-L310),
[etkdg.cpp L538–593](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L538-L593).

## Substructure search

### G31. Build simple query masks directly in DFS

**Confidence** Medium · **Improvement** Large · **Implementation** Medium (SUB-11)

The label kernel assigns a block to each pair, clears a shared matrix,
atomically sets matching bits and writes the target-major matrix to global
memory. A DFS warp then loads its pair's matrix and transposes the rows
with ballots to obtain one target mask per query atom.

For nonrecursive AND-only queries, each lane can hold the packed properties
of one target atom per 32-atom group. Evaluate the current query mask against
those properties and ballot the results directly into `depthCandidates`.
A warp can reject the pair as soon as a query atom has no compatible target.
This eliminates the separate label launch, intermediate matrix traffic and
atomic construction on that path.

Larger pairs can benefit from the existing block-level parallelism.
Register pressure, Boolean expression trees, recursive queries and other
consumers of the full label matrix limit the scope of fusion.

Sources — [graph_labeler.cuh L91–160](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/graph_labeler.cuh#L91-L160),
[substruct_kernels.cu L169–187](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_kernels.cu#L169-L187),
[substruct_kernels.cu L213–245](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_kernels.cu#L213-L245),
[substruct_kernels.cu L628–670](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_kernels.cu#L628-L670),
[substruct_dfs.cuh L248–284](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_dfs.cuh#L248-L284),
[substruct_dfs.cuh L342–355](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_dfs.cuh#L342-L355).

### G32. Reject infeasible structural matches before DFS

**Confidence** Medium · **Improvement** Medium · **Implementation** Small

The label path checks atom predicates and DFS rejects empty candidate
columns. Two additional necessary conditions follow from injective matching.

- A target atom needs at least as many distinct graph neighbors as its
  query atom has distinct neighbors in the graph being mapped. This bound
  applies even to a wildcard without an explicit SMARTS degree predicate.
  Use the query adjacency, independently of the packed degree predicate.
- The union of all candidate masks must contain at least as many targets as
  there are query atoms. The same bound holds for any subset. Three query
  atoms sharing an identical two-target mask cannot all be mapped.

The first check fits into atom comparison and the full-union check can
accumulate the existing ballots. Identical-mask grouping has additional
cost. The benefit depends on how often such pairs would otherwise reach
expensive backtracking. Recursive subqueries have their own mapping scope.

Sources — [molecules.cpp L111–112](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L111-L112),
[molecules.cpp L633–636](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L633-L636),
[molecules.cpp L1463–1484](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L1463-L1484),
[graph_labeler.cuh L129–160](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/graph_labeler.cuh#L129-L160),
[substruct_dfs.cuh L248–284](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_dfs.cuh#L248-L284),
[substruct_dfs.cuh L342–355](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_dfs.cuh#L342-L355),
[warp_dfs.cuh L103–127](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/subgraph/warp_dfs.cuh#L103-L127).

### G33. Stop Boolean DFS when any lane finds a match

**Confidence** Medium · **Improvement** Medium · **Implementation** Small (SUB-14)

The Boolean search sets a limit of one and dispatches the count path.
A lane with a match stops, but other lanes can exhaust their own subtrees
before the final warp reduction. The root loop already accepts an abort
callback. The substructure caller currently supplies one that returns false.

A Boolean specialization could atomically publish success in a per-warp
shared flag and poll it between roots and periodically during long searches.
A warp collective inside divergent backtracking would be unsafe. Preserve
the successful lane's result and confine cancellation to existence queries.
Counting all matches and painting recursive roots need different semantics.

The payoff is concentrated in searches where a cheap hit shares a warp
with expensive unsuccessful branches. Frequent polling can slow negatives.

Sources — [substruct_search.cu L664–671](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L664-L671),
[substruct_search.cu L1373–1384](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L1373-L1384),
[substruct_search.cu L1435–1446](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L1435-L1446),
[substruct_kernels.cu L1269–1292](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_kernels.cu#L1269-L1292),
[substruct_dfs.cuh L457–500](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_dfs.cuh#L457-L500),
[warp_dfs.cuh L110–161](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/subgraph/warp_dfs.cuh#L110-L161).

### G34a. Reduce SubstructLibrary counts and existence flags

**Confidence** High · **Improvement** Medium · **Implementation** Medium

`countMatches` requests all matches and returns the list size.
`hasMatch` requests one result and checks whether the list is empty.
The shared implementation collects matching IDs, sorts the merged GPU
results and checks CPU fallback targets that could affect ID ordering.

Reduce match flags to a count or an existence flag per GPU. Count each
matching target once regardless of its embedding count. Counts must
include all matching CPU fallback targets. For existence queries a GPU
hit already determines the answer, and a CPU fallback scan can stop on
its first hit. The ordering requirements remain with the list-returning API.

Sources — [substruct_library.cpp L368–377](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L368-L377),
[substruct_library.cpp L604–655](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L604-L655),
[substruct_library.cpp L682–706](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L682-L706).

### G34b. Feed GPU screening results directly into search

**Confidence** High · **Improvement** Medium · **Implementation** Large

The improvement is medium. The change removes a count readback, a copy and two
stream waits per query per GPU. The search itself is unchanged.

The fingerprint screen compacts survivor indices on the GPU, reads the
count back and synchronizes, then copies nonempty indices to the host and
synchronizes again. The library copies them into a vector and the host
planner uses them to construct search work for the GPU.

A persistent-target path for a single nonrecursive query can consume the
resident count and indices directly, using a bounded grid that reads the
count on-device. Keep the mapping from compacted indices to library IDs
and the CPU fallback population. Recursive preprocessing and ordered output
need their existing indexing guarantees. This change can operate independently
of the scalar result reductions in G34a.

Sources — [pattern_screen.cu L161–179](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/pattern_screen.cu#L161-L179),
[substruct_library.cpp L659–706](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L659-L706),
[substruct_search.cu L844–882](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L844-L882),
[substruct_search.cu L1435–1468](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L1435-L1468).

### SUB-1. Route simple query atoms to packed mask comparisons

**Confidence** High · **Improvement** Medium · **Implementation** Small

Query packing emits tree metadata even for single leaves. A non-null tree
pointer therefore selects the interpreter for ordinary simple queries. Record
whether every expression is a direct packed leaf, or shortcut verified leaves
individually. Comparison opcodes, recursive matches and compound expressions
cannot be identified by instruction count alone. This is separable from G31.

Sources — [molecules.cpp L1552–1567](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L1552-L1567),
[molecules.cpp L1633–1645](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L1633-L1645),
[molecules_device.cuh L125](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules_device.cuh#L125),
[graph_labeler.cuh L100–158](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/graph_labeler.cuh#L100-L158).

### SUB-2. Partition substructure targets by kernel tier

**Confidence** Medium · **Improvement** Large · **Implementation** Medium

A single large target can force wider masks for a whole chunk or persistent
library. Partition by the supported 32, 64 and 128 atom tiers and select each
launch using both target and query constraints. Carry target ID remapping
through screening, painting, fallback and ordered output. Extra launches can
hurt small inputs.

Sources — [substruct_search.cu L123–164](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L123-L164),
[substruct_search.cu L937–950](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L937-L950).

### SUB-3. Avoid serial CPU recomputation of overflowing match searches

**Confidence** High · **Improvement** Large · **Implementation** Medium

Unlimited output reserves as many embeddings as target atoms. A 30-carbon chain
can produce 58 oriented matches for CC. Overflow sends that pair to CPU fallback
and remaining work drains serially after the GPU pipeline. Retry completed
searches using checked exact output counts where available. Partial-search
overflow has no guaranteed exact count and needs a separate retry or fallback.
Bound memory and parallelize independent fallback work with producer-aware
shutdown.

Sources — [minibatch_planner.cpp L28–35](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/minibatch_planner.cpp#L28-L35),
[substruct_search_internal.cpp L329–348](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search_internal.cpp#L329-L348),
[substruct_search.cu L1298–1309](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L1298-L1309).

### SUB-4. Flatten substructure matches directly into CSR storage

**Confidence** High · **Improvement** Medium · **Implementation** Medium

A heap vector per match is later copied by a serial target-by-query map scan
under the GIL. Scatter counts, prefix-sum offsets, allocate exact output arrays
and fill from flat chunks while the GIL is released. Preserve pair and match
order and check offset widths. The map insertion lock is released before the
per-match fill.

Sources — [substruct_search_internal.cpp L350–379](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search_internal.cpp#L350-L379),
[substructure.cpp L160–203](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/substructure.cpp#L160-L203).

### SUB-5. Use atom-set keys for substructure uniquification

**Confidence** High · **Improvement** Medium · **Implementation** Medium

The serial host pass sorts copied atom indices for each embedding. A 128-bit
membership key represents an atom set for GPU-sized targets. Filter independent
pairs in parallel, retaining the first mapping, stable order and final limit.
Larger fallback targets need a wider representation.

Source — [substruct_search.cu L1025–1058](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L1025-L1058).

### SUB-6. Size the pinned pool with the executor count

**Confidence** Medium · **Improvement** Small · **Implementation** Small

With one preprocessing worker the pool has two buffers. A third executor cannot
remain occupied if each outstanding batch retains a buffer. Account for executor
demand as well as producers, including the pinned-memory limit and persistent
workspace estimates. Larger pools help only when buffers are the bottleneck.

Sources — [substruct_search.cu L638–650](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L638-L650),
[substruct_search.cu L738–757](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L738-L757),
[substruct_library.cpp L569–578](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L569-L578).

### SUB-7. Retain recursive SMARTS fingerprint screening

**Confidence** High · **Improvement** Large · **Implementation** Medium

Recursive painting assumes contiguous targets. The planner discards the screened
subset for recursive queries. Carry selected target IDs through every paint
depth, separating global target IDs from local scratch offsets. This can avoid
painting the whole library when few targets pass screening.

Sources — [substruct_search.cu L1248–1256](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L1248-L1256),
[substruct_kernels.cu L274–290](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_kernels.cu#L274-L290),
[substruct_kernels.cu L486–506](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_kernels.cu#L486-L506),
[substruct_kernels.cu L704–720](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_kernels.cu#L704-L720).

### SUB-8. Share repeated recursive patterns across queries

**Confidence** Medium · **Improvement** Medium · **Implementation** Large

Deduplication is scoped to one query. Group equivalent patterns across a query
batch and fan out results into the correct per-query masks. Include nested
dependencies and matching semantics in equivalence. This helps catalogs with
repeated subexpressions.

Source — [recursive_preprocessor.cu L38–74](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/recursive_preprocessor.cu#L38-L74).

### SUB-9. Shrink substructure mapping transfers

**Confidence** High · **Improvement** Medium · **Implementation** Medium

The output index buffer is sized for capacity and uses two bytes per target atom
ID. GPU target IDs fit in a byte. Preserve sentinel conventions and widen for
host results. Compact live mapping ranges on device for sparse output when
smaller transfers justify a scan and count readback. Persistent workspaces may
already amortize pinning.

Sources — [substruct_search.cu L725–757](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L725-L757),
[substruct_search_internal.cpp L108–132](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search_internal.cpp#L108-L132).

### SUB-10. Combine target eligibility checks with molecule packing

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Fallback classification and target construction both walk atoms and incident
bonds. A single pass could append into provisional ranges and discard partial
results after a failed limit or ring check. Preserve all fallback criteria and
hydrogen counts.

Sources — [molecules.cpp L141–199](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L141-L199),
[molecules.cpp L2148–2200](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L2148-L2200),
[substruct_search.cu L901–944](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L901-L944).

### SUB-12. Parallelize library matching of CPU-only targets

**Confidence** Medium · **Improvement** Small · **Implementation** Medium

The library tests unsupported targets serially. Independent matches can populate
per-ID flags, followed by a stable merge respecting the cutoff ID. Preserve
query thread safety and avoid oversubscription for concurrent callers.

Source — [substruct_library.cpp L629–655](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L629-L655).

### SUB-13. Stop planning library work once a result limit is settled

**Confidence** Medium · **Improvement** Large · **Implementation** Medium

A Boolean hit settles existence immediately. For limited ordered lists, stop
only when all smaller IDs are resolved across outstanding batches, CPU fallback
and GPU partitions. In-flight buffers must remain valid. This is complementary
to the scalar reduction in G34a.

Sources — [substruct_library.cpp L604–655](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L604-L655),
[substruct_library.cpp L659–706](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_library.cpp#L659-L706).

### SUB-15. Remove unused substructure transfers

**Confidence** Medium · **Improvement** Small · **Implementation** Small

Query atom counts are uploaded per mini-batch and packed targets carry bond
counts. Elide transfers for specializations that do not consume these fields.
Preserve host sizing, fallback and any other algorithms that use the arrays.

Sources — [substruct_search.cu L280–292](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L280-L292),
[substruct_search.cu L322–333](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L322-L333),
[molecules.cpp L384–402](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L384-L402).

### SUB-16. Narrow DFS depth masks and prepack adjacency

**Confidence** Low · **Improvement** Small · **Implementation** Medium

Repeated searches decode each target's byte-wise bonds. Store the packed words
once and specialize depth bitsets to the query limit where legal. Extra
persistent storage and compiler register allocation determine the payoff.

Sources — [substruct_dfs.cuh L113–129](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_dfs.cuh#L113-L129),
[candidate_tables.cuh L104–121](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/subgraph/candidate_tables.cuh#L104-L121),
[candidate_tables.cuh L338–339](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/subgraph/candidate_tables.cuh#L338-L339).

### SUB-17. Preallocate the Python library result list

**Confidence** Medium · **Improvement** Small · **Implementation** Small

Large result sets pay one append per target. Fill an exactly sized list in order
with correct reference ownership. Integer boxing remains necessary for list
compatibility. An array return would be a separate API decision.

Source — [substructLibrary.cpp L55–67](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/substructLibrary.cpp#L55-L67).

## Maximum common substructure

### G9a. Cache MCS graphs and label keys per molecule

**Confidence** High · **Improvement** Large · **Implementation** Medium (MCS-3)

Each pair independently checks GPU eligibility, creates atom and bond label
maps, traverses both molecules, and builds two labeled graphs on the GPU
path. An upper-triangular all-pairs search without the diagonal over 1,000
GPU-eligible molecules constructs 999,000 graphs for 1,000 input molecules.

Cache topology, eligibility, and parameter-dependent label keys per molecule
within the call. The current numeric labels are interned in maps shared by
the two members of each pair. Independently numbered graphs cannot safely be
compared. Pair-local remapping of cached keys or a consistent batch dictionary
with checked 16-bit label capacity would preserve equality semantics.

Sources — [mcs_search.cu L206–234](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L206-L234),
[mcs_search.cu L397–416](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L397-L416), [mcs_search.cu L489–554](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L489-L554),
[mcs_search.cu L702–703](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L702-L703), [mcs_search.cu L729–755](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L729-L755),
[fmcs.cu L522–552](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs.cu#L522-L552), [fmcs.cu L683–736](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs.cu#L683-L736).

### G9b. Overlap MCS pair preparation and GPU execution

**Confidence** Medium · **Improvement** Medium · **Implementation** Large (MCS-3)

All pair preparation, including RDKit
fallback work, completes before GPU runners start. Within each runner, all
tier chunks are prepared before the executor ring starts. A bounded queue
could overlap host preparation with GPU work and reduce peak storage.
The executor currently uses maxima over all chunks to size its buffers, so
streaming requires bounded per-tier sizes or safe growth between uses.
Result indices, pair orientation, fallback behavior, and timeout semantics
must remain stable.

Sources — [mcs_search.cu L206–234](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L206-L234),
[mcs_search.cu L397–416](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L397-L416), [mcs_search.cu L489–554](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L489-L554),
[mcs_search.cu L702–703](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L702-L703), [mcs_search.cu L729–755](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/mcs_search.cu#L729-L755),
[fmcs.cu L522–552](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs.cu#L522-L552), [fmcs.cu L683–736](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs.cu#L683-L736).

### G42. Generate MCS pair indices in native code

**Confidence** High · **Improvement** Small · **Implementation** Medium (MCS-3)

The improvement is small next to the all-pairs search over the same pairs.

Python generates every pair as a tuple, converts its list to a tuple, and
passes a fresh list to the binding. The binding extracts both integers of
each pair into a native vector. The default upper triangle for 5,000
molecules contains 12,497,500 pairs.

Pass the generation mode and dimensions to native preprocessing, generating
pairs there in the same orientation and order. Chunked generation also fits
the pipeline in G9b. The binding can bypass the Python-to-native conversion
while retaining explicit user pairs. The public `MCSBatchResult.pairs`
field is a tuple. Avoiding its construction entirely would require compatible
lazy materialization, including indexing and the diagonal options. This
cost is independent of graph reuse in G9a.

Sources — [mcs.py L74–101](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mcs.py#L74-L101),
[mcs.py L213–222](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mcs.py#L213-L222),
[mcs.py L384–427](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mcs.py#L384-L427),
[mcs.py L447–460](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mcs.py#L447-L460),
[mcs.cpp L90–104](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mcs.cpp#L90-L104),
[mcs.cpp L155–161](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/mcs.cpp#L155-L161).

### MCS-1. Vary the number of warps assigned to each MCS pair

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Up to 64 atoms, 16 groups share one pair and synchronize between rounds. Fewer
groups could increase concurrent pairs and reduce straggler waits in saturated
launches. Register count, shared memory and scheduling all constrain residency.
A difficult pair may benefit from the original width.

Sources — [fmcs_match.cuh L76–87](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_match.cuh#L76-L87),
[fmcs.cu L420–443](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs.cu#L420-L443).

### MCS-2. Prune MCS supersets of failed bond subsets

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

A failed exact embedding for a fixed parent and bond subset rules out its
supersets. Enumerate smaller subsets first and retain a small set of failures.
Exclude incumbent-bound skips, timeouts and incomplete searches from this cache.
Reordering can delay a strong incumbent and affect ties, queues and timeout
behavior.

Sources — [fmcs_kernel.cuh L311–380](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_kernel.cuh#L311-L380),
[fmcs_match.cuh L975–990](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_match.cuh#L975-L990).

### MCS-3. Build compatibility rows from per-label masks

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Pair descriptors build atom and bond compatibility bit by bit. Reuse target
masks by label and assemble rows word-wise where comparison semantics permit.
Construct independent descriptors in the host pool without extra table copies.
Graph caching, chunk overlap and Python pair generation are G9a, G9b and G42.

Sources — [fmcs_policy.cuh L112–146](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_policy.cuh#L112-L146),
[fmcs.cu L683–701](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs.cu#L683-L701).

### MCS-4. Bound MCS seed queue memory by concurrent work

**Confidence** Medium · **Improvement** Medium · **Implementation** Large

Queue storage scales with all pairs submitted to the executor. A bounded
persistent grid could reuse a private slab per block across pairs, trading
scheduling overhead for lower peak memory and fewer chunks. Reset all queue
state and preserve pair-local timeout semantics. Avoid waiting on other
unscheduled blocks to release a slab.

Sources — [fmcs.cu L401–439](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs.cu#L401-L439),
[fmcs_kernel.cuh L62–78](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_kernel.cuh#L62-L78).

### MCS-5. Hoist invariant keys and scan only new MCS bonds

**Confidence** Medium · **Improvement** Small · **Implementation** Small

During ordering only part of the key depends on the current mapping. Keep
invariant fields live when affordable. Enumerate the child-minus-parent bond
mask for greedy extension while preserving the original bond order.

Sources — [fmcs_match.cuh L600–617](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_match.cuh#L600-L617),
[fmcs_match.cuh L898–915](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_match.cuh#L898-L915).

### MCS-6. Cache the MCS DFS stack top

**Confidence** Low · **Improvement** Small · **Implementation** Medium

Dynamic stack indexing can introduce dependent local-memory loads. Retain the
current frame in registers and restore it on backtrack if this reduces actual
loads without creating new spills.

Sources — [warp_dfs.cuh L141–159](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/subgraph/warp_dfs.cuh#L141-L159),
[fmcs_match.cuh L684–687](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_match.cuh#L684-L687).

### MCS-7. Reduce shared MCS state per group

**Confidence** Low · **Improvement** Small · **Implementation** Medium

Pack NewBond fields where their ranges allow and use compressed rows for sparse
back edges, retaining alignment and all group synchronization. The effect
depends on whether shared storage limits concurrent blocks.

Sources — [fmcs_seed.cuh L36–43](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_seed.cuh#L36-L43),
[fmcs_match.cuh L239–240](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_match.cuh#L239-L240).

## Fingerprints and similarity

### G3. Split fingerprint top-k searches across library partitions

**Confidence** High · **Improvement** Large · **Implementation** Medium

The search assigns one warp per query and eight queries per block. Its grid
size depends only on the query count. Each block scans successive 64-row
library tiles until the search ends or the popcount bounds permit pruning.

| Queries | Search blocks |
| ---: | ---: |
| 1 | 1 |
| 8 | 1 |
| 100 | 13 |
| 1,000 | 125 |

A single query against ten million library fingerprints still launches just
one block. All its threads can help load tiles, but only one warp computes
intersections for the query.

For small query batches and large candidate ranges, split the library across
blocks, retain each partition's top k, then merge the partial lists. Under
the same total ordering, a hit below rank k in its partition cannot enter the
global top k. Preserve exact double-precision ranking, lower-original-index
tie breaking, threshold behavior, self exclusion, and missing-result padding.
Partition-local bounds can prune less aggressively, and the merge uses extra
storage. The existing mapping has advantages for large query batches.

Sources — [fingerprint_search.cu L36–48](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fingerprint_search.cu#L36-L48),
[fingerprint_search.cu L109–116](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fingerprint_search.cu#L109-L116),
[fingerprint_search.cu L246–330](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fingerprint_search.cu#L246-L330),
[fingerprint_search.cu L334–414](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fingerprint_search.cu#L334-L414).

### G5a. Compare adjacent Morgan neighborhoods after sorting

**Confidence** High · **Improvement** Medium · **Implementation** Small (FP-4)

The tuple comparator orders by neighborhood bit vector, then invariant, then
original atom index. Equal neighborhood keys are contiguous. Yet each sorted
lane searches all earlier positions for the same neighborhood. With 128 valid
distinct entries, the current-round check performs 8,128 comparisons across
the tile. Comparing each entry to its immediate predecessor requires 127.

Retain the first entry in each equal-key run and preserve the original-index
mapping for marking dead atoms. Dead and padding entries need well-defined
keys, especially for isolated atoms (see bug B1). Adjacent comparison applies
to the current round. Prior-radius history has a different layout.

Sources — [morgan_fingerprint_kernels.cu L65–78](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L65-L78),
[morgan_fingerprint_kernels.cu L132–150](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L132-L150),
[morgan_fingerprint_kernels.cu L318–418](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L318-L418),
[morgan_fingerprint_gpu.cpp L530–539](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L530-L539).

### G5b. Skip unnecessary Morgan history reads and writes

**Confidence** High · **Improvement** Small · **Implementation** Small (FP-3)

The history search also visits entries already marked dead or duplicate.
Those lanes cannot emit another bit. Radius zero is cleared but never populated
with bond neighborhoods, so live nonempty neighborhoods cannot match it.
The last radius writes history that no subsequent iteration reads. Removing
these operations can reduce global memory traffic independently of the sort.

Sources — [morgan_fingerprint_kernels.cu L65–78](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L65-L78),
[morgan_fingerprint_kernels.cu L132–150](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L132-L150),
[morgan_fingerprint_kernels.cu L318–418](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L318-L418),
[morgan_fingerprint_gpu.cpp L530–539](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L530-L539).

### G13. Distribute Morgan fingerprint clearing and output

**Confidence** High · **Improvement** Small · **Implementation** Small

Tile lane zero clears the shared fingerprint and later assigns the entire
fingerprint to global memory. A 4,096-bit fingerprint has 128 32-bit words.
Distributing words across the tile would parallelize both operations and
allow neighboring lanes to write neighboring words. `FlatBitVect` already
has a `clearParallel()` helper.

All participating lanes must finish clearing before the first atomic bit
update and finish updating before the output copy. The final copy must cover
the entire fingerprint even when the molecule has fewer atoms than tile lanes.
This change is most relevant to wide fingerprints.

Sources — [morgan_fingerprint_kernels.cu L239–270](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L239-L270),
[morgan_fingerprint_kernels.cu L424–432](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L424-L432),
[flat_bit_vect.h L173–186](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/data_structures/flat_bit_vect.h#L173-L186).

### G14a. Allocate Morgan buffers for active size classes

**Confidence** High · **Improvement** Medium · **Implementation** Medium

Before classifying molecules, the GPU implementation provisions 32-, 64-,
and 128-atom buffers at full dispatch capacity for every worker. This
includes size classes absent from the input. Pinned staging is sized for
128 atoms per molecule for all workers. The buffers persist, so the cost
mix differs between initial allocation, growth, and steady-state calls.

Classifying before allocation allows each worker to provision just the
reachable classes. A worker can draw from several buckets, and its prior
pinned transfers must finish before staging memory is reused or replaced.

Sources — [morgan_fingerprint_gpu.cpp L209–275](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L209-L275),
[morgan_fingerprint_gpu.cpp L350–401](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L350-L401),
[morgan_fingerprint_gpu.cpp L449–497](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L449-L497),
[morgan_fingerprint_gpu.cpp L524–545](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L524-L545),
[morgan_fingerprint_kernels.cu L435–482](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L435-L482).

### G14b. Clear and upload only live Morgan data

**Confidence** High · **Improvement** Small · **Implementation** Small

Every dispatch clears the entire retained neighborhood buffer for its size
class. The launcher only exposes the prefix of
`maxAtoms × nMolecules × (maxRadius + 1)` entries. The atom-count copy also
uses the dispatch capacity even though the kernel sees only the compacted
molecule count.

Clearing and uploading only the live prefixes avoids excess work on partial
batches and after larger calls.

Sources — [morgan_fingerprint_gpu.cpp L209–275](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L209-L275),
[morgan_fingerprint_gpu.cpp L350–401](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L350-L401),
[morgan_fingerprint_gpu.cpp L449–497](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L449-L497),
[morgan_fingerprint_gpu.cpp L524–545](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L524-L545),
[morgan_fingerprint_kernels.cu L435–482](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L435-L482).

### G17. Reuse row popcounts in tensor-core similarity

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium (FP-5)

For each binary matrix fragment, Tanimoto accumulates AND and XOR counts.
Cosine accumulates AND, XOR, and complemented-AND counts. Given population
counts A and B for the input fingerprints and intersection I, the denominators
are A + B − I for Tanimoto and √(A × B) for cosine. Only I requires a
pairwise binary matrix operation.

Precompute the row counts once and reuse them across output tiles. This
reduces the binary matrix operations per fragment from two to one for
Tanimoto and three to one for cosine. The SIMT path already computes
similarity from intersection and row counts. The tensor path must preserve
its output precision and zero-denominator conventions.

The reduction in matrix operations does not imply proportional runtime
savings. Extra row-count preparation and loads, output bandwidth, and
matrix shape can dominate. Larger dense comparisons offer more reuse than
short or narrow comparisons.

Sources — [similarity_op.cuh L32–121](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/similarity_op.cuh#L32-L121),
[similarity_kernels.cu L197–258](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/similarity_kernels.cu#L197-L258),
[similarity_kernels.cu L364–399](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/similarity_kernels.cu#L364-L399),
[fingerprint_similarity_device.cuh L19–59](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fingerprint_similarity_device.cuh#L19-L59).

### G27. Pack and transpose Morgan adjacency data

**Confidence** High · **Improvement** Medium · **Implementation** Medium

GPU buckets require fewer than 128 atoms and fewer than 128 bonds. Each
atom currently has eight 16-bit bond indices and eight 16-bit neighboring
atom indices. Pack a bond and neighbor into two bytes of one 16-bit value
with a reserved sentinel such as `0xff` for an unused slot.

Changing the GPU layout from `[molecule][atom][slot]` to
`[molecule][slot][atom]` makes neighboring lanes read neighboring entries
at each step. Currently they access two arrays at a 16-byte stride per lane.
For a 128-atom bucket the two adjacency arrays occupy 4,096 bytes per molecule
before packing and 2,048 afterward. This halves their staging and transfer
volume and combines two source-level loads at each visit. CPU processing
of larger molecules still needs its wider index range.

Sources — [morgan_fingerprint_common.cpp L90–130](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_common.cpp#L90-L130),
[morgan_fingerprint_gpu.cpp L43–50](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L43-L50),
[morgan_fingerprint_gpu.cpp L510–528](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L510-L528),
[morgan_fingerprint_kernels.cu L104–129](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L104-L129),
[morgan_fingerprint_kernels.cu L198–215](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L198-L215).

### FP-1. Offer FP32 cross-similarity output

**Confidence** High · **Improvement** Large · **Implementation** Medium

Tensor kernels stage FP32 scores and widen to double for output. An opt-in FP32
result halves output bytes and downstream transfers on that path. Preserve the
public default. The SIMT path can compute true double precision, so FP32 also
changes values there.

Sources — [load_store.cuh L253–275](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/load_store.cuh#L253-L275),
[similarity_kernels.cu L239–275](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/similarity_kernels.cu#L239-L275),
[similarity_kernels.cu L382–399](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/similarity_kernels.cu#L382-L399),
[similarity_kernels.cu L416–439](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/similarity_kernels.cu#L416-L439).

### FP-2. Avoid initializing and copying large similarity results unnecessarily

**Confidence** High · **Improvement** Medium · **Implementation** Medium

Value-initializing the entire host output touches it before every element is
overwritten. Allocate uninitialized storage with matching Python ownership and
guarantee complete writes. Reusing pinned staging for large one-shot copies is a
separate tradeoff because the staging copy itself costs bandwidth.

Sources — [similarity.cpp L119–166](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/similarity.cpp#L119-L166),
[DataStructs.cpp L68–94](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/DataStructs.cpp#L68-L94).

### FP-6. Specialize full-word chunks in fingerprint search

**Confidence** Medium · **Improvement** Small · **Implementation** Small

The cooperative tile load divides by the runtime word count. For full 32-word
chunks use fixed shifts and masks. Retain correct bounds or the existing path
for short tails. The generated instruction savings are unknown.

Source — [fingerprint_search.cu L270–292](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fingerprint_search.cu#L270-L292).

### FP-7. Combine Morgan degree validation with adjacency construction

**Confidence** Medium · **Improvement** Small · **Implementation** Medium

The preliminary walk checks the same degree cap encountered during bond
insertion. Detect overflow in the packing pass and route the molecule to CPU
fallback without exposing partial GPU records. Preserve output indices.

Sources — [morgan_fingerprint_gpu.cpp L127–137](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L127-L137),
[morgan_fingerprint_gpu.cpp L479–504](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L479-L504),
[morgan_fingerprint_common.cpp L109–130](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_common.cpp#L109-L130).

### FP-8. Pack and unpack fingerprints without expanded int64 intermediates

**Confidence** High · **Improvement** Large · **Implementation** Small

One million 2,048-bit fingerprints need 256 MB packed. One expanded int64
intermediate needs 16.384 GB. Operate in byte groups or fuse the bit shifts and
packing into a kernel, preserving bit order, padding, device and signed-input
handling.

Source — [fingerprints.py L34–81](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/fingerprints.py#L34-L81).

### FP-9. Keep bounded Morgan history in shared memory

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Small radii and atom buckets may permit block-local history, avoiding repeated
global scans and clears. Budget by radius and tile count, with a global fallback
for larger configurations. This trades storage against occupancy and overlaps
G5b.

Sources — [morgan_fingerprint_kernels.cu L220–221](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L220-L221),
[morgan_fingerprint_kernels.cu L399–414](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L399-L414),
[morgan_fingerprint_gpu.cpp L228–240](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L228-L240).

### FP-10. Initialize only observable Morgan staging entries

**Confidence** Medium · **Improvement** Small · **Implementation** Medium

The host fills entire staging arrays before writing live atoms. A GPU-specific
packer could write each list terminator and only required padding. Retain the
documented zero and sentinel behavior for other consumers and define all keys
used by inactive lanes.

Sources — [morgan_fingerprint_common.cpp L79–98](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_common.cpp#L79-L98),
[morgan_fingerprint_common.h L60–72](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_common.h#L60-L72).

### FP-11. Use binary tensor tiles in broad fingerprint searches

**Confidence** Low · **Improvement** Large · **Implementation** Large

A full 64-row tile against eight active queries exposes a binary matrix product.
Tensor intersections may help when pruning is weak. Staging costs, partial tiles
and loss of per-query pruning may dominate. Keep exact ranking and comparison
semantics.

Source — [fingerprint_search.cu L263–294](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fingerprint_search.cu#L263-L294).

### FP-12. Convert explicit fingerprints a word at a time

**Confidence** Medium · **Improvement** Small · **Implementation** Small

The C++ result conversion and large-molecule fallback visit individual bits.
Bulk conversion or set-bit iteration can reduce CPU work on large batches where
representation and bit order permit it.

Sources — [morgan_fingerprint_gpu.cpp L305–325](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L305-L325),
[morgan_fingerprint_gpu.cpp L589–599](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_gpu.cpp#L589-L599).

## Clustering and selection

### G20. Compute K-means++ distances from packed fingerprints

**Confidence** High · **Improvement** Large · **Implementation** Medium (CL-3)

Each seeding round expands the most recently selected fingerprint rows into
dense centers, computes their norms, packs the centers, and runs the general
assignment kernel. That kernel stages and multiplies a full 256-center tile
even when the batch contains just one center.

| Requested clusters | Centers compared per round | Tile width |
| ---: | ---: | ---: |
| 32 | 1 | 256 |
| 64 | 1 | 256 |
| 256 | 1 initially, then 3 or 4 | 256 |
| 1,024 | 1 initially, then 15 or 16 | 256 |

The first center is sampled separately. The remaining selections span at most
64 rounds. During seeding, every center is an input fingerprint. For small
batches a dedicated kernel can compute intersections with `popc(lhs & rhs)`,
reuse the existing row popcounts, update each row's running minimum weight,
and produce the sampling key. This avoids the padded matrix work, dense center
buffers, and the intermediate label, change-count and distance outputs.

Tanimoto uses the intersection and the two popcounts directly. Cosine needs
the existing FP16-rounded center value and its squared norm, including empty
rows. Even a small score change can change a seeded selection and every
subsequent round. Once Lloyd iterations produce general dense centers, the
binary shortcut no longer applies.

Sources — [kmeans.cu L44–106](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans.cu#L44-L106),
[kmeans.cu L710–814](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans.cu#L710-L814),
[kmeans_kernels.cuh L18–61](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans_kernels.cuh#L18-L61),
[kmeans_mma.cu L148–257](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans_mma.cu#L148-L257).

### G21. Select K-means++ winners without a full sort

**Confidence** High · **Improvement** Large · **Implementation** Medium (CL-3)

Each round sorts all sampling keys and row IDs with a descending radix sort,
copies a short prefix of IDs, and discards the rest. For 2–65 clusters each
round selects exactly one row. A 65-cluster initialization performs 64 full
sorts for 64 individual winners.

An argmax reduction suffices for one winner. For small batches, retain the
best k candidates per block and merge those lists. Key generation can emit
the block winners directly. Equal keys must retain the original ascending
row order. Preserve the distinct handling of chosen rows, zero weights,
and positive weights as well as the seed, round and row inputs to the random
key. This selection change is independent of the distance kernel in G20.

Sources — [kmeans.cu L648–698](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans.cu#L648-L698),
[kmeans.cu L724–814](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans.cu#L724-L814).

### G35. Retain sparse Butina neighbor lists

**Confidence** Medium · **Improvement** Large · **Implementation** Large (CL-1)

The initial 64×64 tile kernel already computes packed neighbor masks.
It reduces them to counts and discards them. Cluster extraction later
compares the centroid to active rows, and count updates compare surviving
rows with newly removed members.

When qualifying edges are sparse, retain them in a bounded edge buffer and
build adjacency lists. Extract active neighbors from the centroid's list,
then visit each removed vertex's list to decrement counts of surviving
neighbors. Preserve the original row IDs, self-count convention, tie breaking
and exactly one decrement per removed-to-surviving edge.

For one million rows with an average of 20 stored neighbors, 32-bit indices
and offsets require about 84 MB in compressed sparse row form. A dense bit
matrix would occupy 125 GB. The current fused path already avoids that dense
allocation. The sparse representation spends additional memory to eliminate
repeated comparisons. An overflow fallback can retain the existing algorithm
for dense graphs. Initial pair scoring, centroid selection and sparse
construction costs remain.

Sources — [fused_butina.cu L137–252](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fused_butina.cu#L137-L252),
[fused_butina.cu L273–315](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fused_butina.cu#L273-L315),
[fused_butina.cu L343–389](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fused_butina.cu#L343-L389).

### G36. Reuse Butina tile rows across column groups

**Confidence** Medium · **Improvement** Medium · **Implementation** Small

The 64×64 initial count kernel iterates over two 32-column groups outside
the loop over fingerprint words. Each group stages the same 64 rows again.
For a full off-diagonal tile this requests 192 fingerprint-equivalent loads,
including the columns. Staging all 64 columns for each word chunk and
reusing the 64 rows reduces that to 128.

This trades one third of the logical input loads for eight additional
intersection accumulators per lane and more shared storage for column
words. The original second pass may hit cache. Register pressure and
occupancy can offset the savings.

Source — [fused_butina.cu L137–219](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fused_butina.cu#L137-L219).

### G37. Normalize AAP transport in the linear domain

**Confidence** Medium · **Improvement** Large · **Implementation** Medium

At the default eight Sinkhorn iterations, each cell participates in 16
log-sum-exp normalizations, one per row and column pass. Each pass performs
a maximum reduction, an exponential per cell, a sum reduction and a
logarithm per line. The final matched score exponentiates real cells again.

The affinity $S$ lies in $[0,1]$. Initializing
$K_{ij}=\exp((S_{ij}-1)/T)$ at the default $T=0.104$ gives entries between
approximately $6.7\times10^{-5}$ and 1. The common scale factor cancels
in the first row normalization. Compute the exponential once per cell and
use sums and reciprocal scaling for subsequent row and column passes.
Padded cells have zero affinity and still contribute positive transport mass.

Small temperatures can underflow in the linear domain. A restricted range
of temperatures and iteration counts can use this representation while
retaining the log-domain path elsewhere. Rounding can affect decisions near
a picker threshold. The exact-match descriptor shortcut remains separate.

Sources — [aap.h L24–31](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.h#L24-L31),
[aap.cu L145–153](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L145-L153),
[aap.cu L449–469](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L449-L469),
[aap.cu L477–548](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L477-L548),
[aap.cu L569–580](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L569-L580).

### G38. Compress identical AAP transport rows and columns

**Confidence** Medium · **Improvement** Large · **Implementation** Medium

The square transport plan pads the shorter molecule with identical dummy
rows or columns. Equal rows remain equal after row scaling and after
column scaling. The same holds for equal columns. One representative
with a multiplicity can therefore replace each identical group.

For 16 atoms against 64, representing 48 dummy rows once reduces the
transport plan from 4,096 cells to 1,088. Weight each row sum by column
multiplicities and each column sum by row multiplicities. In the log-domain
implementation the multiplicity weights apply to the exponentiated terms
in each sum. Keep the original atom counts in the final normalization.

The same construction applies to equal atom descriptors within a molecule.
The matched affinity sum then uses both multiplicities and excludes dummy
contributions. Grouping costs and changed summation order are the tradeoffs.
This compression works with either normalization scheme in G37.

Sources — [aap.cu L314–342](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L314-L342),
[aap.cu L449–469](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L449-L469),
[aap.cu L482–548](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L482-L548).

### G40. Simplify CPU enumeration of AAP paths

**Confidence** High · **Improvement** Large · **Implementation** Medium (CL-8)

Each rooted path extension retrieves atom and bond objects, computes the
directed token and increments a `std::map` entry. The same directed edges
are visited from multiple roots and prefixes. The GPU AAP API limits inputs
to 64 atoms and defaults to 2,048 histogram bins and a path depth of seven.

Precompute a compact adjacency list with the neighbor index and directed
token, then pass a 64-bit visited mask down the recursion. A reusable
per-worker histogram of 32-bit counts occupies 8 KiB at the default size.
Record bins on their first increment, sort only the touched IDs and clear
those counters after emitting a root's descriptor. This retains ascending
bin order for the GPU merge and preserves repeated paths, collisions,
path counts and the existing hash recurrence. Storage scales with the
configured histogram size.

Sources — [aap.h L24–31](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.h#L24-L31),
[aap.cu L85–144](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L85-L144),
[aap.cu L182–208](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L182-L208),
[aap.cu L224–255](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L224-L255),
[aap.cu L489–519](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L489-L519).

### CL-2. Maintain active neighbor counts in matrix Butina

**Confidence** High · **Improvement** Large · **Implementation** Medium

Each large-cluster iteration scans the full width of every active row. At 40,000
active rows the byte matrix holds 1.6 GB. Compute counts once, retain removed
IDs and decrement survivor counts using the affected columns. Bit-packed rows
and active masks offer another way to cut traffic. Preserve self-counts, row
orientation, centroid ties and the switch to pruning.

Sources — [butina.cu L56–80](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/butina.cu#L56-L80),
[butina.cu L729–749](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/butina.cu#L729-L749),
[butina.cu L892–919](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/butina.cu#L892-L919).

### CL-3. Skip dead center tiles in the general K-means assignment kernel

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

A partially populated 256-center tile still stages and multiplies padded
columns. Predicate whole unused fragments and warp work uniformly while
retaining synchronization, score and tie behavior. This also applies after
seeding, where G20's binary-center shortcut no longer applies.

Sources — [kmeans_mma.cu L148–170](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans_mma.cu#L148-L170),
[kmeans_mma.cu L229–266](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans_mma.cu#L229-L266).

### CL-4. Update K-means sums for changed labels only

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Persistent integer sums permit exact subtraction from the old cluster and
addition to the new one. Retain the labels used for each update, and separate
Tanimoto sums from centers. Preserve fixed-point cosine increments,
empty-cluster reseeding and size accounting. The extra memory and two updates
per moved row favor low turnover late in fitting.

Sources — [kmeans.cu L118–158](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans.cu#L118-L158),
[kmeans.cu L516–535](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans.cu#L516-L535),
[kmeans.cu L928–942](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/kmeans.cu#L928-L942).

### CL-5. Skip earlier leaders in DISE nearest assignment

**Confidence** High · **Improvement** Medium · **Implementation** Medium

The first excluding leader has distance within the cutoff. All earlier accepted
leaders failed it and cannot win the nearest comparison under the same distance
rule. Start at the recorded ordinal, including that leader for ties. This avoids
whole AAP solves. Tiled fingerprint kernels need uniform participation in shared
loads and barriers even when candidates have different starting ordinals.

Sources — [diversity_picker_algorithms.cuh L114–131](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/diversity_picker_algorithms.cuh#L114-L131),
[diversity_picker_algorithms.cuh L338–352](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/diversity_picker_algorithms.cuh#L338-L352),
[diversity_pickers.cu L110–125](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/diversity_pickers.cu#L110-L125),
[diversity_pickers.cu L273–300](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/diversity_pickers.cu#L273-L300),
[aap.cu L567–582](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/aap.cu#L567-L582).

### CL-6. Fold two bookkeeping nodes into Butina centroid selection

**Confidence** Medium · **Improvement** Small · **Implementation** Small

Record the completed centroid before overwriting its index. Save the member
count for the next iteration at the end of selection, initializing the first
start separately. Preserve the no-cluster and singleton cases. This removes two
single-thread graph nodes per iteration.

Sources — [fused_butina.cu L319–338](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fused_butina.cu#L319-L338),
[fused_butina.cu L393–409](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fused_butina.cu#L393-L409),
[fused_butina.cu L537–574](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/fused_butina.cu#L537-L574).

### CL-7. Compact pruned Butina lists with ballots

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Neighbor pruning sorts binary validity keys every round. Skip unchanged lists
and use ballot ranks plus prefix counts to pack remaining neighbors in order.
Preserve the sentinel suffix and exact counts for partially filled lists.

Sources — [butina.cu L653–726](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/butina.cu#L653-L726),
[butina.cu L774–782](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/butina.cu#L774-L782).

### CL-9. Reduce launches in fixed-order Butina

**Confidence** Low · **Improvement** Small · **Implementation** Medium

Fixed-order assignment uses multiple kernels per cluster. A single cooperative
block can amortize bookkeeping for small workloads if it preserves the
dependency between successive clusters. Large rows may need the existing grid.

Source — [butina.cu L830–851](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/butina.cu#L830-L851).

### CL-10. Bulk-convert large RDKit-style outputs

**Confidence** Medium · **Improvement** Small · **Implementation** Small

Move per-element filtering and boxing into array operations and bulk list
conversion where results are already host-resident. Keep centroid placement,
tuple types and ordering. Conversion setup may dominate small clusters.

Sources — [clustering.py L89–93](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/clustering.py#L89-L93),
[pickers.py L39–46](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/pickers.py#L39-L46),
[clustering.cpp L54–63](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/clustering.cpp#L54-L63).

## Conformer comparisons and descriptors

### G4a. Distribute large TFD matrices across blocks

**Confidence** High · **Improvement** Large · **Implementation** Medium (D3-4)

The matrix kernel launches one 256-thread block for each molecule and loops
over all conformer pairs within that block. The single-molecule Python API
calls this same batched path. With 1,000 conformers, one block handles 499,500
pairs, averaging about 1,951 pairs per thread.

Assign multiple blocks to large molecules, each covering a contiguous range
of pair indices. The system already constructs and uploads the per-molecule
pair offsets in `tfdWorkStarts`. Keeping a block within one molecule preserves
uniform torsion types across its threads. Retain the existing lower-triangular
output order and zero output for molecules without torsions.

Sources — [tfd_kernels.h L28](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_kernels.h#L28),
[tfd_kernels.cu L93–170](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_kernels.cu#L93-L170), [tfd_kernels.cu L203–226](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_kernels.cu#L203-L226),
[tfd_common.cpp L832–846](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L832-L846), [tfd_transfer.cu L56–59](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_transfer.cu#L56-L59),
[tfd.py L151–184](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/tfd.py#L151-L184).

### G4b. Precompute TFD ring averages and weight sums

**Confidence** High · **Improvement** Medium · **Implementation** Medium (D3-4)

The ring path also computes the same mean absolute angular deviation for
each conformer every time it participates in a pair. For C conformers, that
is C(C−1) ring averages per ring instead of C. Store one average per conformer
and ring, and compute the sum of torsion weights once per molecule. Preserve
the zero-quartet and near-zero-weight cases and the accumulation precision.
Extra preparation and storage may outweigh the savings for small C.

Sources — [tfd_kernels.h L28](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_kernels.h#L28),
[tfd_kernels.cu L93–170](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_kernels.cu#L93-L170), [tfd_kernels.cu L203–226](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_kernels.cu#L203-L226),
[tfd_common.cpp L832–846](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L832-L846), [tfd_transfer.cu L56–59](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_transfer.cu#L56-L59),
[tfd.py L151–184](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/tfd.py#L151-L184).

### G26. Cache conformer centroids and norms for RMSD

**Confidence** High · **Improvement** Medium · **Implementation** Medium (ETK-9, D3-1)

The improvement is medium. Caching removes one of the two coordinate passes per
pair. The reductions, barriers and one block per pair remain; D3-1 covers those.

Every optimally aligned pair computes both centroids, reads both sets of
coordinates again, subtracts the centers and accumulates squared norms and
cross-covariance. For 100 conformers, the 4,950 pairs require 9,900 centroid
and 9,900 norm calculations. Only 100 of each are distinct.

Store centered coordinates and squared norms once per conformer. Each pair
then needs one coordinate traversal for its cross-covariance and the final
rigid-alignment calculation. This applies to independent pairwise alignment.
Prealigned inputs and coordinates aligned to the first conformer already
use the direct distance path.

Greedy pruning has a second reuse opportunity. When symmetry maps permute
the same selected atom set, the centroid and norm are invariant under every
map. Cache them per conformer and atom set while preserving the greedy
candidate order. Differences in summation order matter near the pruning
threshold. Preprocessing and extra storage have less value for few pairs.

Sources — [conformer_rmsd.cu L107–224](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L107-L224),
[conformer_rmsd.cu L425–451](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L425-L451),
[conformer_rmsd.cu L508–583](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L508-L583),
[conformer_rmsd.cu L603–720](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L603-L720),
[device_conformer_pruning.cpp L83–98](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer/device_conformer_pruning.cpp#L83-L98).

### G39. Share DCLV occlusion dot products across surfaces

**Confidence** Medium · **Improvement** Medium · **Implementation** Small

DCLV tests 320 directions per atom. When both surfaces are requested, the
inner neighbor loop can perform two separate squared-distance tests per
direction. For neighbor displacement $d$, direction $u$, positive source
radius $R$ and neighbor reach $r$, coverage is equivalent to

$$
\lVert d-Ru\rVert^2 < r^2
\quad\Longleftrightarrow\quad
d\cdot u > \frac{\lVert d\rVert^2-r^2}{2R}+\frac{R}{2}\lVert u\rVert^2.
$$

Cache the first term on the right for each neighbor and surface, and
calculate the second once per direction and surface. The left side is one
dot product shared by the probe-expanded and bare spheres. Keeping the
squared direction norm accounts for the stored float directions' departure
from unit length. A strict comparison and a fallback near the boundary may
be needed to preserve exposed-dot counts under rounding. The added neighbor
storage and early exits affect the benefit.

Sources — [descriptors3d_dclv.cuh L79–95](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/descriptors3d_dclv.cuh#L79-L95),
[descriptors3d_dclv.cuh L427–435](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/descriptors3d_dclv.cuh#L427-L435),
[descriptors3d_dclv.cuh L460–545](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/descriptors3d_dclv.cuh#L460-L545).

### G43. Write TFD coordinates directly into the final buffer

**Confidence** High · **Improvement** Small · **Implementation** Small (D3-7)

Parallel extraction converts every conformer into a per-molecule float
vector. The merge allocates the final positions array and copies each
temporary vector into its assigned range. Coordinate counts are already
known from the number of atoms and conformers before torsion extraction.

Compute coordinate offsets upfront and write directly into disjoint ranges
of the final array during parallel extraction. This removes the temporary
allocations, one full coordinate copy and the peak storage of the duplicate
coordinates. Torsion and quartet counts can still use the two-pass merge.
The saving scales with the total number of conformer coordinates.

Sources — [tfd_common.cpp L641–671](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L641-L671),
[tfd_common.cpp L712–737](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L712-L737),
[tfd_common.cpp L750–812](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L750-L812).

### D3-1. Map small RMSD pairs to one warp

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

At 32 atoms, three of four warps have no atom contributions but still
participate in pair reductions. Assign multiple independent warp-sized pairs per
block or specialize by atom count. A global 32-thread constant also affects
alignment to the first conformer and can limit resident warps. Preserve
reduction accuracy and the cooperative path for larger molecules. G26 handles
repeated moments.

Sources — [conformer_rmsd.cu L78–88](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L78-L88),
[conformer_rmsd.cu L110–155](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L110-L155),
[conformer_rmsd.cu L412–451](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L412-L451),
[conformer_rmsd.cu L508–529](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L508-L529).

### D3-2. Increment row and column indices during EEM factorization

**Confidence** Medium · **Improvement** Medium · **Implementation** Small

Each trailing matrix element pays runtime quotient and remainder operations to
locate its row. Compute initial coordinates and stride increments once per
pivot, with a carry when crossing the row boundary. Preserve the augmented
column and final partial row. Instruction savings depend on compilation.

Sources — [descriptors3d_eem.cuh L113–128](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/descriptors3d_eem.cuh#L113-L128),
[descriptors3d_eem.cuh L317–325](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/descriptors3d_eem.cuh#L317-L325).

### D3-3. Avoid copying every conformer for EEM typing

**Confidence** Medium · **Improvement** Small · **Implementation** Small

Kekulization uses a mutable copy to derive topology-dependent parameters. A
topology-only copy can avoid coordinate duplication if it retains all required
aromaticity, bond, property and ring information and preserves failure behavior.

Source — [descriptors3d_mol.cpp L90–115](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/descriptors3d_mol.cpp#L90-L115).

### D3-5. Compute uncached TFD bond distances with graph traversal

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Weighted TFD requests a full topological distance matrix. On large sparse
graphs, a BFS from each atom can produce the required unweighted distances in
local storage. Preserve unreachable values, central-bond selection and ties.
Repeated calls benefiting from an existing RDKit cache may lose.

Source — [tfd_common.cpp L447–502](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L447-L502).

### D3-6. Consolidate batched RMSD output allocation

**Confidence** Medium · **Improvement** Medium · **Implementation** Medium

Per-molecule allocations and wrapper construction can dominate many small
outputs. A flat backing allocation at pair offsets can serve ordered
per-molecule views with shared ownership. Preserve zero-length entries,
per-result stream readiness and square-output conventions.

Sources — [conformer_rmsd_mol.cpp L133–164](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd_mol.cpp#L133-L164),
[conformerRmsd.cpp L65–78](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/conformerRmsd.cpp#L65-L78),
[conformerRmsd.py L237–247](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/conformerRmsd.py#L237-L247).

## Potential correctness issues

These are source-level concerns, separate from the performance ratings.
Local fixes named here describe work outside the reviewed snapshot.

### Cross-checks from the second review

- **FIRE active IDs.** Compaction can replace the active prefix while launch
  dimensions still use the old count. For example, selecting 0, 2 and 3 from
  four IDs can leave a second 3 in the tail. Two blocks may update the same
  system. The stuck check also consumes the old count. See MIN-6 and local
  fix bd0c1bc3.
- **BFGS line search.** The per-molecule implementation accepts a trial below
  the minimum step while the batched implementation restores the old point.
  See [per-molecule acceptance](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize_permol_kernels.cu#L162-L173)
  and [batched restore](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L379-L399). Local fix
  3f2b1e28 addresses this difference.
- **Bounds and sizes.** The [BFGS Hessian offsets](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_minimize.cu#L559-L567),
  [substructure buffer sizing](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/substruct_search.cu#L725-L757)
  and [Python CSR counters](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/substructure.cpp#L175-L201) can exceed
  32 bits. Local work 8d0b021d and d6064c53 concerns the first two.
  [Device vector bounds](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/utils/device_vector.h#L120-L179) also subtract
  an unsigned offset before checking whether the offset exceeds the size.
- **Boolean query width.** The [tree builder](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/substruct/molecules.cpp#L762-L778)
  allows 256 scratch slots but stores the instruction count in eight bits.
  Exactly 256 can be interpreted as an empty tree. Local fix c92b59b0 covers
  the limit.
- **MMFF identity and geometry.** The [shared properties](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L60-L83)
  are protected by input slot, so repeated pointers merit separate ownership
  checks. [Cached contributions](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/mmff_minimize.cpp#L241-L272)
  use confId −1. If the cutoff depends on geometry, pairs near it could differ
  across conformers. G28 preserves only the existing sharing scope.
- **Other potential defects.** The [automatic worker selection](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/minimizer/bfgs_common.cpp#L55-L57)
  computes a four-batch default that the next condition bypasses for −1.
  The intended automatic policy is unclear. The [TFD generator](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L85-L112)
  has no visible owner at the call site. A leak depends on the factory's
  ownership contract. [MCS timeout checks](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/mcs/fmcs_cuda/fmcs_kernel.cuh#L171-L185)
  at round boundaries can allow a long search to exceed its nominal deadline.

### B1. Morgan reads an uninitialized neighborhood for initially dead lanes

Initialization clears `atomNeighborhoodsArray` but leaves
`roundAtomNeighborhoodsArray` uninitialized. In the first radius, a dead
lane constructs its sort tuple from the latter array. Isolated atoms are
valid entries with no bonds and can take this path. The uninitialized
neighborhood is the primary sort key, before the sentinel invariant.
Padding may later be replaced with a filler, but a valid isolated atom is
inside the sort range. A defined key for initially dead entries is necessary
for reliable ordering and duplicate detection.

The read is not expected to change a fingerprint. A dead entry carries the
sentinel invariant, so it sorts behind any live entry with an equal
neighborhood, and a live lane compares only against earlier sorted positions.
A dead lane emits nothing and its key is read nowhere else. Clearing the array
remains the right fix.

Sources — [morgan_fingerprint_kernels.cu L228–278](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L228-L278),
[morgan_fingerprint_kernels.cu L318–365](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/morgan_fingerprint_kernels.cu#L318-L365),
[flat_bit_vect.h L53–59](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/data_structures/flat_bit_vect.h#L53-L59).

### B2. ETKDG finish counting uses a full-warp reduction in a partial warp

Only lanes with `idx < numTerms` call the full-warp reduction and
`__syncwarp()`. A batch such as 33 systems leaves just one participating
lane in the last warp. The kernel also declares one temporary-storage
object for the entire 256-thread block. Whether sharing that object matters
depends on the CUB implementation.

All lanes can participate with zero contributions from invalid indices,
with separate temporary storage per warp if required. The potentially
affected value is the aggregate count. The main embedding path calls
`driver.run(1)` and records individual completion entries separately, so
this observation alone does not establish incorrect returned conformers.

Sources — [etkdg_kernels.cu L36–63](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_kernels.cu#L36-L63), [etkdg_kernels.cu L75–77](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_kernels.cu#L75-L77),
[etkdg_impl.cpp L147–155](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg_impl.cpp#L147-L155), [etkdg.cpp L526–531](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L526-L531).

### B3. ETKDG failure reporting collapses conformer slots

The optional C++ failure structure is sized per stage and conformer.
The merge always writes to `molIds[batchIdx] * confsPerMolecule`. Every
attempt for the same molecule goes into its first slot. The molecule index
also refers to sorted order. For three requested conformers, the next two
slots never receive that molecule's failures.

The intended attribution of failed attempts to individual requested
conformers needs a defined rule, especially with speculative attempts.
The Python embedding wrappers pass a null failure pointer.

Sources — [etkdg.cpp L537–557](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/etkdg.cpp#L537-L557), [embedMolecules.cpp L76–82](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/embedMolecules.cpp#L76-L82),
[embedMolecules.cpp L120–126](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/nvmolkit/embedMolecules.cpp#L120-L126).

### B4. Triangular pair arithmetic can overflow before division

Expressions such as `n * (n - 1) / 2` can overflow a signed 32-bit product
while the final pair count still fits. At n = 46,342, the intermediate
product is 2,147,534,622 and the pair count is 1,073,767,311.

RMSD checks the pair count in 64-bit host arithmetic but computes
`ci * (ci - 1)` in 32-bit kernel arithmetic for both single and batched
calls. The first unsafe row index is 46,342, which is reachable with 46,343
conformers. TFD has 32-bit products in host sizing and device pair decoding,
as well as a 32-bit cumulative output offset. Widening before multiplication
and checking totals before narrowing would cover both failure modes.

Sources — [conformer_rmsd.cu L513–523](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L513-L523), [conformer_rmsd.cu L570–577](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L570-L577),
[conformer_rmsd.cu L811–819](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/conformer_rmsd.cu#L811-L819), [tfd_common.cpp L757–772](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_common.cpp#L757-L772),
[tfd_gpu.cpp L109–118](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_gpu.cpp#L109-L118), [tfd_cpu.cpp L152](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_cpu.cpp#L152),
[tfd_kernels.cu L98–123](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/tfd/tfd_kernels.cu#L98-L123).

### B5. GPU triangle smoothing accesses a shared failure flag without synchronization

Within a single kernel launch, threads handling different matrix elements
read the same molecule's `needSmoothing` byte and can write it concurrently
when they detect inconsistent bounds. All failure writers store 2, but
the reads and writes still race. A separate atomic failure indicator with
a stable input mask would separate eligibility from reporting. The ordinary
embedding preparation inspected here calls RDKit's CPU smoother. The impact
on production callers of the GPU helper is unconfirmed.

Sources — [triangle_smooth.cu L28–50](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/triangle_smooth.cu#L28-L50),
[triangle_smooth.cu L118–131](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/triangle_smooth.cu#L118-L131),
[embedder_utils.cpp L354–365](https://github.com/NVIDIA-BioNeMo/nvMolKit/blob/ef273e88a7c0aca45138ac9638aed4847f7b47ad/src/embedder_utils.cpp#L354-L365).
