"""
=============================================================================
PAPER 3: Veras et al. (2022)
"Double Sparse Quantum State Preparation"
Quantum Information Processing, 21, 204
=============================================================================

KEY IDEA:
  For sparse quantum states (few non-zero amplitudes with few 1-bits
  in their binary patterns), the CVO-QRAM algorithm is far cheaper
  than general-purpose methods.

  Given data D = { (xₖ, pₖ) } where xₖ are complex amplitudes and
  pₖ are n-bit binary strings:

  CVO-QRAM cost per amplitude (xₖ, pₖ) with t = ‖pₖ‖₁ (Hamming weight):
    2t  CX gates  (load + unload pattern bits)
    C^t_U gate    → (6t − 4) CNOTs via Barenco decomposition
    Total: 8t − 4  CNOTs per amplitude  (Eq. 7 of paper)

  Best case: "double sparse" states → M ≪ 2^n AND t_max ≪ n
  Classical preprocessing: O(M log M + nM)
=============================================================================
"""

import numpy as np
from math import log2, ceil


# =============================================================================
# SECTION 1: INPUT VALIDATION
# =============================================================================

def validate_sparse_input(amplitudes: list, patterns: list,
                           n: int, tol: float = 1e-8) -> dict:
    """
    Validate sparse state input for CVO-QRAM.

    Input format (Eq. 1 of paper):
        D = { (xₖ, pₖ) : xₖ ∈ ℂ,  Σ|xₖ|² = 1,  pₖ ∈ {0,1}^n }

    Checks:
      1. len(amplitudes) == len(patterns)
      2. Each pₖ is a binary string of length n
      3. All pₖ are distinct (each basis state used at most once)
      4. Σ|xₖ|² = 1  (state is normalised)
      5. M ≤ 2^n  (cannot have more patterns than basis states)

    Args:
        amplitudes : list of complex numbers (xₖ)
        patterns   : list of binary strings (pₖ)
        n          : number of qubits
        tol        : tolerance for norm check

    Returns:
        dict with: is_valid, M, n_qubits, norm_sq, error_msg, warnings
    """
    result = {
        "is_valid": False, "M": len(amplitudes), "n_qubits": n,
        "norm_sq": None,   "error_msg": "",       "warnings": []
    }

    M = len(amplitudes)

    # Check equal lengths
    if len(patterns) != M:
        result["error_msg"] = (
            f"len(amplitudes)={M} ≠ len(patterns)={len(patterns)}"
        )
        return result

    # Check pattern length and binary content
    for i, p in enumerate(patterns):
        if len(p) != n:
            result["error_msg"] = (
                f"Pattern '{p}' has length {len(p)}, expected n={n}."
            )
            return result
        if not all(c in '01' for c in p):
            result["error_msg"] = (
                f"Pattern '{p}' contains non-binary characters."
            )
            return result

    # Check for duplicate patterns
    if len(set(patterns)) != M:
        result["error_msg"] = "Duplicate patterns found. Each basis state must appear at most once."
        return result

    # Check M ≤ 2^n
    if M > 2 ** n:
        result["error_msg"] = (
            f"M={M} > 2^n={2**n}. Cannot have more patterns than basis states."
        )
        return result

    # Check normalisation
    norm_sq = float(sum(abs(x) ** 2 for x in amplitudes))
    result["norm_sq"] = norm_sq
    if abs(norm_sq - 1.0) > tol:
        result["error_msg"] = (
            f"State not normalised: Σ|xₖ|² = {norm_sq:.8f} ≠ 1."
        )
        return result

    # Sparsity warnings
    if M == 2 ** n:
        result["warnings"].append(
            "State is DENSE (M = 2^n). CVO-QRAM is not recommended; "
            "use Möttönen or Plesch-Brukner instead."
        )
    elif M > 0.5 * 2 ** n:
        result["warnings"].append(
            f"State is moderately dense (M/2^n = {M/2**n:.1%}). "
            "CVO-QRAM advantage diminishes above ~50% density."
        )

    result["is_valid"] = True
    return result


def count_classical_bits(n: int, M: int) -> dict:
    """
    Classical resources for CVO-QRAM circuit construction (§4.3 of paper).

    The algorithm runs on a classical computer to build the quantum circuit.
    Resources needed:
      - Sort M patterns by Hamming weight: O(M log M) comparisons
      - For each pattern, add O(n) gates to the circuit: O(nM) operations
      - Each amplitude xₖ stored as 2 × 64-bit floats (real + imaginary)
      - Each pattern pₖ stored as n bits

    Quantum registers used:
      - |u⟩  : 1 auxiliary qubit  (tracks processing term)
      - |m⟩  : n memory qubits    (stores bit patterns)
      Total: n + 1 qubits

    Args:
        n : number of qubits in the memory register
        M : number of non-zero amplitudes

    Returns:
        dict with classical and quantum resource counts
    """
    return {
        "n_qubits_memory":    n,
        "n_qubits_auxiliary": 1,           # |u⟩ register
        "n_qubits_total":     n + 1,       # |u; m⟩
        "bits_per_amplitude": 128,         # 2 × float64
        "bits_per_pattern":   n,           # n-bit string
        "total_classical_bits": M * (128 + n),
        "sort_ops":           M * max(1, int(log2(M + 1))),   # O(M log M)
        "circuit_build_ops":  n * M,                           # O(nM)
        "measurement_bits":   n,           # n bits per shot (|u⟩ discarded)
    }


# =============================================================================
# SECTION 2: HAMMING WEIGHT & PATTERN ORDERING
# =============================================================================

def hamming_weight(pattern: str) -> int:
    """
    Count the number of 1-bits in a binary pattern string.

    In CVO-QRAM, this is the key parameter t = ‖pₖ‖₁ that determines
    the controlled-gate cost for amplitude xₖ.
    Fewer 1s → cheaper to load → sort these first.

    Args:
        pattern : binary string, e.g. '1011'

    Returns:
        t (int) – number of '1' characters
    """
    return pattern.count('1')


def sort_by_hamming(data: list) -> list:
    """
    Sort (amplitude, pattern) pairs in ascending order of Hamming weight.

    CVO-QRAM REQUIRES this ordering: ‖pₖ‖ ≤ ‖p_{k+1}‖  (§4.2 of paper).

    Rationale: The algorithm processes patterns sequentially. Ordering by
    Hamming weight allows the use of fewer control qubits (C^t_U instead
    of C^n_U) in the early, cheaper iterations.

    Classical cost: O(M log M)  (standard sort)

    Args:
        data : list of (complex_amplitude, binary_pattern_str) tuples

    Returns:
        Sorted list ascending by ‖pattern‖₁
    """
    return sorted(data, key=lambda item: hamming_weight(item[1]))


def is_double_sparse(patterns: list, n: int,
                     density_thresh: float = 0.5) -> dict:
    """
    Check whether a dataset qualifies as 'double sparse' (paper §4.3).

    Definition (best case for CVO-QRAM):
      (a) Amplitude-sparse : M ≪ 2^n  (few non-zero amplitudes)
      (b) Pattern-sparse   : t_max ≪ n (few 1-bits per pattern)

    The worst case for CVO-QRAM is ~50% 1s per pattern.

    Args:
        patterns       : list of binary pattern strings
        n              : number of qubits
        density_thresh : fraction threshold for 'sparse' (default 0.5)

    Returns:
        dict with sparsity flags and statistics
    """
    M     = len(patterns)
    weights = [hamming_weight(p) for p in patterns]
    t_max = max(weights) if weights else 0
    t_avg = float(np.mean(weights)) if weights else 0.0

    amp_sparse = M < density_thresh * (2 ** n)
    pat_sparse = t_max < density_thresh * n

    return {
        "is_double_sparse":  amp_sparse and pat_sparse,
        "amplitude_sparse":  amp_sparse,
        "pattern_sparse":    pat_sparse,
        "M":                 M,
        "density_M":         M / (2 ** n),
        "t_max":             t_max,
        "t_avg":             round(t_avg, 2),
        "t_density":         t_max / n if n > 0 else 0,
    }


# =============================================================================
# SECTION 3: CNOT GATE COST FORMULAS
# =============================================================================

def cnot_per_amplitude(t: int) -> int:
    """
    CNOT cost to load one amplitude with Hamming weight t (Eq. 7 of paper).

    Derivation (§4.1):
      - t CX gates: load pattern bits where pₖ[j] = 1  (step 6 in Alg. 2)
      - C^t_U gate: apply amplitude rotation  (step 7 in Alg. 2)
        → C^t_U decomposes into (6t−4) CNOTs  (using Barenco et al. [24])
      - t CX gates: unload pattern bits  (step 9 in Alg. 2, skipped for last)
      Total per amplitude: t + (6t−4) + t = 8t − 4

    Special cases:
      t = 0 → apply U directly (no controls), cost = 0
      Last amplitude → skip the unload step, subtract t_max

    Args:
        t : Hamming weight of the binary pattern

    Returns:
        CNOT count for this amplitude (before t_max correction)
    """
    if t == 0:
        return 0    # U applied directly to |u⟩, no controlled ops
    return 8 * t - 4


def cvo_qram_total_cnot(data: list) -> dict:
    """
    Compute total CVO-QRAM CNOT count for a full dataset.

    Total CNOT count (§4.3):
        N_CNOT = Σₖ (8·tₖ − 4)  − t_max

    The −t_max correction: the last iteration skips its unload CX step
    because the auxiliary qubit |u⟩ will no longer branch after that point.

    Args:
        data : list of (complex_amplitude, binary_pattern_str) tuples

    Returns:
        dict with: total_cnot, per_amplitude_costs, t_max, t_values
    """
    patterns = [p for _, p in data]
    weights  = [hamming_weight(p) for p in patterns]
    t_max    = max(weights) if weights else 0

    costs = [cnot_per_amplitude(t) for t in weights]
    raw_total = sum(costs)
    # Subtract t_max for skipped last-iteration unload
    total = max(raw_total - t_max, 0)

    return {
        "total_cnot":        total,
        "per_amplitude":     list(zip(patterns, weights, costs)),
        "t_max":             t_max,
        "t_max_correction":  -t_max,
        "raw_total":         raw_total,
    }


def cv_qram_total_cnot(n: int, M: int) -> int:
    """
    Baseline CV-QRAM CNOT count for comparison (Table 1 of paper).

    CV-QRAM always uses C^n_U regardless of Hamming weight,
    so every amplitude costs:
        C^n_U → (6n−4) CNOTs
        + 2n  CX gates (load + unload all n pattern bits)
        Total ≈ 8n − 4  per amplitude
    Table 1 formula: 2^n(8n − 2)  for dense states; scaled for M patterns.

    Args:
        n : number of qubits
        M : number of patterns

    Returns:
        Approximate CNOT count for CV-QRAM
    """
    cost_per_amp = 8 * n - 4   # C^n_U + 2n CX gates
    return M * cost_per_amp


def savings_over_baseline(cvo_total: int, cv_total: int) -> dict:
    """
    Compute absolute and relative CNOT savings of CVO-QRAM over CV-QRAM.

    Args:
        cvo_total : CVO-QRAM total CNOT count
        cv_total  : CV-QRAM  total CNOT count

    Returns:
        dict with absolute_savings, relative_savings, speedup_factor
    """
    saved = cv_total - cvo_total
    rel   = saved / cv_total if cv_total > 0 else 0.0
    return {
        "absolute_savings": saved,
        "relative_savings": f"{rel*100:.1f}%",
        "speedup_factor":   round(cv_total / max(cvo_total, 1), 2),
    }


# =============================================================================
# SECTION 4: ALGORITHM SIMULATION (Alg. 2 in paper)
# =============================================================================

def simulate_cvo_qram(data: list, n: int) -> list:
    """
    Simulate the CVO-QRAM gate sequence (Algorithm 2 in paper).

    Returns the sequence of gate operations that a quantum computer would
    execute, without actually running them (classical simulation of circuit
    structure only).

    Algorithm steps (§4.2):
      Init: |u⟩ = |1⟩,  |m⟩ = |0⟩^n
      For each (xₖ, pₖ) in order of ascending ‖pₖ‖:
        1. Apply CX(u, m[j]) for each j where pₖ[j] = 1  → loads pattern
        2. Apply C^t_U with controls on active m bits, target |u⟩  → loads amplitude
        3. Apply CX(u, m[j]) again for each j  → unloads pattern
           (Step 3 is SKIPPED for the last amplitude)

    Args:
        data : list of (complex_amplitude, binary_pattern_str)
        n    : number of qubits

    Returns:
        List of gate dicts: {'gate', 'control', 'target', 'amplitude'}
    """
    # Sort by Hamming weight (required by algorithm)
    sorted_data = sort_by_hamming(data)
    M = len(sorted_data)
    gates = []

    for k, (xk, pk) in enumerate(sorted_data):
        t  = hamming_weight(pk)
        # Positions where pattern bit = 1
        active_bits = [j for j, b in enumerate(pk) if b == '1']

        # Step 6 (Alg. 2): Load pattern → CX(u, m[j]) for each j in active_bits
        for j in active_bits:
            gates.append({
                "step": "load_pattern",
                "gate": "CX",
                "control": "u",
                "target": f"m[{j}]",
                "pattern_idx": k
            })

        # Step 7: Apply C^t_U to load amplitude xk
        if t == 0:
            gates.append({
                "step": "load_amplitude",
                "gate": "U",
                "control": None,
                "target": "u",
                "amplitude": xk,
                "t_controls": 0,
                "cnot_cost": 0
            })
        else:
            gates.append({
                "step": "load_amplitude",
                "gate": f"C^{t}_U",
                "control": [f"m[{j}]" for j in active_bits],
                "target": "u",
                "amplitude": xk,
                "t_controls": t,
                "cnot_cost": 6 * t - 4
            })

        # Step 9: Unload pattern → skip for LAST amplitude
        if k < M - 1:
            for j in active_bits:
                gates.append({
                    "step": "unload_pattern",
                    "gate": "CX",
                    "control": "u",
                    "target": f"m[{j}]",
                    "pattern_idx": k
                })

    return gates


# =============================================================================
# SECTION 5: OUTPUT REPORT
# =============================================================================

def run_paper3(amplitudes: list, patterns: list, n: int):
    """
    Full CVO-QRAM verification pipeline.

    Validates input → computes resources → analyses sparsity
    → computes CNOT costs → simulates gate sequence → prints report.

    Args:
        amplitudes : list of complex numbers (xₖ)
        patterns   : list of binary strings  (pₖ, length n each)
        n          : number of qubits
    """
    sep = "=" * 64
    print(sep)
    print("  PAPER 3: Veras et al. (2022)")
    print("  CVO-QRAM — Double Sparse Quantum State Preparation")
    print(sep)

    # ── Step 1: Validate ──────────────────────────────────────────────────
    print("\n── STEP 1: Input Validation ──────────────────────────────────")
    info = validate_sparse_input(amplitudes, patterns, n)
    if not info["is_valid"]:
        print(f"  ✗ INVALID: {info['error_msg']}"); return
    M = info["M"]
    print(f"  ✓ Valid sparse quantum state")
    print(f"  Number of qubits n    : {n}")
    print(f"  Hilbert space 2^n     : {2**n}")
    print(f"  Non-zero amplitudes M : {M}  (density = {M/2**n*100:.2f}%)")
    print(f"  Σ|xₖ|²               : {info['norm_sq']:.10f}")
    for w in info["warnings"]:
        print(f"  ⚠ WARNING: {w}")

    # ── Step 2: Classical resources ───────────────────────────────────────
    print("\n── STEP 2: Classical and Quantum Resources ───────────────────")
    cl = count_classical_bits(n, M)
    print(f"  Quantum register |u⟩  : {cl['n_qubits_auxiliary']} auxiliary qubit")
    print(f"  Quantum register |m⟩  : {cl['n_qubits_memory']} memory qubits")
    print(f"  Total qubits used     : {cl['n_qubits_total']}")
    print(f"  Classical memory      : {cl['total_classical_bits']} bits"
          f"  = {cl['total_classical_bits']//8} bytes")
    print(f"  Sort step cost        : ~{cl['sort_ops']:,} ops  [O(M log M)]")
    print(f"  Circuit build cost    : ~{cl['circuit_build_ops']:,} ops  [O(nM)]")
    print(f"  Total classical cost  : ~{cl['sort_ops']+cl['circuit_build_ops']:,} ops  [O(M log M + nM)]")
    print(f"  Measurement bits/shot : {cl['measurement_bits']} (n bits; |u⟩ discarded)")

    # ── Step 3: Sparsity analysis ─────────────────────────────────────────
    print("\n── STEP 3: Sparsity Analysis ─────────────────────────────────")
    sp = is_double_sparse(patterns, n)
    print(f"  Amplitude sparse?     : {'✓ YES' if sp['amplitude_sparse'] else '✗ NO'}"
          f"  (M/2^n = {sp['density_M']:.3f})")
    print(f"  Pattern sparse?       : {'✓ YES' if sp['pattern_sparse'] else '✗ NO'}"
          f"  (t_max/n = {sp['t_density']:.2f})")
    print(f"  DOUBLE SPARSE?        : {'✓ YES — optimal for CVO-QRAM' if sp['is_double_sparse'] else '✗ NO — CVO-QRAM less effective'}")
    print(f"  t_max = {sp['t_max']},  t_avg = {sp['t_avg']}")

    # ── Step 4: Hamming weights and sort order ────────────────────────────
    print("\n── STEP 4: Pattern Ordering (ascending Hamming weight) ───────")
    data = list(zip(amplitudes, patterns))
    sorted_data = sort_by_hamming(data)
    for i, (xk, pk) in enumerate(sorted_data):
        t  = hamming_weight(pk)
        cost = cnot_per_amplitude(t)
        print(f"  [{i+1}] pattern='{pk}'  t={t}  |x|={abs(xk):.4f}"
              f"  → {cost} CNOTs")

    # ── Step 5: CNOT cost computation ─────────────────────────────────────
    print("\n── STEP 5: CNOT Gate Count (Eq. 7) ──────────────────────────")
    cost_info = cvo_qram_total_cnot(sorted_data)
    cv_total  = cv_qram_cnot_count = cv_qram_total_cnot(n, M)
    savings   = savings_over_baseline(cost_info["total_cnot"], cv_total)

    print(f"  Per-amplitude costs (8t-4 each):")
    raw_sum = 0
    for pk, t, cost in cost_info["per_amplitude"]:
        raw_sum += cost
        print(f"    '{pk}'  t={t}  →  8×{t}-4 = {cost} CNOTs")
    print(f"  Raw sum                 : {raw_sum}")
    print(f"  t_max correction        : {cost_info['t_max_correction']}  (last unload skipped)")
    print(f"  ─────────────────────────────────────────────────────────")
    print(f"  CVO-QRAM total CNOTs    : {cost_info['total_cnot']}")
    print(f"  CV-QRAM baseline        : {cv_total}")
    print(f"  Absolute savings        : {savings['absolute_savings']} CNOTs")
    print(f"  Relative savings        : {savings['relative_savings']}")
    print(f"  Speedup factor          : {savings['speedup_factor']}×")

    # ── Step 6: Gate sequence ──────────────────────────────────────────────
    print("\n── STEP 6: Gate Sequence Simulation (Algorithm 2) ────────────")
    gates = simulate_cvo_qram(data, n)
    print(f"  Total gate operations : {len(gates)}")
    print(f"  Gate-by-gate sequence:")
    for i, g in enumerate(gates):
        if g["gate"] == "CX":
            print(f"    [{i+1:2d}] CX   ctrl={g['control']}  "
                  f"tgt={g['target']}  [{g['step']}]")
        elif g["gate"] == "U":
            print(f"    [{i+1:2d}] U    tgt={g['target']}  "
                  f"|x|={abs(g['amplitude']):.4f}  cost=0 CNOTs")
        else:
            ctrl_str = ", ".join(g["control"])
            print(f"    [{i+1:2d}] {g['gate']:8s}  ctrl=[{ctrl_str}]  "
                  f"tgt={g['target']}  |x|={abs(g['amplitude']):.4f}"
                  f"  cost={g['cnot_cost']} CNOTs")

    print(f"\n{sep}\n")


# =============================================================================
# AUTOMATED TESTS
# =============================================================================

def test_paper3():
    """Run unit tests for all Paper 3 (CVO-QRAM) functions."""
    PASS, FAIL = "✓ PASS", "✗ FAIL"
    results = []

    def check(label, cond):
        s = PASS if cond else FAIL
        results.append((label, s))
        print(f"  {s}  {label}")

    print("\n" + "=" * 64)
    print("  TESTS — Paper 3: Veras et al. (2022) CVO-QRAM")
    print("=" * 64)

    # Input validation
    print("\n[A] Input Validation")
    # Valid: √0.3|000⟩ + √0.7i|110⟩  (paper's worked example)
    amps  = [np.sqrt(0.3), 1j * np.sqrt(0.7)]
    pats  = ['000', '110']
    v = validate_sparse_input(amps, pats, n=3)
    check("Paper example: valid input", v["is_valid"])
    check("M == 2", v["M"] == 2)
    check("norm ≈ 1.0", abs(v["norm_sq"] - 1.0) < 1e-8)

    # Invalid: unnormalised
    bad_a = [0.5, 0.5]
    check("Unnormalised (Σ|xₖ|²=0.5) → invalid",
          not validate_sparse_input(bad_a, ['0', '1'], n=1)["is_valid"])

    # Invalid: wrong pattern length
    check("Pattern length mismatch → invalid",
          not validate_sparse_input([1.0], ['0101'], n=3)["is_valid"])

    # Invalid: duplicate pattern
    check("Duplicate pattern → invalid",
          not validate_sparse_input([0.5, 0.5+0j], ['01', '01'],
                                    n=2)["is_valid"])

    # Hamming weight
    print("\n[B] Hamming Weight")
    check("hamming_weight('000') == 0", hamming_weight('000') == 0)
    check("hamming_weight('110') == 2", hamming_weight('110') == 2)
    check("hamming_weight('111') == 3", hamming_weight('111') == 3)
    check("hamming_weight('010101') == 3", hamming_weight('010101') == 3)

    # Sorting
    print("\n[C] Hamming Sort")
    data = [(0.5, '110'), (0.5, '000'), (0j, '001')]
    sorted_d = sort_by_hamming(data)
    check("'000' (t=0) is first after sort", sorted_d[0][1] == '000')
    check("'110' or '001' (t=1 or t=2) is last",
          hamming_weight(sorted_d[-1][1]) >= hamming_weight(sorted_d[0][1]))

    # Double sparse detection
    print("\n[D] Double Sparse Detection")
    sparse_pats = ['000001', '000010']
    sp = is_double_sparse(sparse_pats, n=6)
    check("M=2, n=6, t_max=1 → double sparse",   sp["is_double_sparse"])
    check("amplitude_sparse == True",              sp["amplitude_sparse"])
    check("pattern_sparse   == True",              sp["pattern_sparse"])

    # Dense patterns: all 3-qubit basis states
    dense_pats = [format(i, '03b') for i in range(8)]
    sp_dense = is_double_sparse(dense_pats, n=3)
    check("Dense (M=2^n) → NOT double sparse",   not sp_dense["is_double_sparse"])

    # CNOT cost formulas
    print("\n[E] CNOT Cost Formulas")
    check("cnot_per_amplitude(t=0) == 0",   cnot_per_amplitude(0) == 0)
    check("cnot_per_amplitude(t=1) == 4",   cnot_per_amplitude(1) == 4)   # 8-4=4
    check("cnot_per_amplitude(t=2) == 12",  cnot_per_amplitude(2) == 12)  # 16-4=12
    check("cnot_per_amplitude(t=3) == 20",  cnot_per_amplitude(3) == 20)  # 24-4=20

    # Paper worked example: √0.3|000⟩ + √0.7i|110⟩
    # cost = (0) + (12) − t_max(2) = 10
    ex_data = list(zip(amps, pats))
    cinfo = cvo_qram_total_cnot(ex_data)
    check("Paper example total CNOTs == 10", cinfo["total_cnot"] == 10)
    check("t_max == 2", cinfo["t_max"] == 2)
    check("t_max_correction == -2", cinfo["t_max_correction"] == -2)

    # CVO vs CV comparison
    print("\n[F] CVO-QRAM vs CV-QRAM Savings")
    cvo = cinfo["total_cnot"]   # 10
    cv  = cv_qram_total_cnot(3, 2)   # 2 × (8×3-4) = 2×20 = 40
    check(f"CV-QRAM for n=3, M=2 == 40", cv == 40)
    sav = savings_over_baseline(cvo, cv)
    check("CVO saves > 0 CNOTs vs CV",   sav["absolute_savings"] > 0)
    check("CVO speedup > 1×",            sav["speedup_factor"] > 1.0)

    # Gate sequence simulation
    print("\n[G] Gate Sequence Simulation")
    gates = simulate_cvo_qram(ex_data, n=3)
    check("Gate list is non-empty",      len(gates) > 0)
    # First gate should be U (for t=0 pattern '000')
    check("First gate is U (t=0 → direct apply)",
          gates[0]["gate"] == "U")
    # A C^t_U gate must appear (for '110', t=2)
    has_ctrl = any("C^" in g["gate"] for g in gates)
    check("Gate sequence contains a C^t_U gate", has_ctrl)

    # Classical resources
    print("\n[H] Classical Resource Counts")
    cl = count_classical_bits(3, 2)
    check("n_qubits_total == n+1 == 4",   cl["n_qubits_total"] == 4)
    check("measurement_bits == n == 3",   cl["measurement_bits"] == 3)
    check("bits_per_amplitude == 128",    cl["bits_per_amplitude"] == 128)

    passed = sum(1 for _, s in results if s == PASS)
    total  = len(results)
    print(f"\n  ── RESULT: {passed}/{total} tests passed ──")
    return passed == total


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # Run tests
    test_paper3()

    print("\n\n" + "=" * 64)
    print("  WORKED EXAMPLES")
    print("=" * 64)

    # Example 1: Paper's own example — √0.3|000⟩ + √0.7i|110⟩
    print("\nExample 1: Paper example √0.3|000⟩ + √0.7i|110⟩  (n=3)")
    run_paper3(
        amplitudes=[np.sqrt(0.3), 1j * np.sqrt(0.7)],
        patterns  =['000',        '110'],
        n=3
    )

    # Example 2: Double sparse 6-qubit state (only 1-bit patterns)
    print("Example 2: Double sparse 6-qubit state  (M=4, t_max=1)")
    amp4 = [0.5, 0.5, 0.5, 0.5]    # uniform
    pat4 = ['000001', '000010', '000100', '001000']
    run_paper3(amp4, pat4, n=6)

    # Example 3: Comparison table for varying M and n
    print("=" * 64)
    print("  CVO-QRAM vs CV-QRAM  (sparse states with t_avg ≈ 1)")
    print("=" * 64)
    print(f"  {'n':>3} | {'M':>5} | {'CVO-QRAM':>10} | "
          f"{'CV-QRAM':>10} | {'Savings':>10} | {'Speedup':>8}")
    print(f"  {'':->3}-+-{'':->5}-+-{'':->10}-+-{'':->10}-+-{'':->10}-+-{'':->8}")
    for nv in [4, 6, 8, 10, 12]:
        # Sparse: M = 2^2 = 4 patterns, all with t=1
        M_sp  = 4
        pats_sp = [format(2**j, f'0{nv}b') for j in range(M_sp)]
        amps_sp = [1/2] * M_sp
        data_sp = list(zip(amps_sp, pats_sp))
        cvo = cvo_qram_total_cnot(data_sp)["total_cnot"]
        cv  = cv_qram_total_cnot(nv, M_sp)
        sv  = savings_over_baseline(cvo, cv)
        print(f"  {nv:>3} | {M_sp:>5} | {cvo:>10} | {cv:>10} | "
              f"{sv['relative_savings']:>10} | {sv['speedup_factor']:>8.1f}×")
    print()