"""
=============================================================================
PAPER 1: Möttönen et al. (2005)
"Transformation of Quantum States Using Uniformly Controlled Rotations"
Quantum Information and Computation, Vol. 5, No. 6, pp. 467-473
=============================================================================

KEY IDEA:
  Any n-qubit pure state can be prepared using a circuit of
  uniformly controlled rotations split into two stages:
    Stage 1 (Ξ_z): Equalise all phases ω_i using z-rotations
    Stage 2 (Ξ_y): Rotate real amplitudes using y-rotations
  
  Final gate count:
    CNOT upper bound : 2^(n+2)+4n+4
    1-qubit rotations: 2^(n+2)+5
=============================================================================
"""

import numpy as np
from math import ceil, log2


# =============================================================================
# SECTION 1: INPUT VALIDATION
# =============================================================================

def validate_state_vector(state: np.ndarray, tol: float = 1e-8) -> dict:
    """
    Validate that the input is a proper quantum state vector.

    A quantum state must satisfy:
      1. Length N must be a power of 2  →  n = log2(N) is integer
      2. Normalised: Σ|aᵢ|² = 1
      3. Complex amplitudes allowed (global phase is unobservable)

    Args:
        state : complex numpy array of length N = 2^n
        tol   : tolerance for norm check

    Returns:
        dict with keys: n_qubits, N, is_valid, norm, error_msg
    """
    result = {"n_qubits": None, "N": len(state),
              "is_valid": False, "norm": None, "error_msg": ""}

    # Check power-of-2 length
    N = len(state)
    if N == 0:
        result["error_msg"] = "State vector is empty."
        return result

    log_N = log2(N)
    if not log_N.is_integer():
        result["error_msg"] = (
            f"Length {N} is not a power of 2. "
            "Cannot represent a valid n-qubit state."
        )
        return result

    n = int(log_N)
    result["n_qubits"] = n

    # Check normalisation
    norm_sq = float(np.sum(np.abs(state) ** 2))
    result["norm"] = np.sqrt(norm_sq)

    if abs(norm_sq - 1.0) > tol:
        result["error_msg"] = (
            f"State is NOT normalised: ‖ψ‖² = {norm_sq:.8f} ≠ 1."
        )
        return result

    result["is_valid"] = True
    return result


def count_classical_bits(n: int) -> dict:
    """
    Count classical and quantum resources needed to describe the state.

    From Möttönen §2:
      - An n-qubit state has 2^(n+1) − 2 real degrees of freedom
        (after removing global phase and normalisation).
      - Each measurement outcome is an n-bit string.

    Args:
        n : number of qubits

    Returns:
        dict with real_dof, classical_bits_f64, measurement_bits_per_shot
    """
    real_dof = 2 ** (n + 1) - 2       # degrees of freedom in the state space
    bits_f64 = real_dof * 64           # 64-bit double per real parameter
    meas_bits = n                      # one classical bit per qubit per shot

    return {
        "n_qubits":               n,
        "real_dof":               real_dof,
        "classical_bits_f64":     bits_f64,
        "measurement_bits":       meas_bits,
    }


# =============================================================================
# SECTION 2: GATE COUNT FORMULAS (from paper §4 and §1)
# =============================================================================

def cnot_upper_bound(n: int) -> int:
    """
    CNOT gate upper bound from Möttönen §4 (conclusion):

        N_CNOT = 2^(n+2) − 4n − 4

    Derivation:
      Each of n levels uses a k-fold uniformly controlled rotation,
      which requires 2^k CNOT gates. Summing over all levels and
      cancelling consecutive diagonal gates saves 2(n−1) CNOTs total.

    Args:
        n : number of qubits (n ≥ 1)

    Returns:
        Integer CNOT upper bound
    """
    return 2 ** (n + 2) - 4 * n - 4


def rotation_upper_bound(n: int) -> int:
    """
    One-qubit elementary rotation upper bound from Möttönen §4:

        N_rot = 2^(n+2) − 5

    Args:
        n : number of qubits

    Returns:
        Integer rotation upper bound
    """
    return 2 ** (n + 2) - 5


def cnot_lower_bound(n: int) -> int:
    """
    CNOT lower bound from Möttönen §1 (degrees-of-freedom argument):

        N_CNOT ≥ ⌈ (2^(n+1) − 3n − 2) / 4 ⌉

    Each CNOT gate can bind at most 4 elementary rotations (Ref.[9]).
    The state has 2^(n+1) − 2 real DoF, so we need at least this many CNOTs.

    Args:
        n : number of qubits

    Returns:
        Integer CNOT lower bound
    """
    return ceil((2 ** (n + 1) - 3 * n - 2) / 4)


# =============================================================================
# SECTION 3: Y-ROTATION ANGLES (Eq. 8 from paper)
# =============================================================================

def compute_y_rotation_angles(state: np.ndarray) -> list:
    """
    Compute y-rotation angles α^y_{j,k} using Eq. (8) from the paper:

        α^y_{j,k} = 2 arcsin( sqrt( Σ_{l=1}^{2^{k-1}} |a_{(2j-1)·2^{k-1}+l}|² )
                              / sqrt( Σ_{l=1}^{2^k}    |a_{(j-1)·2^k+l}|²   ) )

    for j = 1, …, 2^{n-k}  and  k = 1, …, n.

    PHYSICAL MEANING:
      At level k, the angle α^y_{j,k} rotates the (j-th) amplitude block
      so that its contribution to the (k-th) qubit being |1⟩ is zeroed out,
      gradually collapsing the state to |e₁⟩ = |00…0⟩.

    Args:
        state : normalised complex numpy array of length 2^n

    Returns:
        List of n numpy arrays. angles[k-1] has 2^(n-k) entries (level k).
    """
    n      = int(log2(len(state)))
    abs_sq = np.abs(state) ** 2     # |aᵢ|² for every basis state

    all_angles = []
    for k in range(1, n + 1):
        # Number of angles at this level
        num_j = 2 ** (n - k)
        block = 2 ** k          # denominator block size
        half  = 2 ** (k - 1)   # numerator block size (upper half)
        angles_k = np.zeros(num_j)

        for j in range(1, num_j + 1):
            denom_start = (j - 1) * block
            numer_start = (2 * j - 1) * half   # = denom_start + half

            denom = np.sum(abs_sq[denom_start : denom_start + block])
            numer = np.sum(abs_sq[numer_start : numer_start + half])

            if denom < 1e-15:
                # Degenerate sub-block — rotation angle is 0
                angles_k[j - 1] = 0.0
            else:
                ratio = np.clip(np.sqrt(numer / denom), 0.0, 1.0)
                angles_k[j - 1] = 2.0 * np.arcsin(ratio)

        all_angles.append(angles_k)

    return all_angles   # list of n arrays


# =============================================================================
# SECTION 4: Z-ROTATION ANGLES (Eq. 5 from paper)
# =============================================================================

def compute_z_rotation_angles(state: np.ndarray) -> list:
    """
    Compute z-rotation angles α^z_{j,k} using Eq. (5) from the paper:

        α^z_{j,k} = 2^{1-k} Σ_{l=1}^{2^{k-1}}
                        ( ω_{(2j-1)·2^{k-1}+l} − ω_{(2j-2)·2^{k-1}+l} )

    where ω_i = arg(aᵢ) is the phase of the i-th amplitude.

    PHYSICAL MEANING:
      These angles equalise the phases of neighbouring amplitude pairs
      at each level, making the state real (up to a global phase φ)
      so that the y-rotation stage can then handle the magnitudes.

    Args:
        state : normalised complex numpy array of length 2^n

    Returns:
        List of n numpy arrays, one per level k = 1, …, n.
    """
    n      = int(log2(len(state)))
    phases = np.angle(state)        # ω_i = arg(a_i) for each basis state

    all_angles = []
    for k in range(1, n + 1):
        num_j  = 2 ** (n - k)
        half   = 2 ** (k - 1)
        angles_k = np.zeros(num_j)

        for j in range(1, num_j + 1):
            lo = (2 * j - 2) * half   # lower half of phase block
            hi = (2 * j - 1) * half   # upper half of phase block
            angles_k[j - 1] = 2 ** (1 - k) * np.sum(
                phases[hi : hi + half] - phases[lo : lo + half]
            )

        all_angles.append(angles_k)

    return all_angles


# =============================================================================
# SECTION 5: GRAY CODE MATRIX M (Eq. 3 from paper)
# =============================================================================

def gray_code_matrix(k: int) -> np.ndarray:
    """
    Build the transformation matrix M from Eq. (3) in the paper:

        M_{ij} = 2^{-k} · (-1)^{ b_{j-1} · g_{i-1} }

    where:
      b_m = binary representation of integer m
      g_m = binary reflected Gray code of m  (g = m XOR (m >> 1))
      b · g = bitwise dot product (popcount of AND), taken mod 2

    PHYSICAL MEANING:
      This matrix converts the uniform-control angles {α_i} into the
      actual physical rotation angles {θ_i} for the CNOT-ladder gate
      sequence shown in Fig. 2 of the paper.

    Args:
        k : number of control qubits; matrix is 2^k × 2^k

    Returns:
        Float64 numpy array of shape (2^k, 2^k)
    """
    size = 2 ** k
    M = np.zeros((size, size), dtype=float)

    for i in range(size):
        g_i = i ^ (i >> 1)               # Gray code of i
        for j in range(size):
            dot = bin(g_i & j).count('1') % 2   # bitwise dot product mod 2
            M[i, j] = 2 ** (-k) * (-1) ** dot

    return M


def convert_alpha_to_theta(alpha: np.ndarray) -> np.ndarray:
    """
    Transform uniformly-controlled angles α → physical angles θ using M.

    θ = M · α   (Eq. 3 in paper)

    The {θ_i} angles are the actual rotation angles applied in the
    efficient CNOT-ladder decomposition shown in Fig. 2.

    Args:
        alpha : numpy array of 2^k uniformly-controlled angles

    Returns:
        theta : numpy array of 2^k physical rotation angles
    """
    k = int(log2(len(alpha)))
    M = gray_code_matrix(k)
    return M @ alpha


# =============================================================================
# SECTION 6: OUTPUT REPORT
# =============================================================================

def run_paper1(state: np.ndarray):
    """
    Full Möttönen verification pipeline for a given state vector.

    Validates input → computes resource counts → computes rotation angles
    → prints a structured report.

    Args:
        state : complex numpy array (the quantum state to prepare)
    """
    sep = "=" * 64
    print(sep)
    print("  PAPER 1: Möttönen et al. (2005)")
    print("  Uniformly Controlled Rotations")
    print(sep)

    # ── Step 1: Validate input ────────────────────────────────────────────
    print("\n── STEP 1: Input Validation ──────────────────────────────────")
    info = validate_state_vector(state)
    if not info["is_valid"]:
        print(f"  ✗ INVALID: {info['error_msg']}")
        return
    n = info["n_qubits"]
    N = info["N"]
    nz = int(np.sum(np.abs(state) > 1e-10))
    print(f"  ✓ Valid quantum state")
    print(f"  Vector length N        : {N}  (= 2^{n})")
    print(f"  Number of qubits n     : {n}")
    print(f"  ‖ψ‖²                  : {info['norm']**2:.10f}")
    print(f"  Non-zero amplitudes    : {nz} / {N}  ({nz/N*100:.1f}% dense)")

    # ── Step 2: Classical bits ────────────────────────────────────────────
    print("\n── STEP 2: Classical Bits Required ───────────────────────────")
    cl = count_classical_bits(n)
    print(f"  Real degrees of freedom: {cl['real_dof']}  (= 2^{{n+1}}-2)")
    print(f"  Classical memory (f64) : {cl['classical_bits_f64']:,} bits"
          f"  = {cl['classical_bits_f64']//8:,} bytes")
    print(f"  Bits per measurement   : {cl['measurement_bits']}  (n bits/shot)")

    # ── Step 3: Gate counts ───────────────────────────────────────────────
    print("\n── STEP 3: Gate Count Bounds ─────────────────────────────────")
    ub  = cnot_upper_bound(n)
    lb  = cnot_lower_bound(n)
    rot = rotation_upper_bound(n)
    print(f"  CNOT upper bound : 2^(n+2)-4n-4 = {ub}")
    print(f"  CNOT lower bound : ⌈(2^(n+1)-3n-2)/4⌉ = {lb}")
    print(f"  1-qubit rotations: 2^(n+2)-5     = {rot}")
    print(f"  Gate efficiency  : {lb/ub*100:.1f}% utilisation (lb/ub)")
    print(f"  Tip: If one endpoint is |eᵢ⟩, only half the CNOTs are needed → {ub//2}")

    # ── Step 4: Rotation angles ───────────────────────────────────────────
    print("\n── STEP 4: Y-Rotation Angles α^y_{j,k} (Eq. 8) ──────────────")
    angles_y = compute_y_rotation_angles(state)
    total_y  = sum(len(a) for a in angles_y)
    nz_y     = sum(int(np.sum(np.abs(a) > 1e-10)) for a in angles_y)
    print(f"  Total y-angles: {total_y}  |  Non-zero: {nz_y}")
    for k, a in enumerate(angles_y, start=1):
        nz_k = int(np.sum(np.abs(a) > 1e-10))
        vals = ", ".join(f"{x:.4f}" for x in a[:4])
        dots = "…" if len(a) > 4 else ""
        print(f"  Level k={k}  ({len(a)} angles, {nz_k} non-zero): [{vals}{dots}]")

    print("\n── STEP 5: Z-Rotation Angles α^z_{j,k} (Eq. 5) ──────────────")
    angles_z = compute_z_rotation_angles(state)
    total_z  = sum(len(a) for a in angles_z)
    nz_z     = sum(int(np.sum(np.abs(a) > 1e-10)) for a in angles_z)
    print(f"  Total z-angles: {total_z}  |  Non-zero: {nz_z}")
    for k, a in enumerate(angles_z, start=1):
        nz_k = int(np.sum(np.abs(a) > 1e-10))
        vals = ", ".join(f"{x:.4f}" for x in a[:4])
        dots = "…" if len(a) > 4 else ""
        print(f"  Level k={k}  ({len(a)} angles, {nz_k} non-zero): [{vals}{dots}]")

    print("\n── STEP 6: Gray Code M-matrix (Eq. 3) ────────────────────────")
    k_demo = min(n, 3)          # show matrix for at most k=3 (8×8)
    M = gray_code_matrix(k_demo)
    print(f"  M matrix for k={k_demo}  ({2**k_demo}×{2**k_demo}):")
    print(f"  (Transforms α → θ for the CNOT-ladder gate sequence)")
    for row in M:
        print("  " + "  ".join(f"{v:+.4f}" for v in row))

    # Demonstrate α → θ conversion for level k=1
    if len(angles_y) >= 1 and len(angles_y[0]) <= 8:
        alpha_demo = angles_y[0]
        k_d = int(log2(len(alpha_demo))) if len(alpha_demo) > 1 else 1
        if len(alpha_demo) == 2 ** k_d:
            theta_demo = convert_alpha_to_theta(alpha_demo)
            print(f"\n  α → θ conversion (level k=1 y-angles):")
            print(f"  α = {np.round(alpha_demo, 4)}")
            print(f"  θ = {np.round(theta_demo, 4)}")

    print(f"\n{sep}\n")


# =============================================================================
# AUTOMATED TESTS
# =============================================================================

def test_paper1():
    """Run unit tests for all Paper 1 functions."""
    PASS, FAIL = "✓ PASS", "✗ FAIL"
    results = []

    def check(label, cond):
        s = PASS if cond else FAIL
        results.append((label, s))
        print(f"  {s}  {label}")

    print("\n" + "=" * 64)
    print("  TESTS — Paper 1: Möttönen et al. (2005)")
    print("=" * 64)

    # Input validation
    print("\n[A] Input Validation")
    plus = np.array([1, 1]) / np.sqrt(2)
    v    = validate_state_vector(plus)
    check("|+⟩ is valid, n=1", v["is_valid"] and v["n_qubits"] == 1)

    bad  = np.array([1.0, 1.0])          # norm = √2 ≠ 1
    check("Unnormalised state is invalid",
          not validate_state_vector(bad)["is_valid"])

    bad2 = np.array([1.0, 0.0, 0.0])    # length 3, not power of 2
    check("Length-3 vector is invalid",
          not validate_state_vector(bad2)["is_valid"])

    # Classical bits
    print("\n[B] Classical Bits")
    cl2 = count_classical_bits(2)
    check("n=2: real_dof == 6  (= 2^3-2)", cl2["real_dof"] == 6)
    check("n=2: measurement_bits == 2",     cl2["measurement_bits"] == 2)
    check("n=3: real_dof == 14 (= 2^4-2)", count_classical_bits(3)["real_dof"] == 14)

    # Gate counts
    print("\n[C] Gate Count Formulas")
    check("cnot_upper_bound(2) == 4",  cnot_upper_bound(2) == 4)   # 2^4-8-4=4
    check("cnot_upper_bound(3) == 16", cnot_upper_bound(3) == 16)  # 2^5-12-4=16
    check("rotation_upper_bound(2) == 11", rotation_upper_bound(2) == 11)
    for nv in [2, 3, 4, 5]:
        check(f"upper ≥ lower for n={nv}",
              cnot_upper_bound(nv) >= cnot_lower_bound(nv))

    # Y-rotation angles
    print("\n[D] Y-Rotation Angles")
    zero_state = np.zeros(8, dtype=complex); zero_state[0] = 1.0
    ay = compute_y_rotation_angles(zero_state)
    check("n=3: 3 angle levels returned", len(ay) == 3)
    check("|0…0⟩: all y-angles are zero",
          all(np.allclose(a, 0.0) for a in ay))

    uniform = np.ones(8) / np.sqrt(8)
    ay_u = compute_y_rotation_angles(uniform)
    check("|++++⟩: 3 levels for n=3", len(ay_u) == 3)

    # Z-rotation angles
    print("\n[E] Z-Rotation Angles")
    real_state = np.array([1, 0, 0, 0], dtype=complex); real_state[0] = 1.0
    az = compute_z_rotation_angles(real_state)
    check("Real state: z-angles all zero (no phases to equalise)",
          all(np.allclose(a, 0.0) for a in az))
    

    # Gray code matrix
    print("\n[F] Gray Code Matrix")
    M2 = gray_code_matrix(2)
    check("M(k=2) shape is 4×4", M2.shape == (4, 4))
    # M is orthogonal: M @ M.T = (1/4) * I  for k=2
    check("M(k=2) is orthogonal (M·Mᵀ ∝ I)",
          np.allclose(M2 @ M2.T, np.eye(4) / 4, atol=1e-10))
    M1 = gray_code_matrix(1)
    check("M(k=1) shape is 2×2", M1.shape == (2, 2))


    # α → θ conversion
    print("\n[G] Alpha → Theta Conversion")
    alpha_test = np.array([np.pi / 2, np.pi / 4])
    theta_test = convert_alpha_to_theta(alpha_test)
    check("convert_alpha_to_theta returns correct shape",
          theta_test.shape == alpha_test.shape)


    passed = sum(1 for _, s in results if s == PASS)
    total  = len(results)
    print(f"\n  ── RESULT: {passed}/{total} tests passed ──")
    return passed == total


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # Run tests first
    test_paper1()

    print("\n\n" + "=" * 64)
    print("  WORKED EXAMPLES")
    print("=" * 64)

    # Example 1: 3-qubit W state  |W⟩ = (|001⟩+|010⟩+|100⟩)/√3
    print("\nExample 1: 3-qubit W state")
    W = np.zeros(8, dtype=complex)
    W[1] = W[2] = W[4] = 1.0 / np.sqrt(3)
    run_paper1(W)

    # Example 2: 2-qubit Bell state  (|00⟩+|11⟩)/√2
    print("Example 2: 2-qubit Bell state")
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    run_paper1(bell)

    # Example 3: Scaling table
    print("=" * 64)
    print("  CNOT GATE COUNT vs NUMBER OF QUBITS  (Möttönen bounds)")
    print("=" * 64)
    print(f"  {'n':>3} | {'Upper (2^(n+2)-4n-4)':>22} | "
          f"{'Lower':>8} | {'Rotations':>12}")
    print(f"  {'':->3}-+-{'':->22}-+-{'':->8}-+-{'':->12}")
    for nv in range(2, 10):
        print(f"  {nv:>3} | {cnot_upper_bound(nv):>22} | "
              f"{cnot_lower_bound(nv):>8} | {rotation_upper_bound(nv):>12}")
    print()