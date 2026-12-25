# Lean proofs

Lean 4 (v4.37.1) with Mathlib. In this folder:

```bash
lake exe cache get
lake build
lake env lean Axioms.lean    # lists the axioms behind each theorem: propext, Classical.choice, Quot.sound
```

Notation: `K` is the lag-one matrix in coordinates where the same-day covariance is the identity
(`K = Γ^(-1/2) A Γ^(1/2)` in the paper), `whitened K = (1-K)⁻¹ (1-KKᵀ) (1-Kᵀ)⁻¹` is the long-run covariance in the
same coordinates (the matrix `P`), and `Contracts M ρ` means `‖M v‖ ≤ ρ ‖v‖` for every `v`.

| Lean theorem | Paper | What it says |
|---|---|---|
| `core_bounds` | proof of Theorem 1(a) | The two inequalities from the triangle inequality, for `‖w‖ ≤ ρ‖z‖`. |
| `long_run_bounds` | Theorem 1(a) | If `Kᵀ` contracts by `ρ < 1`, then `(1-ρ)/(1+ρ) ≤ yᵀPy / yᵀy ≤ (1+ρ)/(1-ρ)`. |
| `long_run_eq` | equations (2) and (5) | With `A = H K H⁻¹`, `Γ = H²`, `Ω = Γ - AΓAᵀ`, the long-run covariance is `H P H`. |
| `every_value_reached` | Theorem 1(b) | Every symmetric `P` between the bounds equals `whitened B` for a symmetric `B` that contracts by `ρ`. |
| `long_run_free` | Corollary 1 | Every symmetric positive definite `P` equals `whitened B` for a symmetric strict contraction `B`. |
| `correlation_bounds`, `correlation_odds` | Corollary 2 | The bounds on the long-run correlation of two series, from the two determinant inequalities. |
| `hedge_bound` | Corollary 4 | `4ab·q² ≤ (b-a)²·s²` for a 2×2 block between `a` and `b`, from its two determinant inequalities. |

How the statements differ from the paper:

- `ρ` is any bound on the norm, not necessarily the norm itself. The hypothesis of `long_run_bounds` is on `Kᵀ`,
  which has the same norm as `K`.
- `correlation_bounds`, `correlation_odds` and `hedge_bound` take the determinant inequalities as hypotheses; they
  are not derived in Lean from the matrix inequality of Theorem 1(a).
- Not formalized: the eigenvalue formula for the smallest predictability, the uniqueness of the reversible model,
  Corollary 3, Theorem 2, Proposition 1, Proposition 2 and everything about data.
