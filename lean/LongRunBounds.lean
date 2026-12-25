import Mathlib

/-!
Algebraic core of the statements about the long-run covariance of a first-order vector autoregression.

`K` is the lag-one matrix in coordinates where the same-day covariance is the identity, and `whitened K`
is the long-run covariance in the same coordinates.
-/

namespace LongRun

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- `‖M v‖ ≤ ρ ‖v‖` for every `v`, written with dot products. -/
def Contracts (M : Matrix n n ℝ) (ρ : ℝ) : Prop :=
  ∀ v, (M *ᵥ v) ⬝ᵥ (M *ᵥ v) ≤ ρ ^ 2 * (v ⬝ᵥ v)

/-- Long-run covariance in coordinates where the same-day covariance is the identity. -/
noncomputable def whitened (K : Matrix n n ℝ) : Matrix n n ℝ :=
  (1 - K)⁻¹ * (1 - K * Kᵀ) * (1 - Kᵀ)⁻¹

/-- The two inequalities behind the bounds, in any seminormed group. -/
theorem core_bounds {E : Type*} [SeminormedAddCommGroup E] (z w : E) {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1)
    (hw : ‖w‖ ≤ ρ * ‖z‖) :
    (1 - ρ) / (1 + ρ) * ‖z - w‖ ^ 2 ≤ ‖z‖ ^ 2 - ‖w‖ ^ 2 ∧
      ‖z‖ ^ 2 - ‖w‖ ^ 2 ≤ (1 + ρ) / (1 - ρ) * ‖z - w‖ ^ 2 := by
  have hz := norm_nonneg z
  have hw0 := norm_nonneg w
  have hd := norm_nonneg (z - w)
  have hup : ‖z - w‖ ≤ ‖z‖ + ‖w‖ := norm_sub_le z w
  have hlo : ‖z‖ - ‖w‖ ≤ ‖z - w‖ := norm_sub_norm_le z w
  have hwz : ‖w‖ ≤ ‖z‖ := hw.trans (by nlinarith)
  have h1p : 0 < 1 + ρ := by linarith
  have h1m : 0 < 1 - ρ := by linarith
  have key : (1 - ρ) * (‖z‖ + ‖w‖) ≤ (1 + ρ) * (‖z‖ - ‖w‖) := by nlinarith
  constructor
  · rw [div_mul_eq_mul_div, div_le_iff₀ h1p]
    have hsq : ‖z - w‖ ^ 2 ≤ (‖z‖ + ‖w‖) ^ 2 := by nlinarith
    have hmul := mul_le_mul_of_nonneg_right key (add_nonneg hz hw0)
    nlinarith [mul_le_mul_of_nonneg_left hsq h1m.le]
  · rw [div_mul_eq_mul_div, le_div_iff₀ h1m]
    have hsq : (‖z‖ - ‖w‖) ^ 2 ≤ ‖z - w‖ ^ 2 := by nlinarith
    have hmul := mul_le_mul_of_nonneg_right key (sub_nonneg.mpr hwz)
    nlinarith [mul_le_mul_of_nonneg_left hsq h1p.le]

omit [DecidableEq n] in
lemma norm_sq_toLp (v : n → ℝ) : ‖(WithLp.toLp 2 v : EuclideanSpace ℝ n)‖ ^ 2 = v ⬝ᵥ v := by
  rw [EuclideanSpace.norm_sq_eq]
  simp [dotProduct, sq]

omit [DecidableEq n] in
lemma self_dot_nonneg (v : n → ℝ) : 0 ≤ v ⬝ᵥ v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

lemma det_one_sub_ne_zero {M : Matrix n n ℝ} {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1) (h : Contracts M ρ) :
    (1 - M).det ≠ 0 := by
  intro hd
  obtain ⟨v, hv0, hv⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hd
  have hfix : M *ᵥ v = v := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at hv
    exact hv.symm
  have hle := h v
  rw [hfix] at hle
  have hnn := self_dot_nonneg v
  have hρ : ρ ^ 2 < 1 := by nlinarith
  have hzero : v ⬝ᵥ v = 0 := by nlinarith
  exact hv0 (dotProduct_self_eq_zero.mp hzero)

/-- **Theorem 1(a)**: with `‖Kᵀ v‖ ≤ ρ ‖v‖` and `ρ < 1`, the whitened long-run covariance lies between
`(1-ρ)/(1+ρ)` and `(1+ρ)/(1-ρ)` as a quadratic form. -/
theorem long_run_bounds {K : Matrix n n ℝ} {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1) (hK : Contracts Kᵀ ρ)
    (y : n → ℝ) :
    (1 - ρ) / (1 + ρ) * (y ⬝ᵥ y) ≤ y ⬝ᵥ (whitened K *ᵥ y) ∧
      y ⬝ᵥ (whitened K *ᵥ y) ≤ (1 + ρ) / (1 - ρ) * (y ⬝ᵥ y) := by
  have hdet : IsUnit (1 - Kᵀ).det := isUnit_iff_ne_zero.mpr (det_one_sub_ne_zero h0 h1 hK)
  obtain ⟨z, hz⟩ : ∃ z, z = (1 - Kᵀ)⁻¹ *ᵥ y := ⟨_, rfl⟩
  have hy : z - Kᵀ *ᵥ z = y := by
    have h : (1 - Kᵀ) *ᵥ z = y := by
      rw [hz, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
    rwa [Matrix.sub_mulVec, Matrix.one_mulVec] at h
  have hq : y ⬝ᵥ (whitened K *ᵥ y) = z ⬝ᵥ z - (Kᵀ *ᵥ z) ⬝ᵥ (Kᵀ *ᵥ z) := by
    have ht : ((1 - K)⁻¹)ᵀ = (1 - Kᵀ)⁻¹ := by
      rw [Matrix.transpose_nonsing_inv, Matrix.transpose_sub, Matrix.transpose_one]
    unfold whitened
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← hz, Matrix.dotProduct_mulVec,
      ← Matrix.mulVec_transpose, ht, ← hz, Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub,
      ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec z K, ← Matrix.mulVec_transpose]
  have hw : ‖(WithLp.toLp 2 (Kᵀ *ᵥ z) : EuclideanSpace ℝ n)‖
      ≤ ρ * ‖(WithLp.toLp 2 z : EuclideanSpace ℝ n)‖ := by
    have h := hK z
    rw [← norm_sq_toLp, ← norm_sq_toLp, ← mul_pow] at h
    exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg h0 (norm_nonneg _))).mp h
  have h := core_bounds (WithLp.toLp 2 z : EuclideanSpace ℝ n) (WithLp.toLp 2 (Kᵀ *ᵥ z)) h0 h1 hw
  rw [← WithLp.toLp_sub, hy, norm_sq_toLp, norm_sq_toLp, norm_sq_toLp] at h
  rw [hq]
  exact h

/-- The long-run covariance of the model `A = H K H⁻¹`, `Γ = H H`, `Ω = Γ - A Γ Aᵀ` is
`H (whitened K) H`. -/
theorem long_run_eq {H K : Matrix n n ℝ} (hHt : Hᵀ = H) (hH : IsUnit H.det) :
    (1 - H * K * H⁻¹)⁻¹ * (H * H - (H * K * H⁻¹) * (H * H) * (H * K * H⁻¹)ᵀ)
      * ((1 - H * K * H⁻¹)⁻¹)ᵀ = H * whitened K * H := by
  have hHi : (H⁻¹)ᵀ = H⁻¹ := by rw [Matrix.transpose_nonsing_inv, hHt]
  have h1A : 1 - H * K * H⁻¹ = H * (1 - K) * H⁻¹ := by
    rw [mul_sub, sub_mul, mul_one, Matrix.mul_nonsing_inv H hH]
  have hinv : (1 - H * K * H⁻¹)⁻¹ = H * (1 - K)⁻¹ * H⁻¹ := by
    rw [h1A, Matrix.mul_inv_rev, Matrix.mul_inv_rev, Matrix.nonsing_inv_nonsing_inv H hH, mul_assoc]
  have hΩ : H * H - (H * K * H⁻¹) * (H * H) * (H * K * H⁻¹)ᵀ = H * (1 - K * Kᵀ) * H := by
    have h : (H * K * H⁻¹) * (H * H) * (H * K * H⁻¹)ᵀ = H * (K * Kᵀ) * H := by
      simp only [Matrix.transpose_mul, hHt, hHi, mul_assoc,
        Matrix.nonsing_inv_mul_cancel_left H _ hH, Matrix.mul_nonsing_inv_cancel_left H _ hH]
    rw [h, mul_sub, sub_mul, mul_one]
  have hT : ((1 - H * K * H⁻¹)⁻¹)ᵀ = H⁻¹ * (1 - Kᵀ)⁻¹ * H := by
    rw [hinv, Matrix.transpose_mul, Matrix.transpose_mul, hHt, hHi, Matrix.transpose_nonsing_inv,
      Matrix.transpose_sub, Matrix.transpose_one, mul_assoc]
  rw [hT, hΩ, hinv]
  unfold whitened
  simp only [mul_assoc, Matrix.nonsing_inv_mul_cancel_left H _ hH,
    Matrix.mul_nonsing_inv_cancel_left H _ hH]

/-- The reversible choice `B = (P - 1)(P + 1)⁻¹`: symmetry and the identity `whitened B = P`. -/
lemma reversible_identities {P : Matrix n n ℝ} (hP : Pᵀ = P) (hdet : IsUnit (P + 1).det)
    (h1B : IsUnit (1 - (P - 1) * (P + 1)⁻¹).det) :
    ((P - 1) * (P + 1)⁻¹)ᵀ = (P - 1) * (P + 1)⁻¹ ∧ whitened ((P - 1) * (P + 1)⁻¹) = P := by
  set B := (P - 1) * (P + 1)⁻¹ with hB
  have hmul : B * (P + 1) = P - 1 := by
    rw [hB, mul_assoc, Matrix.nonsing_inv_mul _ hdet, mul_one]
  have hcomm : (P + 1)⁻¹ * (P - 1) = B := by
    have h : (P - 1) * (P + 1) = (P + 1) * (P - 1) := by noncomm_ring
    have h' := congrArg (fun M => (P + 1)⁻¹ * M * (P + 1)⁻¹) h
    simp only [mul_assoc, Matrix.mul_nonsing_inv _ hdet, mul_one] at h'
    rw [h', ← mul_assoc, Matrix.nonsing_inv_mul _ hdet, one_mul]
  have hsym : Bᵀ = B := by
    rw [hB, Matrix.transpose_mul, Matrix.transpose_nonsing_inv, Matrix.transpose_add,
      Matrix.transpose_sub, Matrix.transpose_one, hP]
    exact hcomm
  refine ⟨hsym, ?_⟩
  have hPB : 1 + B = P * (1 - B) := by
    have h : (1 + B) * (P + 1) = P * (1 - B) * (P + 1) := by
      rw [add_mul, one_mul, hmul, mul_assoc, sub_mul, one_mul, hmul]
      noncomm_ring
    have h' := congrArg (fun M => M * (P + 1)⁻¹) h
    simp only [Matrix.mul_nonsing_inv_cancel_right _ _ hdet] at h'
    exact h'
  have hfac : 1 - B * B = (1 - B) * (1 + B) := by noncomm_ring
  unfold whitened
  rw [hsym, hfac, Matrix.nonsing_inv_mul_cancel_left _ _ h1B, hPB,
    Matrix.mul_nonsing_inv_cancel_right _ _ h1B]

/-- **Theorem 1(b)**: every symmetric `P` between the two bounds is reached, with `‖B v‖ ≤ ρ ‖v‖`. -/
theorem every_value_reached {P : Matrix n n ℝ} {ρ : ℝ} (h0 : 0 < ρ) (h1 : ρ < 1) (hP : Pᵀ = P)
    (hlo : ∀ u, 0 ≤ u ⬝ᵥ ((P - ((1 - ρ) / (1 + ρ)) • (1 : Matrix n n ℝ)) *ᵥ u))
    (hhi : ∀ u, 0 ≤ u ⬝ᵥ ((((1 + ρ) / (1 - ρ)) • (1 : Matrix n n ℝ) - P) *ᵥ u)) :
    let B := (P - 1) * (P + 1)⁻¹
    Bᵀ = B ∧ Contracts B ρ ∧ whitened B = P := by
  intro B
  have h1p : 0 < 1 + ρ := by linarith
  have h1m : 0 < 1 - ρ := by linarith
  have ha0 : 0 < (1 - ρ) / (1 + ρ) := div_pos h1m h1p
  have hdet : IsUnit (P + 1).det := by
    rw [isUnit_iff_ne_zero]
    intro hd
    obtain ⟨u, hu0, hu⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hd
    have h := hlo u
    have hPu : P *ᵥ u = -u := by
      rw [Matrix.add_mulVec, Matrix.one_mulVec] at hu
      exact eq_neg_of_add_eq_zero_left hu
    rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, hPu, dotProduct_sub,
      dotProduct_neg, dotProduct_smul, smul_eq_mul] at h
    have hnn := self_dot_nonneg u
    have : u ⬝ᵥ u = 0 := by nlinarith
    exact hu0 (dotProduct_self_eq_zero.mp this)
  have hcontract : Contracts B ρ := by
    intro v
    obtain ⟨u, hu⟩ : ∃ u, u = (P + 1)⁻¹ *ᵥ v := ⟨_, rfl⟩
    have hv : v = P *ᵥ u + u := by
      have h : (P + 1) *ᵥ u = v := by
        rw [hu, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
      rw [Matrix.add_mulVec, Matrix.one_mulVec] at h
      exact h.symm
    have hBv : B *ᵥ v = P *ᵥ u - u := by
      show ((P - 1) * (P + 1)⁻¹) *ᵥ v = P *ᵥ u - u
      rw [← Matrix.mulVec_mulVec, ← hu, Matrix.sub_mulVec, Matrix.one_mulVec]
    have hsym : u ⬝ᵥ (P *ᵥ (P *ᵥ u)) = (P *ᵥ u) ⬝ᵥ (P *ᵥ u) := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hP]
    have hL := hlo (((1 + ρ) / (1 - ρ)) • u - P *ᵥ u)
    have hH := hhi (P *ᵥ u - ((1 - ρ) / (1 + ρ)) • u)
    set a := (1 - ρ) / (1 + ρ) with ha
    set b := (1 + ρ) / (1 - ρ) with hb
    simp only [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub,
      Matrix.mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct,
      smul_eq_mul] at hL hH
    rw [dotProduct_comm (P *ᵥ u) u] at hL hH
    rw [hsym] at hL hH
    have hba : 0 < b - a := by
      have h1a : a < 1 := by rw [ha, div_lt_one h1p]; linarith
      have h1b : 1 < b := by rw [hb, one_lt_div h1m]; linarith
      linarith
    have hE : 0 ≤ (b - a) * ((a + b) * (u ⬝ᵥ (P *ᵥ u)) - (P *ᵥ u) ⬝ᵥ (P *ᵥ u) - a * b * (u ⬝ᵥ u)) := by
      nlinarith [hL, hH]
    have hE' : 0 ≤ (a + b) * (u ⬝ᵥ (P *ᵥ u)) - (P *ᵥ u) ⬝ᵥ (P *ᵥ u) - a * b * (u ⬝ᵥ u) :=
      (mul_nonneg_iff_of_pos_left hba).mp hE
    have hab : a * b = 1 := by
      rw [ha, hb]; field_simp
    have hsum : (1 - ρ ^ 2) * (a + b) = 2 * (1 + ρ ^ 2) := by
      rw [ha, hb]; field_simp; ring
    have hρ2 : 0 < 1 - ρ ^ 2 := by nlinarith
    have hfin := mul_nonneg hρ2.le hE'
    clear_value a b
    rw [hBv, hv]
    simp only [dotProduct_sub, sub_dotProduct, dotProduct_add, add_dotProduct]
    rw [dotProduct_comm (P *ᵥ u) u]
    rw [hab] at hfin
    linear_combination hfin + (u ⬝ᵥ (P *ᵥ u)) * hsum
  have h1B : IsUnit (1 - B).det :=
    isUnit_iff_ne_zero.mpr (det_one_sub_ne_zero h0.le h1 hcontract)
  obtain ⟨hs, hw⟩ := reversible_identities hP hdet h1B
  exact ⟨hs, hcontract, hw⟩

/-- **Corollary 1**: with no bound on predictability, every symmetric positive definite `P` is reached. -/
theorem long_run_free {P : Matrix n n ℝ} (hP : Pᵀ = P) (hpos : ∀ u, u ≠ 0 → 0 < u ⬝ᵥ (P *ᵥ u)) :
    let B := (P - 1) * (P + 1)⁻¹
    Bᵀ = B ∧ (∀ v, v ≠ 0 → (B *ᵥ v) ⬝ᵥ (B *ᵥ v) < v ⬝ᵥ v) ∧ whitened B = P := by
  intro B
  have hdet : IsUnit (P + 1).det := by
    rw [isUnit_iff_ne_zero]
    intro hd
    obtain ⟨u, hu0, hu⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hd
    have h := hpos u hu0
    have hPu : P *ᵥ u = -u := by
      rw [Matrix.add_mulVec, Matrix.one_mulVec] at hu
      exact eq_neg_of_add_eq_zero_left hu
    rw [hPu, dotProduct_neg] at h
    have hnn := self_dot_nonneg u
    linarith
  have hcontract : ∀ v, v ≠ 0 → (B *ᵥ v) ⬝ᵥ (B *ᵥ v) < v ⬝ᵥ v := by
    intro v hv0
    obtain ⟨u, hu⟩ : ∃ u, u = (P + 1)⁻¹ *ᵥ v := ⟨_, rfl⟩
    have hv : v = P *ᵥ u + u := by
      have h : (P + 1) *ᵥ u = v := by
        rw [hu, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
      rw [Matrix.add_mulVec, Matrix.one_mulVec] at h
      exact h.symm
    have hu0 : u ≠ 0 := by
      intro h
      apply hv0
      rw [hv, h, Matrix.mulVec_zero, add_zero]
    have hBv : B *ᵥ v = P *ᵥ u - u := by
      show ((P - 1) * (P + 1)⁻¹) *ᵥ v = P *ᵥ u - u
      rw [← Matrix.mulVec_mulVec, ← hu, Matrix.sub_mulVec, Matrix.one_mulVec]
    have h := hpos u hu0
    rw [hBv, hv]
    simp only [dotProduct_sub, sub_dotProduct, dotProduct_add, add_dotProduct]
    rw [dotProduct_comm (P *ᵥ u) u]
    linarith
  have h1B : IsUnit (1 - B).det := by
    rw [isUnit_iff_ne_zero]
    intro hd
    obtain ⟨v, hv0, hv⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hd
    have hfix : B *ᵥ v = v := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at hv
      exact hv.symm
    have h := hcontract v hv0
    rw [hfix] at h
    exact lt_irrefl _ h
  obtain ⟨hs, hw⟩ := reversible_identities hP hdet h1B
  exact ⟨hs, hcontract, hw⟩

/-- **Corollary 2**, determinant step: two series with unit same-day variance and correlation `r`, long-run variances `s₁`,
`s₂` and long-run correlation `x`. The hypotheses are the principal minors of `b Γ - S ⪰ 0` and
`S - a Γ ⪰ 0`. -/
theorem correlation_bounds {a b s1 s2 r x : ℝ} (ha : 0 < a) (h1 : a ≤ s1) (h1' : s1 ≤ b) (h2 : a ≤ s2)
    (h2' : s2 ≤ b) (hb : (b * r - x * √(s1 * s2)) ^ 2 ≤ (b - s1) * (b - s2))
    (ha' : (x * √(s1 * s2) - a * r) ^ 2 ≤ (s1 - a) * (s2 - a)) :
    a * (1 + r) ≤ √(s1 * s2) * (1 + x) ∧ √(s1 * s2) * (1 + x) ≤ b * (1 + r) ∧
      a * (1 - r) ≤ √(s1 * s2) * (1 - x) ∧ √(s1 * s2) * (1 - x) ≤ b * (1 - r) := by
  have hs1 : 0 ≤ s1 := by linarith
  have hs2 : 0 ≤ s2 := by linarith
  have hb0 : 0 ≤ b := by linarith
  set m := √(s1 * s2) with hm
  have hm0 : 0 ≤ m := Real.sqrt_nonneg _
  have hm2 : m ^ 2 = s1 * s2 := Real.sq_sqrt (mul_nonneg hs1 hs2)
  have hgm : 2 * m ≤ s1 + s2 := by nlinarith [sq_nonneg (s1 - s2)]
  have ham : a ≤ m := by nlinarith [mul_le_mul h1 h2 ha.le hs1]
  have hmb : m ≤ b := by nlinarith [mul_le_mul h1' h2' hs2 hb0]
  have hu : (b - s1) * (b - s2) ≤ (b - m) ^ 2 := by nlinarith [mul_le_mul_of_nonneg_left hgm hb0]
  have hl : (s1 - a) * (s2 - a) ≤ (m - a) ^ 2 := by nlinarith [mul_le_mul_of_nonneg_left hgm ha.le]
  have hU := abs_le_of_sq_le_sq' (hb.trans hu) (sub_nonneg.mpr hmb)
  have hL := abs_le_of_sq_le_sq' (ha'.trans hl) (sub_nonneg.mpr ham)
  refine ⟨?_, ?_, ?_, ?_⟩ <;> nlinarith [hU.1, hU.2, hL.1, hL.2]

/-- **Corollary 2**, as odds: `(1+x)/(1-x)` lies between `a/b` and `b/a` times `(1+r)/(1-r)`,
written without division. -/
theorem correlation_odds {a b s1 s2 r x : ℝ} (ha : 0 < a) (h1 : a ≤ s1) (h1' : s1 ≤ b) (h2 : a ≤ s2)
    (h2' : s2 ≤ b) (hr : -1 ≤ r) (hr' : r ≤ 1) (hb : (b * r - x * √(s1 * s2)) ^ 2 ≤ (b - s1) * (b - s2))
    (ha' : (x * √(s1 * s2) - a * r) ^ 2 ≤ (s1 - a) * (s2 - a)) :
    a * ((1 + r) * (1 - x)) ≤ b * ((1 + x) * (1 - r)) ∧
      a * ((1 + x) * (1 - r)) ≤ b * ((1 + r) * (1 - x)) := by
  obtain ⟨A, B, C, D⟩ := correlation_bounds ha h1 h1' h2 h2' hb ha'
  set m := √(s1 * s2) with hm
  have hm0 : 0 < m := Real.sqrt_pos.mpr (mul_pos (by linarith) (by linarith))
  have hx1 : 0 ≤ m * (1 + x) := le_trans (mul_nonneg ha.le (by linarith)) A
  have hx2 : 0 ≤ m * (1 - x) := le_trans (mul_nonneg ha.le (by linarith)) C
  constructor
  · have h := mul_le_mul A D hx2 hx1
    have h' : m * (a * ((1 + r) * (1 - x))) ≤ m * (b * ((1 + x) * (1 - r))) := by nlinarith
    exact le_of_mul_le_mul_left h' hm0
  · have h := mul_le_mul C B hx1 hx2
    have h' : m * (a * ((1 + x) * (1 - r))) ≤ m * (b * ((1 + r) * (1 - x))) := by nlinarith
    exact le_of_mul_le_mul_left h' hm0

/-- **Corollary 4**, the inequality: for `[[p, q], [q, s]]` between `a` and `b`, `q²/s² ≤ (b-a)²/(4ab)`. -/
theorem hedge_bound {a b p q s : ℝ} (ha : 0 < a) (hsa : a ≤ s) (hsb : s ≤ b)
    (h1 : q ^ 2 ≤ (b - p) * (b - s)) (h2 : q ^ 2 ≤ (p - a) * (s - a)) :
    4 * (a * b) * q ^ 2 ≤ (b - a) ^ 2 * s ^ 2 := by
  have hb : 0 < b := by linarith
  have hq : q ^ 2 ≤ (b - s) * (s - a) := by
    rcases le_total (p + s) (a + b) with h | h
    · exact h2.trans (mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hsa))
    · calc q ^ 2 ≤ (b - p) * (b - s) := h1
        _ ≤ (s - a) * (b - s) := mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hsb)
        _ = (b - s) * (s - a) := by ring
  have h4 := mul_le_mul_of_nonneg_left hq (show (0 : ℝ) ≤ 4 * (a * b) by positivity)
  nlinarith [sq_nonneg ((a + b) * s - 2 * (a * b))]

end LongRun
