import Std

/- Zero-based inclusive lower triangle. Prove a bijection between valid row-column coordinates and a contiguous buffer without padding. This checks enumeration, not a particular compiler lowering.
255 https://github.com/openxla/stablehlo/issues/2667
-/
namespace Titan.TriangularScan

def start : Nat → Nat
  | 0 => 0
  | n+1 => start n + (n+1)

theorem size (n : Nat) : 2 * start n = n * (n+1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [start, Nat.mul_add, ih, Nat.mul_succ (n+1) (n+1), Nat.succ_mul n (n+1)]
    omega

theorem mono (i n : Nat) (h : i ≤ n) : start i ≤ start n := by
  induction n with
  | zero =>
    have : i = 0 := by omega
    subst i
    exact Nat.le_refl _
  | succ n ih =>
    by_cases e : i = n+1
    · subst i
      exact Nat.le_refl _
    · have prev := ih (by omega)
      rw [start]
      omega

theorem separates (i j k : Nat) (hj : j ≤ i) (h : i < k) :
    start i + j < start k := by
  have bound := mono (i+1) k h
  rw [start] at bound
  omega

theorem unique (i j k l : Nat) (a : j ≤ i) (b : l ≤ k)
    (same : start i + j = start k + l) : i = k ∧ j = l := by
  have eq : i = k := by
    rcases Nat.lt_trichotomy i k with lt | eq | gt
    · have := separates i j k a lt
      omega
    · exact eq
    · have := separates k l i b gt
      omega
  subst k
  omega

theorem covers (n p : Nat) (h : p < start n) :
    ∃ i j, i < n ∧ j ≤ i ∧ start i + j = p := by
  induction n with
  | zero => simp [start] at h
  | succ n ih =>
    by_cases old : p < start n
    · obtain ⟨i,j,hi,hj,e⟩ := ih old
      exact ⟨i,j,by omega,hj,e⟩
    · rw [start] at h
      exact ⟨n,p-start n,by omega,by omega,by omega⟩

end Titan.TriangularScan
