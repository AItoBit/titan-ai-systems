import Std

/- Units are 2^-40 above 1. The spacings in [1,2) are 2^-23, 2^-7 and 2^-10. Both inputs are exactly representable in binary64. No floating-point primitives are used.
467 https://github.com/openxla/xla/issues/54185
-/
namespace Titan.DyadicRounding

def nearest (x step : Nat) : Nat :=
  let q := x / step
  let r := x % step
  if 2*r < step ∨ (2*r = step ∧ q % 2 = 0) then q*step else (q+1)*step

def viaF32 (x step : Nat) := nearest (nearest x (2^17)) step

theorem bf16 :
    nearest (2^32 + 1) (2^33) = 2^33 ∧ viaF32 (2^32 + 1) (2^33) = 0 := by
  decide

theorem f16 :
    nearest (2^29 + 1) (2^30) = 2^30 ∧ viaF32 (2^29 + 1) (2^30) = 0 := by
  decide

theorem midpoint_band (d : Nat) (lo : 0 < d) (hi : d < 65536) :
    nearest (4294967296 + d) 8589934592 = 8589934592 ∧
    viaF32 (4294967296 + d) 8589934592 = 0 := by
  have mid : nearest (4294967296 + d) 131072 = 4294967296 := by
    unfold nearest
    dsimp only
    split <;> omega
  unfold viaF32
  rw [show (2:Nat)^17 = 131072 by decide, mid]
  constructor
  · unfold nearest
    dsimp only
    split <;> omega
  · decide

end Titan.DyadicRounding
