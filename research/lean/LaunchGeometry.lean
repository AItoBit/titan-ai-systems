import Std

/- Arithmetic contracts for scheduling and layout. The packing theorem assumes two unsigned 16-bit fields. Subgroup checks model lane numbering only. Positive radix is a precondition for index decomposition.
293 https://github.com/sgl-project/sglang/issues/56697
325 https://github.com/Dao-AILab/flash-attention/issues/2760
38 https://github.com/sgl-project/sglang/issues/58514
357 https://github.com/iree-org/iree/issues/25248
389 https://github.com/flashinfer-ai/flashinfer/issues/10621
415 https://github.com/Dao-AILab/flash-attention/issues/2677
509 https://github.com/flashinfer-ai/flashinfer/issues/10508
447 https://github.com/iree-org/iree/issues/25118
558 https://github.com/NVIDIA/cutlass/issues/3518
-/
namespace Titan.LaunchGeometry

def gridY (elements : Nat) := (elements + 1023) / 1024
theorem fits (elements : Nat) : gridY elements ≤ 65535 ↔ elements ≤ 67107840 := by
  unfold gridY
  omega
example : gridY (65536 * 8 * 128) = 65536 ∧ gridY (32768 * 16 * 128) = 65536 := by decide

def pack (splits idx : Nat) := splits * 65536 + idx
theorem unpack (s i : Nat) (h : i < 65536) :
    pack s i / 65536 = s ∧ pack s i % 65536 = i := by
  unfold pack
  omega

theorem packed_disagreement (s i : Nat) (h : 0 < s) : i < pack s i := by
  unfold pack
  omega

theorem wave_mismatch (lane : Nat) (lo : 32 ≤ lane) (hi : lane < 64) :
    lane % 64 ≠ lane % 32 := by omega

theorem head_gap (h : Nat) (lo : 64 < h) (hi : h < 128) :
    ¬ (h ≤ 64 ∨ 128 ≤ h) := by omega

theorem f32_stride (s : Nat) : (4*s) % 16 = 0 ↔ s % 4 = 0 := by omega

def splitIndex (x radix : Nat) : Option (Nat × Nat) :=
  if radix = 0 then none else some (x / radix, x % radix)
theorem no_zero_batch (x : Nat) : splitIndex x 0 = none := rfl
theorem reconstruct (x d : Nat) (hd : 0 < d) :
    ∃ q r, splitIndex x d = some (q,r) ∧ r < d ∧ d*q+r = x := by
  exact ⟨x/d,x%d,if_neg (Nat.ne_of_gt hd),Nat.mod_lt x hd,Nat.div_add_mod x d⟩

theorem int4_offset (x : Int) :
    2 * (x / 2) + x % 2 = x ∧ 0 ≤ x % 2 ∧ x % 2 < 2 := by omega
example : ((-3 : Int) / 2, (-3 : Int) % 2) = (-2,1) := by decide

end Titan.LaunchGeometry
