import Std

/- Each case uses the byte widths and dimensions in the report. Format equality includes a dtype tag. The LL128 counts cover only the two named buffers, excluding allocator overhead.
308 https://github.com/sgl-project/sglang/issues/56528
194 https://github.com/flashinfer-ai/flashinfer/issues/10803
41 https://github.com/NVIDIA/nccl/issues/2708
-/
namespace Titan.StorageAccounting

inductive Format where
  | fp16 | bf16
  deriving DecidableEq

def bytes : Format → Nat
  | .fp16 => 2
  | .bf16 => 2

def slot (t : Format) := 18 * (3*6144*2 + 16*128*128*bytes t)
def signature (t : Format) := (slot t,t)

theorem collision : slot .fp16 = 10100736 ∧ slot .bf16 = 10100736 ∧
    signature .fp16 ≠ signature .bf16 := by decide

theorem typed (a b : Format) : signature a = signature b ↔ a = b := by
  constructor
  · intro h
    exact congrArg Prod.snd h
  · rintro rfl
    rfl

-- Each 16-channel group takes 8 packed bytes and one scale byte.
def rowBytes (groups rope : Nat) := groups * 8 + groups + rope
example : rowBytes (512/16) 64 = 352 ∧ 2048 * rowBytes (512/16) 64 = 720896 := by decide

theorem stride (row offset : Nat) (h : offset < 352) :
    (352 * row + offset) / 352 = row ∧ (352 * row + offset) % 352 = offset := by omega

def llMiB (ring tree : Nat) (enabled : Bool) :=
  if enabled then 2 * ring + 12 * tree else 0
theorem saved (ring tree : Nat) :
    llMiB ring tree true - llMiB ring tree false = 2*ring + 12*tree := by
  simp [llMiB]
example : llMiB 1 1 true = 14 ∧ llMiB 8 8 true = 112 := by decide

end Titan.StorageAccounting
