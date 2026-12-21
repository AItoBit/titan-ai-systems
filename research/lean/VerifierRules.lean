import Std

/- Necessary verifier conditions for selected lowering paths. Width 512 is an upper bound for the AVX512 examples, not a complete list of legal types. Integer comparisons explicitly choose signedness.
18 https://github.com/llvm/llvm-project/issues/252649
228 https://github.com/llvm/llvm-project/issues/252191
198 https://github.com/llvm/llvm-project/issues/252208
181 https://github.com/triton-lang/triton/issues/12998
196 https://github.com/triton-lang/triton/issues/12997
242 https://github.com/openxla/xla/issues/54215
317 https://github.com/openxla/xla/issues/54209
392 https://github.com/openxla/xla/issues/54203
407 https://github.com/openxla/xla/issues/54201
541 https://github.com/llvm/llvm-project/issues/251391
177 https://github.com/iree-org/iree/issues/25339
510 https://github.com/openxla/stablehlo/issues/2354
-/
namespace Titan.VerifierRules

inductive Operand where
  | immediate (v : Nat)
  | runtime

def legalMask (lanes bits : Nat) (rounding : Operand) : Prop :=
  lanes * bits = 512 ∧ ∃ v, rounding = .immediate v

theorem reject_runtime (l b : Nat) : ¬ legalMask l b .runtime := by
  rintro ⟨_,v,h⟩
  cases h

theorem reject_width (l b : Nat) (r : Operand) (h : 512 < l*b) :
    ¬ legalMask l b r := fun ok => (Nat.ne_of_gt h) ok.1
example : (512 : Nat) < 16 * 64 := by decide
example : ¬ ((64 : Nat) ≤ 32) := by decide

inductive Ty where
  | i32 | f16 | f32
  deriving DecidableEq

def floatOnly (t : Ty) := t = .f16 ∨ t = .f32
def accum (a b : Ty) := floatOnly a ∧ floatOnly b
example : ¬ floatOnly .i32 := by unfold floatOnly; decide
example : ¬ accum .f16 .i32 := by unfold accum floatOnly; decide

-- For nonnegative decimal space identifiers, check ASCII bytes before parsing.
def decimal (bytes : List Nat) := bytes != [] && bytes.all (fun c => decide (48 ≤ c ∧ c ≤ 57))
example : decimal [104,111,115,116] = false := by decide
example : decimal [49,50] = true := by decide

def checked {α : Type} (xs : List α) (expected : Nat) :=
  if xs.length = expected then xs.head? else none
theorem short {α : Type} (xs : List α) (n : Nat) (h : xs.length < n) :
    checked xs n = none := if_neg (Nat.ne_of_lt h)
example : checked ([] : List Nat) 0 = none := rfl

theorem erase_after_replacement (live replaced : Nat) (h : replaced ≤ live) :
    live - replaced = 0 ↔ live = replaced := by omega

def signed8 (n : Nat) : Int := if n < 128 then n else (n : Int) - 256
example : (255 : Nat) > 1 ∧ signed8 255 < signed8 1 := by decide

end Titan.VerifierRules
