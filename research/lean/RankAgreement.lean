import Std

/- One completed collective at a time. Compare all byte buffers to rank zero and prove equivalence to pairwise agreement for arbitrary rank counts. The packed-value witness and batch-order counterexample distinguish three separate guarantees.
251 https://github.com/NVIDIA/nccl/issues/2614
281 https://github.com/NVIDIA/nccl/issues/2588
441 https://github.com/NVIDIA/cutlass/issues/3673
413 https://github.com/sgl-project/sglang/issues/55820
-/
namespace Titan.RankAgreement

abbrev Buffer := List UInt8

def agrees (ref : Buffer) (others : List Buffer) : Bool :=
  others.all (fun b => decide (b = ref))

theorem comparator (ref : Buffer) (others : List Buffer) :
    agrees ref others = true ↔
      ∀ a ∈ ref :: others, ∀ b ∈ ref :: others, a = b := by
  simp only [agrees, List.all_eq_true, decide_eq_true_eq]
  constructor
  · intro h
    have same : ∀ a ∈ ref :: others, a = ref := by
      intro a ha
      rcases List.mem_cons.mp ha with e | e
      · exact e
      · exact h a e
    intro a ha b hb
    exact (same a ha).trans (same b hb).symm
  · intro h a ha
    exact h a (List.mem_cons.mpr (.inr ha)) ref (by simp)

theorem expected (ref target : Buffer) (others : List Buffer) :
    (agrees ref others = true ∧ ref = target) ↔
      ∀ b ∈ ref :: others, b = target := by
  rw [comparator]
  constructor
  · rintro ⟨eq,h⟩ b hb
    exact (eq b hb ref (by simp)).trans h
  · intro h
    exact ⟨fun a ha b hb => (h a ha).trans (h b hb).symm, h ref (by simp)⟩

def observed : Buffer := [0x45,0x3c,0x00,0x3c]
def control : Buffer := [0x82,0x3f,0x80,0x3f]
example : agrees observed [observed,observed] = true ∧ observed ≠ control := by decide

def batchOutput (order : Bool) (_run : Nat) := if order then observed else control
theorem repeatable (order : Bool) (a b : Nat) : batchOutput order a = batchOutput order b := rfl
example : batchOutput true 0 ≠ batchOutput false 0 := by decide

end Titan.RankAgreement
