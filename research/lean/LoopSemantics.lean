import Std

/- Compute both 4x4 traversal orders directly. Model condition-side reassignment, a pure hoisted addition and a dot accumulator reset. The iter_args example checks the returned value on both branches. SSA dominance still requires an IR verifier.
483 https://github.com/llvm/llvm-project/issues/251403
466 https://github.com/triton-lang/triton/issues/12762
423 https://github.com/llvm/llvm-project/issues/251812
527 https://github.com/llvm/llvm-project/issues/251400
91 https://github.com/triton-lang/triton/issues/13214
-/
namespace Titan.LoopSemantics

def original := (List.range 4).flatMap fun i =>
  (List.range 4).map fun j => (i,j)

def tiled := (List.range 2).flatMap fun bi =>
  (List.range 2).flatMap fun bj =>
    (List.range 2).flatMap fun di =>
      (List.range 2).map fun dj => (2*bi+di,2*bj+dj)

def run (points : List (Nat × Nat)) :=
  points.foldl (fun acc p => 10*acc + p.1 + p.2) 0

theorem affine_witness :
    run original = 123123423453456 ∧ run tiled = 112233423344556 := by decide

def countUp (limit : Nat) : Nat → Nat → Nat
  | 0, i => i
  | fuel+1, i => if i+1 < limit then countUp limit fuel (i+1) else i+1

theorem exits (n fuel i : Nat) (lo : i < n) (enough : n ≤ i+fuel) :
    countUp n fuel i = n := by
  induction fuel generalizing i with
  | zero => omega
  | succ f ih =>
    rw [countUp]
    split
    · exact ih (i+1) (by omega) (by omega)
    · omega

example : countUp 0 1 0 = 1 := by decide

def calls (n x y : Nat) := (List.range n).map fun _ => (x+y) % (2^32)
theorem hoist (n x y : Nat) :
    calls n x y = List.replicate n ((x+y) % (2^32)) := by
  unfold calls
  generalize he : List.range n = xs
  have len : xs.length = n := by rw [← he, List.length_range]
  clear he
  subst n
  induction xs with
  | nil => rfl
  | cons a xs ih => simp [List.replicate_succ, ih]

def inner (enabled : Bool) :=
  (List.range 4).foldl (fun (s : Nat × List Nat) _ =>
    (s.1+1, if enabled then s.1 :: s.2 else s.2)) (0,[])
example : (inner true).1 = 4 ∧ (inner false).1 = 4 := by decide

def reset (c : Bool) (x dot : Int) := (if c then 0 else x) + dot
theorem reset_before_dot (x dot : Int) : reset true x dot = dot := by simp [reset]

end Titan.LoopSemantics
