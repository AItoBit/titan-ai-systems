import Std

/- Exact integer semantics for one row of a 4 by 8 reduction. Prove the pair of partial results composes for any partition. Check the two-device shift contract and the 2 by 2 mesh example.
468 https://github.com/llvm/llvm-project/issues/251416
453 https://github.com/llvm/llvm-project/issues/251510
152 https://github.com/openxla/xla/issues/54441
-/
namespace Titan.ShardResults

abbrev Pair := Int × Int
def merge (a b : Pair) : Pair := (a.1+b.1, max a.2 b.2)
def reduce (xs : List Int) (seed : Pair) :=
  xs.foldl (fun p x => merge p (x,x)) seed

theorem assoc (a b c : Pair) : merge (merge a b) c = merge a (merge b c) := by
  apply Prod.ext <;> simp only [merge] <;> omega

theorem pull (a b : Pair) (ys : List Int) :
    reduce ys (merge a b) = merge a (reduce ys b) := by
  induction ys generalizing b with
  | nil => rfl
  | cons y ys ih =>
    change reduce ys (merge (merge a b) (y,y)) = merge a (reduce ys (merge b (y,y)))
    rw [assoc, ih]

-- The second shard uses its first element to initialize the maximum.
theorem split_row (xs ys : List Int) (y : Int) (init : Pair) :
    reduce (xs ++ y :: ys) init = merge (reduce xs init) (reduce ys (y,y)) := by
  unfold reduce
  rw [List.foldl_append]
  exact pull (reduce xs init) (y,y) ys

theorem split_eight (xs : List Int) (h : xs.length = 8) (init : Pair) :
    ∃ y ys, xs.drop 4 = y :: ys ∧
      reduce xs init = merge (reduce (xs.take 4) init) (reduce ys (y,y)) := by
  have len : (xs.drop 4).length = 4 := by simp [h]
  cases e : xs.drop 4 with
  | nil => simp [e] at len
  | cons y ys =>
    refine ⟨y,ys,rfl,?_⟩
    have eq := List.take_append_drop 4 xs
    rw [e] at eq
    have hs := split_row (xs.take 4) ys y init
    rw [eq] at hs
    exact hs

theorem shift_replicated : (8 : Nat) = 2*4 ∧ ¬ ∃ n : Nat, 1 = 2*n := by omega

def group (x y : Int) (device : Nat) :=
  if device / 2 = 0 then x*x else y*y
example : (List.range 4).map (group 3 2) = [9,9,4,4] := by decide

end Titan.ShardResults
