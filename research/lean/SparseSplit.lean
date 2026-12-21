import Std

/- Both reports describe the same RFC. Partition a logical list into consecutive chunks using any widths, with the remaining suffix as the last chunk. Prove conservation including duplicate IDs, empty chunks, and arbitrary non-injective page tables.
40 https://github.com/Dao-AILab/flash-attention/issues/3320
55 https://github.com/Dao-AILab/flash-attention/issues/3316
-/
namespace Titan.SparseSplit

def chunks {α : Type} : List Nat → List α → List (List α)
  | [], xs => [xs]
  | w :: ws, xs => xs.take w :: chunks ws (xs.drop w)

theorem restore {α : Type} (ws : List Nat) (xs : List α) :
    (chunks ws xs).flatten = xs := by
  induction ws generalizing xs with
  | nil => simp [chunks]
  | cons w ws ih => simp [chunks, ih]

theorem translate (page : Nat → Nat) (ws xs : List Nat) :
    ((chunks ws xs).map (List.map page)).flatten = xs.map page := by
  induction ws generalizing xs with
  | nil => simp [chunks]
  | cons w ws ih =>
    simp only [chunks,List.map_cons,List.flatten_cons,ih]
    rw [← List.map_append,List.take_append_drop]

theorem count {α : Type} (ws : List Nat) (xs : List α) :
    (chunks ws xs).length = ws.length+1 := by
  induction ws generalizing xs with
  | nil => rfl
  | cons w ws ih => simp [chunks,ih]

example : chunks [2,0,3] [7,1,7,9] = [[7,1],[],[7,9],[]] := by decide

end Titan.SparseSplit
