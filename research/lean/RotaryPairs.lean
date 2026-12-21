import Std

/- Use integer coefficients c,s with common scale d and c²+s²=d². Prove the scaled inverse and squared norm identities, both pairing schemes, and preservation of an unrotated suffix. No claim about floating-point error.
564 https://github.com/apache/tvm/issues/20967
-/
namespace Titan.RotaryPairs

abbrev Pair := Int × Int
def rotate (c s : Int) (p : Pair) : Pair :=
  (c*p.1 - s*p.2, s*p.1 + c*p.2)
def normSq (p : Pair) := p.1*p.1 + p.2*p.2

theorem norm (c s d : Int) (h : c*c+s*s=d*d) (p : Pair) :
    normSq (rotate c s p) = (d*d)*normSq p := by
  rw [← h]
  simp only [normSq,rotate]
  grind

theorem inverse (c s : Int) (p : Pair) :
    rotate c (-s) (rotate c s p) =
      ((c*c+s*s)*p.1,(c*c+s*s)*p.2) := by
  apply Prod.ext <;> simp only [rotate] <;> grind

def interleaved (ps : List Pair) := ps.flatMap fun p => [p.1,p.2]
def halves (ps : List Pair) := ps.map Prod.fst ++ ps.map Prod.snd
def decode (n : Nat) (xs : List Int) := (xs.take n).zip (xs.drop n)

theorem unpack (ps : List Pair) : decode ps.length (halves ps) = ps := by
  have paired : (ps.map Prod.fst).zip (ps.map Prod.snd) = ps := by
    induction ps with
    | nil => rfl
    | cons p ps ih => simp [ih]
  unfold decode halves
  have len : ps.length = (ps.map Prod.fst).length := by simp
  rw [len,List.take_left,List.drop_left]
  exact paired

theorem layout (c s : Int) (ps : List Pair) :
    interleaved ((decode ps.length (halves ps)).map (rotate c s)) =
      interleaved (ps.map (rotate c s)) := by rw [unpack]

theorem partial_head (c s : Int) (ps : List Pair) (tail : List Int) :
    (halves (ps.map (rotate c s)) ++ tail).drop (ps.length+ps.length) = tail := by
  have len : (halves (ps.map (rotate c s))).length = ps.length+ps.length := by
    simp [halves]
  rw [← len, List.drop_left]

example : interleaved ([(1,2),(3,4)].map (rotate 0 1)) = [-2,1,-4,3] := by decide
example : halves ([(1,3),(2,4)].map (rotate 0 1)) = [-3,-4,1,2] := by decide

end Titan.RotaryPairs
