import Std

/- The input alphabet distinguishes parameter opens, closes and ordinary data. A balanced payload can contain literal nested blocks. Verify exact recovery of the payload and untouched suffix. Lexing and genuinely unbalanced literals are outside scope.
367 https://github.com/ai-dynamo/dynamo/issues/19076
-/
namespace Titan.NestedFields

inductive Mark where
  | start | stop | data (n : Nat)
  deriving DecidableEq

open Mark

def scan : Nat → List Mark → Option (List Mark × List Mark)
  | _, [] => none
  | 0, stop :: rest => some ([],rest)
  | d+1, stop :: rest => (scan d rest).map fun p => (stop :: p.1,p.2)
  | d, start :: rest => (scan (d+1) rest).map fun p => (start :: p.1,p.2)
  | d, data n :: rest => (scan d rest).map fun p => (data n :: p.1,p.2)

inductive Balanced : List Mark → Prop where
  | empty : Balanced []
  | plain (n : Nat) {xs} : Balanced xs → Balanced (data n :: xs)
  | nest {xs ys} : Balanced xs → Balanced ys → Balanced (start :: (xs ++ stop :: ys))

theorem prepend {xs : List Mark} (h : Balanced xs) (d : Nat)
    (tail body rest : List Mark) (ok : scan d tail = some (body,rest)) :
    scan d (xs ++ tail) = some (xs ++ body,rest) := by
  induction h generalizing d tail body with
  | empty => exact ok
  | plain n h ih =>
    simp only [List.cons_append,scan,ih d tail body ok,Option.map_some]
  | @nest xs ys hx hy ihx ihy =>
    have inner : scan (d+1) (stop :: (ys ++ tail)) =
        some (stop :: (ys ++ body),rest) := by
      rw [scan,ihy d tail body ok]
      rfl
    have mid := ihx (d+1) _ _ inner
    simp only [List.cons_append,List.append_assoc,scan,mid,Option.map_some]

theorem roundtrip {xs : List Mark} (h : Balanced xs) (rest : List Mark) :
    scan 0 (xs ++ stop :: rest) = some (xs,rest) := by
  simpa using prepend h 0 (stop :: rest) [] rest (by rfl)

example : scan 0 [start,data 1,stop,data 2,stop,data 3] =
    some ([start,data 1,stop,data 2],[data 3]) := by decide

end Titan.NestedFields
