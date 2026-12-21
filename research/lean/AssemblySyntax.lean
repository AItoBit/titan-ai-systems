import Std

/- Companion to https://github.com/openxla/stablehlo/pull/3102. Model the token spelling and quoted function-name examples plus the hex payload after lexical validation. Nibbles are Fin 16. No full MLIR parser claim.
375 https://github.com/openxla/stablehlo/issues/2543
390 https://github.com/openxla/stablehlo/issues/2542
405 https://github.com/openxla/stablehlo/issues/2538
-/
namespace Titan.AssemblySyntax

abbrev Digit := Fin 16

def pairs : List Digit → Option (List (Digit × Digit))
  | [] => some []
  | [_] => none
  | a::b::xs => (pairs xs).map (fun ps => (a,b)::ps)

def digits (xs : List (Digit × Digit)) := xs.flatMap fun p => [p.1,p.2]

theorem roundtrip (xs : List (Digit × Digit)) : pairs (digits xs) = some xs := by
  induction xs with
  | nil => rfl
  | cons p xs ih =>
    change (pairs (digits xs)).map (fun ps => (p.1,p.2)::ps) = _
    rw [ih]
    rfl

theorem byte_unique (a b c d : Digit)
    (h : 16*a.val+b.val = 16*c.val+d.val) : a = c ∧ b = d := by
  constructor <;> apply Fin.ext <;> omega

example : pairs [1,2,3] = none := rfl
def token (s : String) := s == "!stablehlo.token"
example : token "!stablehlo.token" = true ∧ token "token" = false := by decide

def quoted (name : List Char) := ['@','"'] ++ name ++ ['"']
theorem injective (x y : List Char) (h : quoted x = quoted y) : x = y := by
  simpa [quoted] using h

end Titan.AssemblySyntax
