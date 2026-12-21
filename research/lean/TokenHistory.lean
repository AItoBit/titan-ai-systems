import Std

/- Model one equal-rank merge round on an odd run of identical bytes. Token lengths are symbolic, not vocabulary IDs. Show exactly when substituting a prompt token leaves generated-token counts unchanged.
439 https://github.com/vllm-project/vllm/issues/73240
158 https://github.com/sgl-project/sglang/issues/57157
-/
namespace Titan.TokenHistory

def left (n : Nat) := List.replicate n (2 : Nat) ++ [1]
def right (n : Nat) := (1 : Nat) :: List.replicate n 2

theorem repeated (n : Nat) : (List.replicate n (2 : Nat)).sum = 2*n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ,List.sum_cons,ih]
    omega

theorem equal_bytes (n : Nat) :
    (left n).sum = 2*n+1 ∧ (right n).sum = 2*n+1 := by
  simp [left,right,Nat.mul_comm,Nat.add_comm]

theorem different (n : Nat) (h : 0 < n) : left n ≠ right n := by
  cases n with
  | zero => omega
  | succ k =>
    intro eq
    have heads := congrArg List.head? eq
    simp [left,right,List.replicate_succ] at heads

example : (left 250).sum = 501 ∧ (right 250).sum = 501 ∧ left 250 ≠ right 250 :=
  ⟨(equal_bytes 250).1,(equal_bytes 250).2,different 250 (by decide)⟩

def update (hist : Nat → Nat) (token query : Nat) :=
  hist query + if query = token then 1 else 0

theorem exact (hist : Nat → Nat) (prompt generated : Nat) :
    update hist prompt = update hist generated ↔ prompt = generated := by
  constructor
  · intro eq
    by_cases h : prompt = generated
    · exact h
    · have bad := congrFun eq prompt
      simp [update,h] at bad
  · rintro rfl
    rfl

theorem first (prompt generated : Nat) (h : prompt ≠ generated) :
    update (fun _ => 0) prompt generated = 0 ∧
    update (fun _ => 0) generated generated = 1 := by
  simp [update,Ne.symm h]

end Titan.TokenHistory
