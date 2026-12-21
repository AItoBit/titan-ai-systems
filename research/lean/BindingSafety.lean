import Std

/- Use a flat symbol environment with unique identifiers. Removing a name preserves all uses exactly when that name is unused. Separate witnesses check a converted while signature, a single-block region and typed assertion messages.
363 https://github.com/llvm/llvm-project/issues/251913
418 https://github.com/apache/tvm/issues/21027
563 https://github.com/iree-org/iree/issues/25061
153 https://github.com/llvm/llvm-project/issues/252333
243 https://github.com/llvm/llvm-project/issues/252080
287 https://github.com/openxla/xla/issues/54211
377 https://github.com/openxla/xla/issues/54205
-/
namespace Titan.BindingSafety

def resolved (defs uses : List Nat) := ∀ u ∈ uses, u ∈ defs
def eraseName (defs : List Nat) (x : Nat) := defs.filter fun d => decide (d ≠ x)

theorem erase_iff (defs uses : List Nat) (x : Nat) (h : resolved defs uses) :
    resolved (eraseName defs x) uses ↔ x ∉ uses := by
  constructor
  · intro ok hx
    have ne := (List.mem_filter.mp (ok x hx)).2
    exact (of_decide_eq_true ne) rfl
  · intro absent u hu
    apply List.mem_filter.mpr
    exact ⟨h u hu, decide_eq_true (fun eq => absent (eq ▸ hu))⟩

theorem returned_binding (defs uses : List Nat) (x : Nat) (h : resolved defs uses) :
    resolved (x :: defs) (x :: uses) := by
  intro u hu
  rcases List.mem_cons.mp hu with eq | old
  · exact List.mem_cons.mpr (.inl eq)
  · exact List.mem_cons.mpr (.inr (h u old))

inductive Ty where
  | flag | tensor | resource | size
  deriving DecidableEq

def convert : Ty → List Ty
  | .tensor => [.resource,.size]
  | t => [t]

def regions (args results : List Ty) := (args.flatMap convert,results.flatMap convert)
example : regions [.flag,.tensor] [.tensor] =
    ([.flag,.resource,.size],[.resource,.size]) := rfl
example : (regions [.flag,.tensor] [.tensor]).1 ≠
    (regions [.flag,.tensor] [.tensor]).2 := by decide

inductive Attr where
  | text (s : String)
  | other
def message : Attr → Option String
  | .text s => some s
  | .other => none
theorem typed (a : Attr) : message a ≠ none ↔ ∃ s, a = .text s := by
  cases a <;> simp [message]

theorem single_block (extra : Nat) : 1 + extra = 1 ↔ extra = 0 := by omega

end Titan.BindingSafety
