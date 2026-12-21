import Std

/- Abstract necessary conditions for all-participant barriers and request completion. Assumes blocked workers keep their slots and replay requires an atomic reservation. No hardware liveness claim.
15 https://github.com/openxla/stablehlo/issues/3020
35 https://github.com/NVIDIA/TensorRT-LLM/issues/21826
455 https://github.com/NVIDIA/TensorRT-LLM/issues/17095
556 https://github.com/vllm-project/vllm/issues/72947
-/
namespace Titan.Scheduling

theorem barrier_stall (participants capacity running : Nat)
    (over : capacity < participants) (bound : running ≤ capacity) :
    running ≠ participants := by omega

def replay (pending budget : Nat) :=
  if pending ≤ budget then 0 else pending

def repeatReplay (budget pending : Nat) : Nat → Nat
  | 0 => pending
  | n+1 => replay (repeatReplay budget pending n) budget

theorem stuck (pending budget : Nat) (over : budget < pending) (n : Nat) :
    repeatReplay budget pending n = pending := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [repeatReplay, ih]
    exact if_neg (Nat.not_le_of_lt over)

theorem chunk_progress (pending budget : Nat) (hp : 0 < pending) (hb : 0 < budget) :
    pending - min pending budget < pending := by omega

theorem collective_mismatch (a b : Nat) (h : a < b) :
    ∃ round : Nat, round < b ∧ ¬ round < a := ⟨a,h, Nat.lt_irrefl a⟩

theorem missing_samples (n : Nat) (h : 1 < n) :
    n - 1 > 0 := by omega

end Titan.Scheduling
