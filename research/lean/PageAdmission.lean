import Std

/- The startup test charges each request separately using a positive page size. The retraction model releases pages only after completion and a successful recovery path, choosing replay for split storage and snapshots for native storage.
50 https://github.com/NVIDIA/TensorRT-LLM/issues/21470
173 https://github.com/sgl-project/sglang/issues/57152
-/
namespace Titan.PageAdmission

def pages (n size : Nat) := (n + size - 1) / size

theorem fits (n size cap : Nat) (hs : 0 < size) :
    pages n size ≤ cap ↔ n ≤ cap * size := by
  unfold pages
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hs, Nat.succ_mul]
  omega

def charge (size reserve : Nat) (requests : List Nat) :=
  (requests.map (fun n => pages n size + reserve)).sum

theorem covers (size reserve : Nat) (xs : List Nat) (h : 0 < size) :
    xs.sum + xs.length * (reserve*size) ≤ charge size reserve xs * size := by
  induction xs with
  | nil => simp [charge]
  | cons x xs ih =>
    have bound := (fits x size (pages x size) h).mp (Nat.le_refl _)
    have step : charge size reserve (x::xs) = pages x size + reserve + charge size reserve xs := by
      simp [charge]
    rw [step,List.sum_cons,List.length_cons,Nat.succ_mul,Nat.add_mul,Nat.add_mul]
    omega

example : pages 8192 64 = 128 ∧ charge 64 1 [4097,4095] = 131 := by decide

inductive Pool where
  | native | split

def release (pool : Pool) (done replay snapshot : Bool) (held : Nat) :=
  if done && (match pool with | .native => snapshot | .split => replay) then held else 0

theorem pending (p : Pool) (r s : Bool) (held : Nat) :
    release p false r s held = 0 := rfl
theorem split_replay (s : Bool) (held : Nat) :
    release .split true true s held = held := rfl
theorem native_snapshot (r : Bool) (held : Nat) :
    release .native true r true held = held := rfl

end Titan.PageAdmission
