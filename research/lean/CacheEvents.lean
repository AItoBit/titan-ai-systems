import Std

/- Model unique block presence per worker, not physical copy counts. Epoch, stage and derived tuning values are explicit key fields. A live window or checkpoint is required in addition to full KV. Transfer credit requires complete writes.
52 https://github.com/ai-dynamo/dynamo/issues/20589
232 https://github.com/ai-dynamo/dynamo/issues/19707
458 https://github.com/sgl-project/sglang/issues/55639
398 https://github.com/sgl-project/sglang/issues/56109
421 https://github.com/triton-lang/triton/issues/12765
359 https://github.com/flashinfer-ai/flashinfer/issues/10639
397 https://github.com/ai-dynamo/dynamo/issues/19023
528 https://github.com/vllm-project/vllm/issues/73014
142 https://github.com/ai-dynamo/dynamo/issues/20083
200 https://github.com/NVIDIA/TensorRT-LLM/issues/19853
98 https://github.com/sgl-project/sglang/issues/57725
-/
namespace Titan.CacheEvents

def fullStore (_present : Bool) := true
theorem idempotent (p : Bool) : fullStore (fullStore p) = fullStore p := rfl
example : (0 + 1 + 1 - 1 : Nat) ≠ 0 := by decide

def replay (onConnect live : Bool) := onConnect || live
theorem idle (onConnect : Bool) : replay onConnect false = onConnect := by
  cases onConnect <;> rfl

def remove (target groupId : Nat) (present : Bool) :=
  if groupId = target then false else present
theorem independent (p : Bool) : remove 0 3 p = p := by simp [remove]

def key (blockId epoch stage tuning : Nat) := (blockId, epoch, stage, tuning)
theorem isolated (b e s t e' s' t' : Nat) :
    key b e s t = key b e' s' t' ↔ e = e' ∧ s = s' ∧ t = t' := by
  simp [key]

theorem unbounded_keys (bound : Nat) :
    ∃ len, bound < len ∧ key 0 0 0 bound ≠ key 0 0 0 len := by
  exact ⟨bound+1, by omega, by simp [key]⟩

def flush (dirty : Bool) (localValue disk : Nat) := if dirty then localValue else disk
theorem clean (old newer : Nat) : flush false old newer = newer := rfl

def reusable (full aux : Nat) := min full aux
theorem overestimate (full aux : Nat) : reusable full aux < full ↔ aux < full := by
  unfold reusable
  omega

def credit (reported : Bool) (written required : Nat) :=
  reported && decide (written = required)
theorem reject_partial (written required : Nat) (h : written < required) :
    credit true written required = false := by simp [credit, Nat.ne_of_lt h]

end Titan.CacheEvents
