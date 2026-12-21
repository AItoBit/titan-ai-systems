import Std

/- Natural-number resource equations. These are capacity bounds, not measurements. Memory outside the pool and transient allocations are additive assumptions. A two-worker counterexample tests load ordering.
37 https://github.com/ai-dynamo/dynamo/issues/20652
53 https://github.com/sgl-project/sglang/issues/58443
74 https://github.com/flashinfer-ai/flashinfer/issues/10904
97 https://github.com/ai-dynamo/dynamo/issues/20313
143 https://github.com/sgl-project/sglang/issues/57332
217 https://github.com/ai-dynamo/dynamo/issues/19710
304 https://github.com/vllm-project/vllm/issues/73857
8 https://github.com/sgl-project/sglang/issues/58576
34 https://github.com/vllm-project/vllm/issues/74659
559 https://github.com/sgl-project/sglang/issues/54161
424 https://github.com/vllm-project/vllm/issues/73317
-/
namespace Titan.ServingBudget

def remaining (cap prompt : Nat) := cap - prompt

theorem expanded (cap raw actual : Nat) (fits : raw ≤ cap) (growth : raw < actual) :
    cap < actual + remaining cap raw := by unfold remaining; omega

theorem exact_budget (cap actual : Nat) :
    actual + remaining cap actual ≤ cap ↔ actual ≤ cap := by
  unfold remaining
  omega

def parseLength (x : Int) := if x < 0 then none else some x.toNat
theorem reject_negative (x : Int) (h : x < 0) : parseLength x = none := if_pos h

theorem hidden_scale (estimated available : Nat) (hidden : available < estimated + 2048)
    (accepted : estimated ≤ available) : available - estimated < 2048 := by omega

theorem peak (cap fixed transient kv : Nat) (fit : fixed + transient ≤ cap) :
    fixed + transient + kv ≤ cap ↔ kv ≤ cap - fixed - transient := by omega

theorem oversubscription (cap fixed transient : Nat) (fit : fixed ≤ cap) (h : transient > 0) :
    fixed + transient + (cap - fixed) > cap := by omega

theorem window (target windowSize bytes : Nat) (h : windowSize < target) (pos : 0 < bytes) :
    windowSize * bytes < target * bytes := Nat.mul_lt_mul_of_pos_right h pos

def load (active tokens : Nat) := active + tokens
example : (1 : Nat) < 2 ∧ load 1 200 > load 2 0 := by decide

theorem queue_latency (queued service slo : Nat) (ok : service ≤ slo) :
    slo < queued + service ↔ slo - service < queued := by omega

end Titan.ServingBudget
