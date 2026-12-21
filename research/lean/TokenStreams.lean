import Std

/- Abstract parser on pre-tokenized events. End markers are authoritative. Payload conservation does not imply byte-level tokenizer correctness or latency guarantees. Metadata follows its item through permutations.
4 https://github.com/vllm-project/vllm/issues/74696
7 https://github.com/ai-dynamo/dynamo/issues/20943
307 https://github.com/ai-dynamo/dynamo/issues/19328
409 https://github.com/vllm-project/vllm/issues/73328
410 https://github.com/NVIDIA/TensorRT-LLM/issues/17437
262 https://github.com/ai-dynamo/dynamo/issues/19637
442 https://github.com/ai-dynamo/dynamo/issues/17769
382 https://github.com/ai-dynamo/dynamo/issues/19073
335 https://github.com/NVIDIA/TensorRT-LLM/issues/18892
542 https://github.com/vllm-project/vllm/issues/72991
500 https://github.com/NVIDIA/TensorRT-LLM/issues/16377
124 https://github.com/vllm-project/vllm/issues/74385
352 https://github.com/ai-dynamo/dynamo/issues/19120
157 https://github.com/ai-dynamo/dynamo/issues/19890
485 https://github.com/NVIDIA/TensorRT-LLM/issues/16459
-/
namespace Titan.TokenStreams

inductive Event where
  | start | stop | payload (id : Nat)

def step : Bool → Event → Bool
  | _, .start => true
  | _, .stop => false
  | mode, .payload _ => mode

theorem boundary (a b : List Event) (s : Bool) :
    (a ++ b).foldl step s = b.foldl step (a.foldl step s) := by
  simp [List.foldl_append]

theorem after_stop (s : Bool) (x : Nat) :
    step (step s .stop) (.payload x) = false := rfl

def emit : Event → List Nat
  | .payload i => [i]
  | _ => []

theorem control_free (xs : List Event) :
    (Event.start :: xs ++ [Event.stop]).flatMap emit = xs.flatMap emit := by
  simp [emit]

def dispatch (tools : Bool) (ids : List Nat) : List Nat × List Nat :=
  if tools then ([],ids) else (ids,[])

theorem lossless (tools : Bool) (xs : List Nat) :
    (dispatch tools xs).1 ++ (dispatch tools xs).2 = xs := by
  cases tools <;> simp [dispatch]

theorem speculative (xs : List Nat) (k : Nat) :
    xs.take k ++ xs.drop k = xs := List.take_append_drop k xs

theorem permitted (allowed : Nat → Bool) (draft : List Nat) (x : Nat)
    (h : x ∈ draft.filter allowed) : allowed x = true := (List.mem_filter.mp h).2

def stream (arg : List Nat) := arg.map Event.payload
theorem immediate (x : Nat) (xs : List Nat) :
    (stream (x::xs)).head? = some (.payload x) := rfl

theorem suffix_length (a b c : List Nat) :
    (a ++ b ++ c).length = a.length + b.length + c.length := by simp [Nat.add_assoc]

theorem preserve (items : List (Nat × Nat)) :
    items.reverse.map Prod.snd = (items.map Prod.snd).reverse := by simp

end Titan.TokenStreams
