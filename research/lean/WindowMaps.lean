import Std

/- Reference address formulas for dense logical storage, not TPU physical addressing. Pinned slices motivate row and column offsets. Crop and pad use the lower midpoint. Cost comparison assumes one stored element per splat.
324 https://github.com/jax-ml/jax/issues/43075
369 https://github.com/jax-ml/jax/issues/43070
384 https://github.com/jax-ml/jax/issues/43068
294 https://github.com/jax-ml/jax/issues/43079
234 https://github.com/jax-ml/jax/issues/43083
264 https://github.com/jax-ml/jax/issues/43081
249 https://github.com/jax-ml/jax/issues/43082
279 https://github.com/jax-ml/jax/issues/43080
378 https://github.com/llvm/llvm-project/issues/251861
88 https://github.com/apache/tvm/issues/21169
118 https://github.com/apache/tvm/issues/21167
508 https://github.com/apache/tvm/issues/20971
549 https://github.com/iree-org/iree/issues/25062
246 https://github.com/NVIDIA/cutlass/issues/3936
280 https://github.com/Dao-AILab/flash-attention/issues/2793
-/
namespace Titan.WindowMaps

def addr (plane row col : Nat) := plane * (16 * 128) + row * 128 + col
theorem injective (p r c p' r' c' : Nat) (hr : r < 16) (hr' : r' < 16)
    (hc : c < 128) (hc' : c' < 128) :
    addr p r c = addr p' r' c' ↔ p = p' ∧ r = r' ∧ c = c' := by
  unfold addr
  omega

theorem block (r c : Nat) : addr 0 (r+8) c = addr 0 r c + 1024 := by
  unfold addr
  omega

theorem vector16 (row col : Nat) :
    (2 * addr 0 row col) % 16 = 0 ↔ col % 8 = 0 := by
  unfold addr
  omega

theorem v128 (i : Nat) (h : i ≠ 0) : i * 32 ≠ i * 16 := by omega

def slice (start step i : Nat) := start + step*i
theorem compose (a b s t i : Nat) :
    slice a s (slice b t i) = slice (a+s*b) (s*t) i := by
  simp [slice, Nat.mul_add, Nat.mul_assoc, Nat.add_assoc]

theorem center (src dst : Nat) (h : dst ≤ src) :
    let l := (src-dst)/2
    l + dst ≤ src ∧ src - (l+dst) ≤ l+1 ∧ l ≤ src-(l+dst) := by
  dsimp only
  omega

theorem packed (a b : Nat) (i : Nat) (h : i < b) :
    a ≤ a+i ∧ a+i < a+b := by omega

theorem compact (n width : Nat) (h : 1 < n) (hw : 0 < width) :
    width < n * width := by
  simpa using Nat.mul_lt_mul_of_pos_right h hw

end Titan.WindowMaps
