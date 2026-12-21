import Std

/- Pointwise integer semantics. Model a 16 by 128 output split at row 8, a post-kernel increment, and a copied 8 by 128 updated buffer. Stale data is an explicit hypothesis, not an asserted hardware cause.
399 https://github.com/jax-ml/jax/issues/43067
414 https://github.com/jax-ml/jax/issues/43065
-/
namespace Titan.VmemReadback

abbrev Matrix := Nat → Nat → Int

def update (x : Matrix) (d : Int) : Matrix := fun r c => x r c + d
def readback (first second : Matrix) : Matrix :=
  fun r c => if r < 8 then first r c else second r c

theorem full (x : Matrix) :
    update (readback (update x 2) (update x 2)) 1 = update x 3 := by
  funext r c
  simp [update,readback,Int.add_assoc]

theorem stale_rows (x : Matrix) (r c : Nat) (post : Int) :
    update (readback (update x 2) x) post r c ≠ update (update x 2) post r c ↔
    8 ≤ r := by
  simp only [update,readback]
  split <;> omega

theorem bad_interval (r c : Nat) (hr : r < 16) (hc : c < 128) :
    8 ≤ r ↔ 1024 ≤ 128*r+c ∧ 128*r+c < 2048 := by omega

def copyAfter (x : Matrix) (finished : Bool) :=
  if finished then update x 4 else x

theorem visible (x : Matrix) (r c : Nat) (finished : Bool) :
    copyAfter x finished r c = x r c + 4 ↔ finished = true := by
  cases finished <;> simp [copyAfter,update] <;> omega

end Titan.VmemReadback
