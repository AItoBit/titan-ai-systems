import Std

/- Model the 4N by 128 to N by 128 bitcast under an explicit low-byte-first convention. Prove the word range, recover every byte, and count bytes. This does not establish zero-copy execution.
532 https://github.com/jax-ml/jax/issues/42830
-/
namespace Titan.PackedBytes

def word (a b c d : Nat) := a + 256*(b + 256*(c + 256*d))
def unpack (w : Nat) := (w % 256, (w/256)%256, (w/65536)%256, w/16777216)

theorem roundtrip (a b c d : Nat) (ha : a < 256) (hb : b < 256)
    (hc : c < 256) (hd : d < 256) :
    word a b c d < 4294967296 ∧ unpack (word a b c d) = (a,b,c,d) := by
  simp only [word,unpack,Prod.mk.injEq]
  omega

theorem onto (w : Nat) (hw : w < 4294967296) :
    ∃ a b c d, a < 256 ∧ b < 256 ∧ c < 256 ∧ d < 256 ∧ word a b c d = w := by
  refine ⟨w%256,(w/256)%256,(w/65536)%256,w/16777216,?_⟩
  unfold word
  omega

theorem row (r n : Nat) (h : r < 4*n) :
    r/4 < n ∧ r%4 < 4 ∧ 4*(r/4)+r%4 = r := by omega

theorem byte_count (n : Nat) : (4*n)*128 = (n*128)*4 := by omega
example : (4 * 65536 * 128 : Nat) = 32 * 1024 * 1024 := by decide
example : word 0x78 0x56 0x34 0x12 = 0x12345678 := by decide

end Titan.PackedBytes
