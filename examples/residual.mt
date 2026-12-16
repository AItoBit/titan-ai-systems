@kernel
def residual(X: ptr<f32>, Skip: ptr<f32>, Bias: ptr<f32>, Out: ptr<f32>, N: i32):
    pid = program_id(0)
    offset = pid * BLOCK + arange(0, BLOCK)
    mask = offset < N
    x = load(X + offset, mask)
    s = load(Skip + offset, mask)
    b = load(Bias + offset, mask)
    y = max(x + b, constant(0.0))
    store(Out + offset, y + s, mask)
