from experiment import LM, torch, vx, vy, loss, vocab

for n in (2,4,8):
    torch.manual_seed(11)
    model = LM(n)
    x = vx[:8]
    altered = x.clone()
    altered[:,16:] = (altered[:,16:]+1)%len(vocab)
    logits, aux, shares = model(x)
    torch.testing.assert_close(logits[:,:16], model(altered)[0][:,:16], atol=1e-6, rtol=0)
    torch.testing.assert_close(shares.sum(), torch.tensor(1.))
    (loss(logits,vy[:8])+.1*aux).backward()
    assert model.router.weight.grad.norm() > 0
    assert model.att.in_proj_weight.grad.norm() > 0
    print(n, 'OK')
