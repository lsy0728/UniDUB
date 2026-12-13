"""All rates are fractions of expressions unless conditioned explicitly."""
import numpy as np


def div(a, b):
    return float(a / b) if b else np.nan


def metrics(q, h, p, o, v):
    ix = np.arange(len(h))
    n = len(ix)
    assert v[ix, h].all() and v[ix, p].all() and v[ix, o].all() and ((o == h) | (o == p)).all()
    yh, yp, yo = (q[ix, a] >= 0.5 for a in (h, p, o))
    cov = ((q >= 0.5) & v).any(1)
    pair = yh | yp
    change = h != o
    dis = h != p
    r = ~yh & yp
    d = yh & ~yp
    ar = change & r
    ad = change & d
    an = change & ~(r | d)
    assert np.all(~pair | cov) and np.all(~yo | pair)
    assert int(yp.sum()) - int(yh.sum()) == int(r.sum()) - int(d.sum())
    assert int(yo.sum()) - int(yh.sum()) == int(ar.sum()) - int(ad.sum())
    ec = (~cov).sum()
    en = (cov & ~pair).sum()
    ea = (pair & ~yo).sum()
    assert ec + en + ea == n - yo.sum()
    return dict(
        n=n,
        native_acc=yh.mean(),
        native_miou=q[ix, h].mean(dtype=float),
        pool_oracle=cov.mean(),
        direct_acc=yp.mean(),
        direct_miou=q[ix, p].mean(dtype=float),
        pair_oracle=pair.mean(),
        final_acc=yo.mean(),
        final_miou=q[ix, o].mean(dtype=float),
        correct=int(yo.sum()),
        potential_rescue=int(r.sum()),
        potential_damage=int(d.sum()),
        potential_rescue_rate=r.mean(),
        potential_damage_rate=d.mean(),
        accepted_rescue=int(ar.sum()),
        accepted_damage=int(ad.sum()),
        accepted_neutral=int(an.sum()),
        neutral_disagreements=int((dis & ~(r | d)).sum()),
        missed_rescue=int((r & ~change).sum()),
        avoided_damage=int((d & ~change).sum()),
        test_rescue_rate=ar.mean(),
        test_damage_rate=ad.mean(),
        acceptance_rate=change.mean(),
        agreement_rate=(~dis).mean(),
        nrr=div(r.sum(), (cov & ~yh).sum()),
        rr=div(ar.sum(), r.sum()),
        dp=div((d & ~change).sum(), d.sum()),
        coverage_error=ec / n,
        nomination_error=en / n,
        acceptance_error=ea / n,
        delta_acc_vs_native=(yo.mean() - yh.mean()),
        delta_miou_vs_native=(q[ix, o] - q[ix, h]).mean(dtype=float),
    )


def obs(q, h, p, o):
    ix = np.arange(len(h))
    yh = q[ix, h] >= 0.5
    yp = q[ix, p] >= 0.5
    yo = q[ix, o] >= 0.5
    return dict(
        final_acc=yo, final_miou=q[ix, o], direct_acc=yp, pair_oracle=yh | yp, damage_rate=yh & ~yo
    )
