"""Recompute paired wind-field contrasts from the archived numerical tables."""
import numpy as np
from catalogue import C3, C4
from sources import A3, A4, rows, verify_sources


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_contrasts():
    root_conditions = rows(f"{A3}/ROOT_CONDITIONS.csv")
    by_condition = {(r["root"],r["condition"]):float(r["cost"]) for r in root_conditions}
    internal_fields = sorted({(int(r["stratum"]),int(r["replicate"]),r["root"]) for r in root_conditions})
    external_pairs = rows(f"{A4}/PAIRED_ROOTS.csv")
    require(len(internal_fields)==48 and len(by_condition)==1344 and len(external_pairs)==192,"Formal trial design")
    # Draw once from the frozen RNG stream. Order by stratum and replicate before indexing.
    draws = np.random.Generator(np.random.PCG64(2026112703)).integers(0,4,(20000,12,3))
    for internal in (True,False):
        raw_secondary, adjusted = [], []
        for i,row in enumerate(rows(C3 if internal else C4)):
            if internal:
                x = [by_condition[r,row["left"]]-by_condition[r,row["right"]] for _,_,r in internal_fields]
                fields = ("difference","ci_95_low","ci_95_high","p","equal")
            else:
                selected = sorted((r for r in external_pairs if r["comparison"]==row["comparison"]),
                                  key=lambda r:(int(r["stratum"]),r["root"]))
                x = [float(r["left_J"])-float(r["right_J"]) for r in selected]
                np.testing.assert_allclose(x,[float(r["left_minus_right"]) for r in selected],rtol=0,atol=1e-13)
                fields = ("mean_left_minus_right","ci95_low","ci95_high","p_two_sided","tied")
            d,lo,hi,p,ties = fields
            a = np.asarray(x).reshape(12,4)
            mean = a.mean()
            np.testing.assert_allclose(float(row[d]),mean,atol=1e-12,rtol=1e-14)
            require([int((a<0).sum()),int((a==0).sum()),int((a>0).sum())]==
                    [int(row[k]) for k in ("lower",ties,"higher")],"Root win/tie/loss counts")
            if not row[lo]:
                continue
            centered = a-a.mean(axis=1,keepdims=True)
            dev = np.abs(centered[np.arange(12)[None,:,None],draws].mean(axis=(1,2)))
            q = np.partition(dev,19000)[19000]
            raw = (1+int((dev>=abs(mean)).sum()))/20001
            np.testing.assert_allclose([mean-q,mean+q,raw],[float(row[k]) for k in (lo,hi,p)],rtol=1e-13,atol=1e-12)
            if i:
                raw_secondary.append(raw)
                adjusted.append(float(row["p_Holm"]))
        order=np.argsort(raw_secondary,kind="stable")
        n = 7 if internal else 3
        require(len(order)==n,"Holm family size")
        test=np.minimum(1,np.maximum.accumulate(np.array(raw_secondary)[order]*(n-np.arange(n))))
        np.testing.assert_allclose(test,np.array(adjusted)[order],atol=1e-14,rtol=0)


if __name__ == "__main__":
    verify_sources()
    verify_contrasts()
    print("Verified 12 preregistered paired contrasts and Holm families")
