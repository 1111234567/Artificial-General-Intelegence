"""Independent receipt and initial-update checks for the three branching objectives."""

from itertools import product

import numpy as np
import torch

from . import cross_write_practice as fit, interleave_revisit_train as store


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result={}
    for birth in fit.BIRTHS:
        first={}
        for kind in fit.KINDS:
            model,head=fit.start(birth)
            opt=fit.prior.new_optimizer(head)
            ck=torch.load(fit.path(birth,kind),weights_only=True,map_location="cpu")
            err=[]
            for i in (1,2):
                routes,metrics=fit.update(model,head,opt,birth,i,kind)
                torch.testing.assert_close(routes,ck["ledger"][i-1],atol=0,rtol=0)
                np.testing.assert_allclose(metrics,ck["logs"][i-1],rtol=1e-6,atol=1e-7)
                err.append(np.max(np.abs(np.asarray(metrics)-ck["logs"][i-1])).item())
                if i==1:
                    first[kind]=routes
            result[f"{kind}/{birth}"]=dict(digest=fit.prior.digest(fit.path(birth,kind)),updates=2,
                                           exact_route_entries=12*fit.BATCH,max_metric_difference=max(err))
        torch.testing.assert_close(first["separate"],first["joint"],atol=0,rtol=0)
        torch.testing.assert_close(first["serial"][:5],first["separate"][:5],atol=0,rtol=0)
    store._write_json(fit.EVIDENCE/"practice-audit.json",result)


if __name__=="__main__":
    main()
