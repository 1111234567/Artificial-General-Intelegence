"""Measure the alignment of a real earlier write with the next natural site query."""

from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from . import motor_binding_activity as activity, motor_binding_port_eval as eval_port
from . import interleave_revisit_train as store


@torch.inference_mode()
def audit(kind, birth):
    port = activity.port
    if kind == "plastic":
        model, head, sha = eval_port.body(birth, kind)
    else:
        model, head, sha = activity.load(birth, kind)
    full, _, draws = eval_port.panel(birth)
    score = []
    for ix in np.array_split(np.arange(len(full)), 4):
        scene = full.select(ix)
        for order in ((0,1,0,1,0,1), (1,0,1,0,1,0), (0,0,1,1,0,1), (1,1,0,0,1,0)):
            st, mem = model.start(len(ix)), torch.zeros(len(ix), 2)
            previous = {}
            seen = [0, 0]
            for i, site in enumerate(order):
                here = torch.full((len(ix),), site, dtype=torch.long)
                pulse = port.sites.world.senses(st, room=here ^ scene.site_flip)
                marked = model.advance(st, pulse, port.sites.SITE_TICKS)
                if kind == "plastic":
                    rkey = head.key(pulse[:, port.sites.world.ROOM_PORTS])
                    after, new_mem, receipt, _, _ = port.visit(model,head,st,mem,scene,here,draws[site,seen[site],ix],
                                                               integrate=True)
                else:
                    rkey = head.key(marked.h - st.h)
                    after, new_mem, receipt, _, _ = activity.visit(model,head,st,mem,scene,here,draws[site,seen[site],ix],
                                                                  integrate=True)
                if site in previous and 1-site in previous and site != order[i-1]:
                    same = (previous[site] * rkey).sum(1)
                    other = (previous[1-site] * rkey).sum(1)
                    score.append(torch.stack((same, other.abs(), same-other.abs()), 1).numpy())
                wkey = F.normalize(after.h @ head.receipt_map, dim=1) if kind == "rekey" else rkey
                torch.testing.assert_close(head.write(mem,wkey,receipt.door,receipt.paid), new_mem)
                previous[site] = wkey
                st, mem = after, new_mem
                seen[site] += 1
    rows = np.concatenate(score)
    return {"mean":rows.mean(0, dtype=np.float64).tolist(), "comparisons":len(rows), "sha256":sha}


def main():
    torch.set_num_threads(1)
    rows = {f"{k}/{b}":audit(k,b) for k,b in product(("plastic","latch","rekey"), activity.port.sites.previous.BIRTHS)}
    path = activity.port.EVIDENCE / "address-alignment.json"
    store._write_json(path, dict(status="exploratory after held-out six-birth choice results", rows=rows,
                                 order=["same site previous write dot current read", "absolute other site interference",
                                        "same minus absolute other"], code=activity.port.sites.previous.digest(__file__)))


if __name__ == "__main__":
    main()
