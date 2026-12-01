#!/usr/bin/env python3
"""生成 ps-dual-hex-002 六面体网格 (Gmsh MSH 2.2 ASCII)."""
from pathlib import Path
import numpy as np


def generate_msh(out_path: str = "channel_dual_porous.msh") -> dict:
    xs = np.linspace(-4.8, 4.8, 17)
    ys = np.linspace(-2.4, 2.4, 9)
    z_blocks = [
        np.linspace(0.0, 1.8, 7)[:-1],
        np.linspace(1.8, 3.6, 9)[:-1],
        np.linspace(3.6, 4.2, 3)[:-1],
        np.linspace(4.2, 6.0, 9)[:-1],
        np.linspace(6.0, 8.0, 5),
    ]
    zs = np.concatenate(z_blocks)
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1

    def nid(i, j, k):
        return 1 + i + j * (nx + 1) + k * (nx + 1) * (ny + 1)

    phys_names = [
        (2, 1, "inlet_left"), (2, 2, "inlet_right"), (2, 3, "outlet"), (2, 4, "duct_wall"),
        (3, 10, "clear_duct"), (3, 11, "porous_upper_left"), (3, 12, "porous_upper_right"),
        (3, 13, "porous_lower_left"), (3, 14, "porous_lower_right"),
    ]
    elems = []
    eid = 1
    for j in range(ny):
        for i in range(nx):
            xc = 0.5 * (xs[i] + xs[i + 1])
            ptag = 1 if xc < 0.0 else 2
            elems.append((eid, 3, ptag, [nid(i, j, nz), nid(i + 1, j, nz), nid(i + 1, j + 1, nz), nid(i, j + 1, nz)]))
            eid += 1
    for j in range(ny):
        for i in range(nx):
            elems.append((eid, 3, 3, [nid(i, j, 0), nid(i, j + 1, 0), nid(i + 1, j + 1, 0), nid(i + 1, j, 0)]))
            eid += 1
    for k in range(nz):
        for j in range(ny):
            elems.append((eid, 3, 4, [nid(0, j, k), nid(0, j, k + 1), nid(0, j + 1, k + 1), nid(0, j + 1, k)]))
            eid += 1
            elems.append((eid, 3, 4, [nid(nx, j, k), nid(nx, j + 1, k), nid(nx, j + 1, k + 1), nid(nx, j, k + 1)]))
            eid += 1
        for i in range(nx):
            elems.append((eid, 3, 4, [nid(i, 0, k), nid(i + 1, 0, k), nid(i + 1, 0, k + 1), nid(i, 0, k + 1)]))
            eid += 1
            elems.append((eid, 3, 4, [nid(i, ny, k), nid(i, ny, k + 1), nid(i + 1, ny, k + 1), nid(i + 1, ny, k)]))
            eid += 1

    tag_to_name = {t: n for d, t, n in phys_names if d == 3}
    zone_counts = {n: 0 for n in tag_to_name.values()}
    for k in range(nz):
        zc = 0.5 * (zs[k] + zs[k + 1])
        for j in range(ny):
            for i in range(nx):
                xc = 0.5 * (xs[i] + xs[i + 1])
                if 4.2 < zc < 6.0:
                    vtag = 11 if xc < 0.0 else 12
                elif 1.8 < zc < 3.6:
                    vtag = 13 if xc < 0.0 else 14
                else:
                    vtag = 10
                zone_counts[tag_to_name[vtag]] += 1
                nodes = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                         nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                elems.append((eid, 5, vtag, nodes))
                eid += 1

    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(phys_names))]
    for dim, tag, name in phys_names:
        lines.append(f'{dim} {tag} "{name}"')
    lines.append("$EndPhysicalNames")
    total_nodes = (nx + 1) * (ny + 1) * (nz + 1)
    lines += ["$Nodes", str(total_nodes)]
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                lines.append(f"{nid(i, j, k)} {x:.6f} {y:.6f} {z:.6f}")
    lines += ["$EndNodes", "$Elements", str(len(elems))]
    for el_id, el_type, ptag, nl in elems:
        lines.append(f"{el_id} {el_type} 2 {ptag} {ptag} " + " ".join(str(n) for n in nl))
    lines.append("$EndElements")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"nodes": total_nodes, "hex_cells": nx * ny * nz, "zones": zone_counts, "zs": zs.tolist()}


if __name__ == "__main__":
    print(generate_msh())
