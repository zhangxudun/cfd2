#!/usr/bin/env python3
"""ps-dual-hex-002 耦合试算: OpenFOAM rhoSimpleFoam + 一维逆流冷却回路 epsilon-NTU 外耦合."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from gen_mesh import generate_msh  # noqa: E402

FOAM_IMAGE = os.environ.get("FOAM_IMAGE", "opencfd/openfoam-default:2412")
HEADER = "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n    object %s;\n}\n\n"
ZONES = {
    "porous_lower_left": ((-4.8, 0.0), (-2.4, 2.4), (1.8, 3.6)),
    "porous_lower_right": ((0.0, 4.8), (-2.4, 2.4), (1.8, 3.6)),
    "porous_upper_left": ((-4.8, 0.0), (-2.4, 2.4), (4.2, 6.0)),
    "porous_upper_right": ((0.0, 4.8), (-2.4, 2.4), (4.2, 6.0)),
}


def foam(work, cmd):
    sh = ("for f in /usr/lib/openfoam/openfoam*/etc/bashrc /opt/openfoam*/etc/bashrc; do "
          "if [ -f \"$f\" ]; then source \"$f\"; break; fi; done; set -eo pipefail; " + cmd)
    return subprocess.run(["docker", "run", "--rm", "-u", "0", "--entrypoint", "/bin/bash", "-v", f"{work}:/work",
                           "-w", "/work", FOAM_IMAGE, "-c", sh], text=True, capture_output=True)


def wr(path, cls, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER % (cls, path.name) + body, encoding="utf-8")


def eps_cc(ntu, cr):
    if ntu <= 1e-12:
        return 0.0
    return 1.0 - math.exp((1.0 / max(cr, 1e-8)) * ntu ** 0.22 * (math.exp(-cr * ntu ** 0.78) - 1.0))


def topo_dict(n_seg):
    acts = []
    for zn, ((x0, x1), (y0, y1), (z0, z1)) in ZONES.items():
        dz = (z1 - z0) / n_seg
        for s in range(n_seg):
            a, b = z0 + s * dz, z0 + (s + 1) * dz
            nm = f"{zn}_s{s}"
            acts.append("    { name %s; type cellSet; action new; source boxToCell; box (%.4f %.4f %.4f) (%.4f %.4f %.4f); }\n"
                        "    { name %s; type cellZoneSet; action new; source setToCellZone; set %s; }"
                        % (nm, x0 + 1e-3, y0 - 1, a + 1e-3, x1 - 1e-3, y1 + 1, b - 1e-3, nm, nm))
    return "actions\n(\n" + "\n".join(acts) + "\n);\n"


def fv_options(cfg, seg_q):
    pm = cfg["models"]["porous_media"]
    e1 = " ".join(str(x) for x in pm["axes"][0])
    e2 = " ".join(str(x) for x in pm["axes"][1])
    d = " ".join(f"{x:.6g}" for x in pm["D"])
    f = " ".join(f"{x:.6g}" for x in pm["F"])
    out = []
    for zn in cfg["zones"]["porous"]:
        out.append(f"porosity_{zn}\n{{\n    type explicitPorositySource;\n    explicitPorositySourceCoeffs\n    {{\n"
                   f"        selectionMode cellZone;\n        cellZone {zn};\n        type DarcyForchheimer;\n"
                   f"        d ({d});\n        f ({f});\n"
                   f"        coordinateSystem {{ origin (0 0 0); e1 ({e1}); e2 ({e2}); }}\n    }}\n}}")
    for nm, q in seg_q.items():
        out.append(f"heat_{nm}\n{{\n    type scalarSemiImplicitSource;\n    selectionMode cellZone;\n    cellZone {nm};\n"
                   f"    volumeMode absolute;\n    sources {{ h ({-q:.6f} 0); }}\n}}")
    return "\n\n".join(out) + "\n"


def write_case(case, cfg, seg_q, end, interval, second):
    pf = cfg["models"]["primary_fluid"]
    R = 8.3144626 / pf["mol_weight"]
    bl, br, bo = (cfg["boundaries"][k] for k in ("inlet_left", "inlet_right", "outlet"))
    p_out = pf["p_ref"] + bo["p_gauge"]
    rho = pf["p_ref"] / (R * bl["T"])
    ul, ur = bl["mdot"] / (rho * 23.04), br["mdot"] / (rho * 23.04)
    um = 0.5 * (ul + ur)
    kl, kr = 1.5 * (ul * bl["I"]) ** 2, 1.5 * (ur * br["I"]) ** 2
    lm = 0.07 * bl["dh"]
    el, er = 0.09 ** 0.75 * kl ** 1.5 / lm, 0.09 ** 0.75 * kr ** 1.5 / lm
    pr = pf["mu"] * pf["cp"] / pf["k"]
    wr(case / "constant/thermophysicalProperties", "dictionary",
       "thermoType { type hePsiThermo; mixture pureMixture; transport const; thermo hConst; "
       "equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }\n"
       f"mixture {{ specie {{ molWeight {pf['mol_weight'] * 1000:.6f}; }} thermodynamics {{ Cp {pf['cp']}; Hf 0; }} "
       f"transport {{ mu {pf['mu']:.6e}; Pr {pr:.6f}; }} }}\n")
    wr(case / "constant/turbulenceProperties", "dictionary", "simulationType RAS;\nRAS { RASModel realizableKE; turbulence on; printCoeffs on; }\n")
    if not (case / "0/U").exists():
        wr(case / "0/U", "volVectorField",
           f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 {-um:.4f});\nboundaryField\n{{\n"
           f"    inlet_left {{ type flowRateInletVelocity; massFlowRate constant {bl['mdot']}; rhoInlet {rho:.5f}; value uniform (0 0 {-ul:.4f}); }}\n"
           f"    inlet_right {{ type flowRateInletVelocity; massFlowRate constant {br['mdot']}; rhoInlet {rho:.5f}; value uniform (0 0 {-ur:.4f}); }}\n"
           f"    outlet {{ type pressureInletOutletVelocity; value uniform (0 0 {-um:.4f}); }}\n"
           "    duct_wall { type noSlip; }\n}\n")
        wr(case / "0/p", "volScalarField",
           f"dimensions [1 -1 -2 0 0 0 0];\ninternalField uniform {p_out + 800:.2f};\nboundaryField\n{{\n"
           f"    inlet_left {{ type zeroGradient; }}\n    inlet_right {{ type zeroGradient; }}\n"
           f"    outlet {{ type fixedValue; value uniform {p_out:.2f}; }}\n    duct_wall {{ type zeroGradient; }}\n}}\n")
        wr(case / "0/T", "volScalarField",
           f"dimensions [0 0 0 1 0 0 0];\ninternalField uniform {bl['T']};\nboundaryField\n{{\n"
           f"    inlet_left {{ type fixedValue; value uniform {bl['T']}; }}\n    inlet_right {{ type fixedValue; value uniform {br['T']}; }}\n"
           f"    outlet {{ type inletOutlet; inletValue uniform {bo['T_backflow']}; value uniform {bo['T_backflow']}; }}\n"
           "    duct_wall { type zeroGradient; }\n}\n")
        wr(case / "0/k", "volScalarField",
           f"dimensions [0 2 -2 0 0 0 0];\ninternalField uniform {0.5 * (kl + kr):.5f};\nboundaryField\n{{\n"
           f"    inlet_left {{ type fixedValue; value uniform {kl:.5f}; }}\n    inlet_right {{ type fixedValue; value uniform {kr:.5f}; }}\n"
           "    outlet { type inletOutlet; inletValue uniform 0.5; value uniform 0.5; }\n    duct_wall { type kqRWallFunction; value uniform 0.5; }\n}\n")
        wr(case / "0/epsilon", "volScalarField",
           f"dimensions [0 2 -3 0 0 0 0];\ninternalField uniform {0.5 * (el + er):.5f};\nboundaryField\n{{\n"
           f"    inlet_left {{ type fixedValue; value uniform {el:.5f}; }}\n    inlet_right {{ type fixedValue; value uniform {er:.5f}; }}\n"
           "    outlet { type inletOutlet; inletValue uniform 0.2; value uniform 0.2; }\n    duct_wall { type epsilonWallFunction; value uniform 0.2; }\n}\n")
        wr(case / "0/nut", "volScalarField",
           "dimensions [0 2 -1 0 0 0 0];\ninternalField uniform 0.01;\nboundaryField\n{\n"
           "    inlet_left { type calculated; value uniform 0; }\n    inlet_right { type calculated; value uniform 0; }\n"
           "    outlet { type calculated; value uniform 0; }\n    duct_wall { type nutkWallFunction; value uniform 0; }\n}\n")
        wr(case / "0/alphat", "volScalarField",
           "dimensions [1 -1 -1 0 0 0 0];\ninternalField uniform 0.01;\nboundaryField\n{\n"
           "    inlet_left { type calculated; value uniform 0; }\n    inlet_right { type calculated; value uniform 0; }\n"
           "    outlet { type calculated; value uniform 0; }\n"
           f"    duct_wall {{ type compressible::alphatWallFunction; Prt {pf['pr_t']}; value uniform 0; }}\n}}\n")
    du = "bounded Gauss linearUpwind grad(U)" if second else "bounded Gauss upwind"
    dh = "bounded Gauss linearUpwind default" if second else "bounded Gauss upwind"
    wr(case / "system/fvSchemes", "dictionary",
       "ddtSchemes { default steadyState; }\ngradSchemes { default leastSquares; }\n"
       f"divSchemes\n{{\n    default none;\n    div(phi,U) {du};\n    div(phi,h) {dh};\n    div(phi,K) bounded Gauss upwind;\n"
       "    div(phi,k) bounded Gauss upwind;\n    div(phi,epsilon) bounded Gauss upwind;\n"
       "    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;\n}\n"
       "laplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n")
    urf, tol = cfg["solver"]["urf"], cfg["solver"]["tol"]
    f = 1.0 if end >= cfg["solver"]["max_iter"] else 1e-12
    wr(case / "system/fvSolution", "dictionary",
       "solvers\n{\n    p { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.02; }\n"
       "    \"(U|h|k|epsilon)\" { solver PBiCGStab; preconditioner DILU; tolerance 1e-10; relTol 0.05; }\n}\n"
       f"SIMPLE\n{{\n    nNonOrthogonalCorrectors 0;\n    pMin 50000;\n    pMax 200000;\n    residualControl\n    {{\n"
       f"        p {tol['continuity'] * f:.3e};\n        U {tol['momentum'] * f:.3e};\n"
       f"        \"(k|epsilon)\" {tol['turbulence'] * f:.3e};\n        h {tol['energy'] * f:.3e};\n    }}\n}}\n"
       f"relaxationFactors\n{{\n    fields {{ p {urf['pressure']}; rho 0.5; }}\n"
       f"    equations {{ U {urf['momentum']}; h 0.85; k 0.5; epsilon 0.5; }}\n}}\n")
    fn = []
    for nm, patch, op, fld, extra in (("outletMass", "outlet", "sum", "phi", ""),
                                      ("outletTemp", "outlet", "weightedAverage", "T", "weightField phi;"),
                                      ("inletLeftP", "inlet_left", "areaAverage", "p", ""),
                                      ("inletRightP", "inlet_right", "areaAverage", "p", "")):
        fn.append(f"    {nm}\n    {{\n        type surfaceFieldValue;\n        libs (fieldFunctionObjects);\n        writeControl timeStep;\n"
                  f"        writeInterval 5;\n        log false;\n        writeFields false;\n        regionType patch;\n"
                  f"        name {patch};\n        operation {op};\n        {extra}\n        fields ({fld});\n    }}")
    wr(case / "system/controlDict", "dictionary",
       f"application rhoSimpleFoam;\nstartFrom latestTime;\nstartTime 0;\nstopAt endTime;\nendTime {end};\ndeltaT 1;\n"
       f"writeControl timeStep;\nwriteInterval {interval};\npurgeWrite 3;\nwriteFormat ascii;\nwritePrecision 8;\n"
       "timeFormat general;\ntimePrecision 6;\nrunTimeModifiable false;\n"
       "functions\n{\n" + "\n".join(fn) + "\n}\n")
    wr(case / "system/topoSetDict", "dictionary", topo_dict(cfg["zones"]["porous_segments"]))
    wr(case / "system/fvOptions", "dictionary", fv_options(cfg, seg_q))


def read_field(path, n, vec=False):
    txt = path.read_text(encoding="utf-8")
    if vec:
        m = re.search(r"internalField\s+uniform\s+\(([^)]+)\)", txt)
        if m:
            return np.tile([float(x) for x in m.group(1).split()], (n, 1))
        m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*\d+\s*\((.*?)\n\)\s*;", txt, re.S)
        return np.fromstring(m.group(1).replace("(", " ").replace(")", " "), sep=" ").reshape((n, 3))
    m = re.search(r"internalField\s+uniform\s+([^;\s]+)", txt)
    if m:
        return np.full(n, float(m.group(1)))
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\d+\s*\((.*?)\n\)\s*;", txt, re.S)
    return np.fromstring(m.group(1), sep=" ")


def latest(case):
    return max(((int(p.name), p) for p in case.iterdir() if p.is_dir() and re.fullmatch(r"\d+", p.name)), key=lambda x: x[0])


def last_dat(case, name):
    vals = []
    for f in sorted(case.glob(f"postProcessing/{name}/*/surfaceFieldValue.dat"), key=lambda q: float(q.parent.name)):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.startswith("#"):
                vals.append(float(ln.split()[-1]))
    return vals[-1] if vals else float("nan")


def update_aux(cfg, C, U, T, old):
    um = np.linalg.norm(U, axis=1)
    cx, cy, cz = C[:, 0], C[:, 1], C[:, 2]
    ht = cfg["models"]["heat_transfer"]
    uc = ht["U_corr"]
    cpp, cpa = cfg["models"]["primary_fluid"]["cp"], cfg["models"]["aux_fluid"]["cp"]
    urf = cfg["solver"]["urf"]["aux_source"]
    ns = cfg["zones"]["porous_segments"]
    gas = {"circuit_left": cfg["boundaries"]["inlet_left"]["mdot"], "circuit_right": cfg["boundaries"]["inlet_right"]["mdot"]}
    newq, res = {}, {}
    for cn, ci in cfg["aux_circuits"].items():
        tw, ca, cg = ci["T_in"], ci["mdot"] * cpa, gas[cn] * cpp
        cmin, cr, tot = min(ca, cg), min(ca, cg) / max(ca, cg), 0.0
        for zn in ci["path"]:
            (x0, x1), (y0, y1), (z0, z1) = ZONES[zn]
            dz = (z1 - z0) / ns
            area = ht["area_density"] * (x1 - x0) * (y1 - y0) * dz
            for s in range(ns):
                a, b = z0 + s * dz, z0 + (s + 1) * dz
                m = (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1) & (cz > a) & (cz < b)
                us, tg = float(np.mean(um[m])), float(np.mean(T[m]))
                u_over = 1.0 / (1.0 / (uc["coeff"] * max(us, 0.1) ** uc["exp"]) + uc["fouling_r"])
                q = max(0.0, eps_cc(u_over * area / cmin, cr) * cmin * (tg - tw))
                nm = f"{zn}_s{s}"
                q = urf * q + (1 - urf) * old.get(nm, q)
                newq[nm] = q
                tw += q / ca
                tot += q
        res[cn] = {"T_out": tw, "Q_W": tot}
    return newq, res


def residuals(txt):
    r = {k: [] for k in ("p", "Ux", "Uy", "Uz", "h", "k", "epsilon")}
    for m in re.finditer(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)", txt):
        if m.group(1) in r:
            r[m.group(1)].append(float(m.group(2)))
    return r


def logs(work):
    return "\n\n".join(f"=== {p.name} ===\n" + p.read_text(encoding="utf-8", errors="replace")[-4000:] for p in sorted(work.glob("log.*")))


def main():
    cfg = json.loads((ROOT / "cases/ps-dual-hex-002.json").read_text(encoding="utf-8"))
    work, out = ROOT / "work", ROOT / "out"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)
    mi = generate_msh(str(work / cfg["mesh"]["file"]))
    n = mi["hex_cells"]
    seg_q = {f"{z}_s{s}": 2.0e6 for z in cfg["zones"]["porous"] for s in range(cfg["zones"]["porous_segments"])}
    write_case(work, cfg, seg_q, 150, 50, False)
    r = foam(work, f"gmshToFoam {cfg['mesh']['file']} > log.gmshToFoam 2>&1")
    if r.returncode:
        (out / "错误日志.txt").write_text(r.stdout + r.stderr + logs(work), encoding="utf-8")
        return 1
    bf = work / "constant/polyMesh/boundary"
    bf.write_text(re.sub(r"(duct_wall\s*\{[^}]*?\btype\s+)patch(\s*;)", r"\1wall\2", bf.read_text(encoding="utf-8"), flags=re.S), encoding="utf-8")
    r = foam(work, "topoSet > log.topoSet 2>&1 && checkMesh > log.checkMesh 2>&1 && postProcess -func writeCellCentres -time 0 > log.cellCentres 2>&1")
    if r.returncode:
        (out / "错误日志.txt").write_text(r.stdout + r.stderr + logs(work), encoding="utf-8")
        return 1
    C = read_field(work / "0/C", n, vec=True)
    full, hist, cres = [], [], {}
    for end, second in ((150, False), (400, True), (650, True), (900, True), (1200, True), (cfg["solver"]["max_iter"], True)):
        write_case(work, cfg, seg_q, end, 50, second)
        p = foam(work, f"rhoSimpleFoam > log.stage_{end} 2>&1")
        lf = work / f"log.stage_{end}"
        full.append(f"=== Stage {end} rc={p.returncode} ===\n" + (lf.read_text(encoding="utf-8") if lf.exists() else ""))
        if p.returncode:
            (out / "错误日志.txt").write_text(p.stdout + p.stderr + logs(work), encoding="utf-8")
            return 2
        step, d = latest(work)
        seg_q, cres = update_aux(cfg, C, read_field(d / "U", n, True), read_field(d / "T", n), seg_q)
        hist.append({"step": step, "second_order": second, "aux_Q_MW": round(sum(v["Q_W"] for v in cres.values()) / 1e6, 4)})
    txt = "\n".join(full)
    (out / "log.rhoSimpleFoam").write_text(txt, encoding="utf-8")
    step, d = latest(work)
    U, T, P = read_field(d / "U", n, True), read_field(d / "T", n), read_field(d / "p", n)
    um = np.linalg.norm(U, axis=1)
    pf = cfg["models"]["primary_fluid"]
    rho = P / (8.3144626 / pf["mol_weight"] * T)
    ml, mr = cfg["boundaries"]["inlet_left"]["mdot"], cfg["boundaries"]["inlet_right"]["mdot"]
    mt = ml + mr
    cx, cy, cz = C[:, 0], C[:, 1], C[:, 2]
    dyn = lambda m: 0.5 * float(np.mean(rho[m] * um[m] ** 2))
    pin = (ml * (last_dat(work, "inletLeftP") + dyn((cz > 7.4) & (cx < 0))) + mr * (last_dat(work, "inletRightP") + dyn((cz > 7.4) & (cx > 0)))) / mt
    pout = pf["p_ref"] + cfg["boundaries"]["outlet"]["p_gauge"] + dyn(cz < 0.4)
    t_out, phi = last_dat(work, "outletTemp"), last_dat(work, "outletMass")
    lo, hi = np.where(np.abs(cz - 1.05) < 0.05)[0], np.where(np.abs(cz - 1.35) < 0.05)[0]
    lo = lo[np.lexsort((np.round(cx[lo], 3), np.round(cy[lo], 3)))]
    hi = hi[np.lexsort((np.round(cx[hi], 3), np.round(cy[hi], 3)))]
    vn, tp = 0.5 * (-U[lo, 2] - U[hi, 2]), 0.5 * (T[lo] + T[hi])
    qp = mt * pf["cp"] * (cfg["boundaries"]["inlet_left"]["T"] - t_out)
    qa = cres["circuit_left"]["Q_W"] + cres["circuit_right"]["Q_W"]
    hb = abs(qp - qa) / max(qp, 1.0)
    fr = {k: (v[-1] if v else None) for k, v in residuals(txt).items()}
    tol = cfg["solver"]["tol"]
    ok = lambda ks, t: all(fr[k] is not None and fr[k] <= t for k in ks)
    checks = {"continuity": ok(["p"], tol["continuity"]), "momentum": ok(["Ux", "Uy", "Uz"], tol["momentum"]),
              "turbulence": ok(["k", "epsilon"], tol["turbulence"]), "energy": ok(["h"], tol["energy"]),
              "heat_balance": hb <= tol["heat_balance_rel"], "mass_balance": abs(phi - mt) / mt <= 0.005}
    metrics = {
        "primary_total_pressure_drop": round(pin - pout, 2), "outlet_primary_temp_mean": round(t_out, 2),
        "downstream_velocity_cv": round(float(np.std(vn) / np.mean(vn)), 5),
        "downstream_low_temp_area_ratio": round(float(np.mean(tp < cfg["outputs"]["thresholds"]["downstream_low_temp"])), 4),
        "porous_max_superficial_speed": round(float(np.max(um[((cz > 1.8) & (cz < 3.6)) | ((cz > 4.2) & (cz < 6.0))])), 3),
        "primary_heat_release": round(qp, 1), "circuit_left_outlet_temp": round(cres["circuit_left"]["T_out"], 2),
        "circuit_right_outlet_temp": round(cres["circuit_right"]["T_out"], 2), "auxiliary_total_heat_absorption": round(qa, 1)}
    payload = {"case_id": cfg["case_id"], "mesh_summary": {"nodes": mi["nodes"], "hex_cells": n, "zones": mi["zones"]},
               "final_iteration": step, "converged_all": all(checks.values()), "convergence_checks": checks,
               "final_residuals": fr, "mass_flow_in_kg_s": mt, "mass_flow_out_kg_s": round(phi, 4),
               "heat_balance_rel_error": round(hb, 6), "coupling_stages": hist, "metrics": metrics}
    (out / "结果.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [f"# 算例 `{cfg['case_id']}` 耦合试算报告", "", f"- 迭代步数: `{step}`",
          f"- 综合收敛: `{'全部通过' if payload['converged_all'] else '部分未达标'}`",
          f"- 质量守恒: 入口 `{mt}` kg/s, 出口 `{phi:.4f}` kg/s", f"- 热平衡相对误差: `{hb * 100:.3f}%`", "", "## 最终残差"]
    md += [f"- `{k}`: `{v}`" for k, v in fr.items()] + ["", "## 九项指标"] + [f"- `{k}`: `{v}`" for k, v in metrics.items()]
    (out / "收敛报告.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
