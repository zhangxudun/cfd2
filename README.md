# cfd2 — `ps-dual-hex-002` 双通道双级省煤器耦合试算

本仓库针对 `cases/ps-dual-hex-002.json` 规约执行三维可压缩烟气多孔介质流场与一维逆流高压给水回路（`epsilon_ntu_cross_counter`）的自动耦合试算。

## 目录结构

- `cases/ps-dual-hex-002.json`：算例机读输入规约
- `scripts/gen_mesh.py`：生成 `channel_dual_porous.msh` 结构化六面体网格
- `scripts/run_trial.py`：调用 `opencfd/openfoam-default:2412`（`rhoSimpleFoam`）与一维辅助回路外耦合迭代，输出收敛判据与 9 项业务指标
- `.github/workflows/trial.yml`：推送到 `main` 或手动触发时自动试算，结果归档至 `results` 分支
