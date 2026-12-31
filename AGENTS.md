# AGENTS.md — 仓库协作与开发规范

本文件约定所有 Agent 与开发者在 `Nano-vLLM-Flash` 仓库中的标准开发流程与提交规范。

## 1. 分支与 PR 开发工作流

* **禁止直接向 `main` 分支提交代码**：所有改动（新特性、缺陷修复、重构、文档更新等）必须通过 **新建独立分支 + 提交 Pull Request（PR）** 合入 `main`。
* **分支命名规范**：从最新的 `main` 分支切出，按意图命名，例如：
  * `feat/<short-topic>`（新功能 / 重写 / 架构演进）
  * `fix/<short-topic>`（缺陷修复）
  * `perf/<short-topic>`（性能优化）
  * `docs/<short-topic>`（文档与规范）
  * `refactor/<short-topic>`（结构重构）
* **提交流程**：
  1. 确认基于最新 `main` 切出新分支：`git checkout -b <branch-name>`
  2. 完成开发并在本地跑通对应的测试与验证（Python 改动跑 `pytest`，Rust/CUDA 改动跑 `cargo test --workspace`）
  3. 检查 `git status` / `git diff`，确保不包含构建产物（如 `target/`、`__pycache__/`）、临时日志或敏感凭据
  4. 推送分支到远端：`git push -u origin <branch-name>`
  5. 使用 GitHub CLI（`gh pr create`）向 `main` 提交 PR

## 2. PR 描述规范（必填项）

每个 PR 的正文必须清晰包含以下两个核心部分：

### 改了什么（What Changed）
* 概述本次改动涉及的模块、关键文件与核心实现方案（如新增 crate/模块、修改的调度逻辑、CUDA kernel 或接口变更等）。
* 若有破坏性变更或新增构建/运行依赖，需明确列出。

### 实现了什么效果（What Was Achieved）
* 明确说明本次改动解决的问题与达成的实际效果。
* 附上**可复现的验证方式与实测结果**（单元测试通过情况、端到端功能验证、吞吐/延迟/显存或 CPU 开销对比数据等）。
* 如有当前环境未覆盖的验证范围（例如单卡机器未实测多卡 TP）或后续优化项，需如实说明。
