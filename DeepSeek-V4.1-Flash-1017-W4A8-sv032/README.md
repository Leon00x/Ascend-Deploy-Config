# DeepSeek V4.1 Flash 1017 W4A8 · sv032 部署

在 ModelArts 的两台 Atlas A2 实例上部署 1P1D，使用 vLLM Ascend `v0.32.0rc` 和 Model Runner V2。

按 [部署指导](deploy-guide-v032.md) 准备镜像、权重和 P/D 单元。将 [本版脚本](scriptsv032/) 同步到 SFS 的 `scripts/` 目录，容器入口使用 `bash /sfs/scripts/entrypoint.sh`。

启动和运行问题见 [部署排查记录](deploy-issues.md)。
