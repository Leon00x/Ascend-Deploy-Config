# DeepSeek V4.1 Flash 1017 W4A8 · 原版部署

在 ModelArts 的两台 Atlas A2 实例上部署 1P1D，Prefill 和 Decode 各占一台。部署参考 vLLM Ascend `v0.32.0rc`。

按 [部署指导](deploy-guide.md) 准备镜像和权重，将 [启动脚本](scripts/) 同步到 SFS 的 `scripts/` 目录。两侧使用 `bash /sfs/scripts/entrypoint.sh`，按各自角色配置启动参数和探针。

遇到启动或 KV 传输问题时，见 [部署排查记录](deploy-issues.md)。
