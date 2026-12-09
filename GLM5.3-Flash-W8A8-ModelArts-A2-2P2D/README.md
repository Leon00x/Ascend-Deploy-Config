# GLM-5.3-Flash W8A8 · ModelArts A2 2P2D 部署

在四台 Atlas A2 实例上部署两台 Prefill 和两台 Decode，由 P0 提供业务入口。

按 [部署指导](deploy-guide.md) 准备镜像、权重和模型服务。在 OBS 示例中把 `<OBS_BUCKET>` 替换为本次部署选用的桶名。将 [启动脚本](scripts/) 挂载到 `/code`，容器入口使用 `/bin/bash /code/start.sh`。

遇到启动或推理问题时，见 [部署排查记录](deploy-debug-notes.md)。
