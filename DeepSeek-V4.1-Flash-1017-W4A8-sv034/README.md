# DeepSeek V4.1 Flash 1017 W4A8 · sv034 部署

在 ModelArts 的两台 Atlas A2 实例上部署 1P1D，使用 vLLM Ascend `v0.34.0rc` 和 Model Runner V2。

按 [部署指导](deploy-guide-v034.md) 准备镜像、权重和 P/D 单元。将 [本版脚本](scriptsv034/) 同步到 SFS 的 `scriptsv034/` 目录，容器入口使用 `bash /sfs/scriptsv034/entrypoint.sh`。

如需共享前缀 KV，按 [Memcache 池化配置](deploy-guide-v034.md#启用-memcache-kv-cache-池化) 在 P、D 两端同时设置 `ENABLE_MEMCACHE_POOL=1`。
