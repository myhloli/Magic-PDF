# ADR-0037 视觉整体框与主体框

已采纳，适用于 MinerU 4.5.6 与 DocVortex 0.10.0 起的 Middle JSON 2.1。

## 选择

2.0 的父框复制了主体坐标，整组定位可能漏掉标题与脚注。2.1 在视觉归属确定后，用已有的一级
`bbox` 表达同页整体范围，保留子块各自的框。PDF/OFD 的主体必须有坐标，说明仍可缺框。
约束见[视觉容器](../middle-json/current-medium.md#block-containers)。

共享图注可能使外接矩形覆盖相邻子图。主体截图、三种派生输出以及跨页表格判定继续使用主体框。
跨页渲染保留各物理片段的来源，避免将不同页的框相并。

## 兼容性

旧读端会拒绝父子框不相等的文档。SDK、服务端和 WebUI 配套切换，Model JSON 和 Bundle 清单仍为 2.0。
MinerU 和 WebUI 沿用 4.5.x 系列，版本互锁。MinerU 4.5.6 要求 `docvortex>=0.10.0,<0.11`，
与 4.5.5 的 `docvortex>=0.9.5,<0.10` 互斥。旧版 MinerU 会跟随已安装的 DocVortex 读取协议版本，
若绕过依赖限制混装，旧 Doclib 会拒读 2.0 缓存，截图和 Content List 也会误用整体框。
只有 [Doclib 持久化缓存](../middle-json/doclib-compatibility.md) 在读取时转换旧数据。
回滚前应保存切换后的新批次。旧程序需要配套的数据库、解析批次与分页附件快照。
