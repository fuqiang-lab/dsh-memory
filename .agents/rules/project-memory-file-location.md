---
name: project-memory-file-location
description: .agents/memory/ 下按日期存当日工作摘要，经验教训另存一份不分日期的文档
metadata:
  origin: dsh-memory
  title: 项目记忆文件的存储策略
  created-at: 2026-11-07T09:40:00+08:00
  updated-at: 2026-12-01T11:40:00+08:00
---
# 项目记忆文件的存储策略

`.agents/memory/` 下按内容性质分两类文件，职责严格分开，不要混写：

- **按日期的文件** `<YYYY-MM-DD>.md`：只存**当日工作的摘要**——那天实现了什么、修了什么、改了哪些文件/模块、做了什么决定。文件名日期取记录时间戳的 UTC 日期。它不记录经验教训、最佳实践、用户偏好。
- **一份不分日期的文件** `LESSONS.md`：存**整个项目的经验教训**，所有日期都往这一份里记，不按日拆文件。内容是「踩了什么坑、为什么、下次怎么做」，不记录当天做了哪些工作。

两类文件都由 dsh-memory 从 L2 记录派生（日文件取工作类事件，`LESSONS.md` 取 `event_type="postmortem"`），写入前会先写 `.tmp` 再原子替换。要新增内容时用 `memory_add` 写进记忆库（工作用 `fix` / `decision` / `fact` 等，教训用 `postmortem`），不要直接手改这两个文件——手改的内容会被下一次派生覆盖。

不要写单文件 `.agents/memory/MEMORY.md`（旧布局，插件首次写入时会自动迁移并删除），也不要写回仓库根目录的 `DSH_MEMORY.md`。