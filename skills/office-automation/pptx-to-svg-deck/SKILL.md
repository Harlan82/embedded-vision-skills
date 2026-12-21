---
name: pptx-to-svg-deck
description: 把中文课件 PPTX 转成单文件夹可交互 SVG/HTML 演示页（1280x720 精确还原、点击放大播放视频、分步揭示答案、可交互记忆翻牌游戏），并做逐页差异比对与自检。适用于「把课件转成 SVG/动画风格演示页」「PPT 转网页课件」「视频卡/翻翻乐/先出题再出答案」这类任务。
---

# PPTX → 交互式 SVG 演示页

把一个 PPTX 课件 + 若干视频，转成 `index.html` + `assets/media/` 的网页演示页。
页面是逐页 1280×720 的 SVG（文字用 `foreignObject`），自带翻页、视频弹窗、分步动画与校验脚本。

## 硬规则（用户反复强调，交付前逐条自查）

1. **视频必须挂在正确页、必须点击才放大播放**：不点开只显示封面 + 右下角圆形播放按钮；翻页时所有 `<video>` 先 `pause()`；不允许自动播放。
2. **画面不允许任何遮挡**：不能图片盖文字，也不能文字盖图片。`audit.py` 会列出「后绘制的不透明形状压住前面文字」的候选，逐条判断是设计如此（如标签压在图片上）还是真 bug。
3. **有题目的页先出题目、再出答案**：用 `STEPS` 分组，第 1 组进页即显示，其余每点一下出一组。
4. **教案/学习单不用管**；备选视频若课件里没有对应页，先问用户挂哪页或是否加页，不要擅自加页。
5. **交付要说明**：成品是「文件夹」（`index.html` + `assets/`），必须整体拷贝；只发 html 会丢图丢视频。

## 流水线

```bash
SK=~/.workbuddy/skills/pptx-to-svg-deck/scripts
# 1) 建 build 目录（paths.py + config.py 骨架）
# <work> 换成你自己的课程目录（示例：./work/course）
python $SK/newdeck.py --pptx "<work>/xx-课件.pptx" --out "<work>/xx-SVG演示" --build "<work>/.build"
cd "<work>/.build"
python $SK/pptx_deck.py          # PPTX -> deck.json + assets/media/mNN.png
# 2) 看 deck.json，填 config.py（见下）
python $SK/render.py             # deck.json + config.py -> index.html
python $SK/verify.py             # 静态自检：页数/视频卡/资源/分步/id 唯一
python $SK/audit.py              # 遮挡审计
# 3) 参考图与逐页比对
slidep screenshot --from-disk "<pptx>" --page-index N --out ref/pNN.png   # N 从 0 开始
python $SK/shots.py              # 无头 Edge 截全部页（1920x1080）+ diff.py
```

`build/ref/pNN.png` 是 1 起始编号，`slidep --page-index` 是 0 起始，别错位。
`shots.py` 截图时禁用 CSS 动画并把 `.sh.step` 全部设为 shown，得到的是页面「终态」。

### 视频转码（ffmpeg 在 imageio_ffmpeg 里）

```bash
FF=~/.workbuddy/binaries/python/versions/3.14.3/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe
"$FF" -y -i in.mp4 -c:v libx264 -preset veryfast -crf 24 \
  -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:a aac -b:a 128k -movflags +faststart out.mp4
# 封面： -ss 3 -i in.mp4 -frames:v 1 -vf "scale=540:960" cover.png
```
先 `ffmpeg -i` 看源分辨率：竖屏 1080×1920 → `scale=720:1280`；方形 2160² → `scale=1080:1080`；超宽 2:1 → `scale=1600:800`。宽高必须偶数。转码用 `run_in_background`。

## config.py 字段

| 字段 | 含义 |
|---|---|
| `TITLE` | 页面标题 |
| `VIDEOS` | `页: {"poster_id": 形状id, "src": "assets/media/v_p8.mp4", "fit": "land"\|"portrait"\|"square"}`。`poster_id` 是该页 PPT 里的封面图 id，渲染时替换成视频卡 |
| `EXTRA_CARDS` | PPT 里没有封面图的页，注入一张卡片 `{"id","box":[x,y,w,h],"poster","src","portrait","caption"}` |
| `TEXT_FIX` | `页: {形状id: {"para": 段落序号, "text": "点击画面，放大播放"}}`，替换「视频在课程资料包中打开」这类占位句 |
| `STEPS` | `页: [[第1组], [第2组], ...]`，元素是形状 id；第 1 组进页可见 |
| `GAME` | 翻翻乐：`页: {"sec": 30, "hide": [id...], "cards": [{"no","box","img","label","ids":[...]}]}`；`ids` 是这张卡在 PPT 里的「底板+图+文字」三个形状，由 HTML 卡片接管 |
| `DROP` | `页: [id...]`，只服务于 PPT 点击动画（如带退出动画的幕布）且会盖住整页的形状，直接丢弃 |

## 翻翻乐（记忆翻牌）行为

进页 8 张卡正面朝上（图 + 名称），右上角 30s 倒计时（进度环 + 数字，≤10s 变红脉冲）；
倒计时到 0 → 卡片错峰 70ms 逐张翻到背面（大数字 1–8）；之后点一张翻一张（`over` 态才可点）；
右上角 ↻ 按钮重新计时；离开页面计时停止，回来重新开始。卡片点击 `stopPropagation`，空白处点击仍是下一页。
封面图直接用 PPT 里那 8 张物品 PNG（已是透明底），无需白底抠图。

## 文字放大镜（逐字鱼眼，render.py 自带，无需配置）

工具栏第 3 个按钮（或 `M` 键）切换 `body.magon`。开启后鼠标移到任意 `.tb` 文字块：
- 把文本节点拆成逐字 `span.mgc`（`display:inline-block;text-indent:0`），空白串原样保留为一个文本节点；
- 每字 `k = 1 + 0.34·exp(-dx²/2σ²)·exp(-dy²/2sy²)`，σ=86 本地 px，sy=max(行高·0.9, 26)；
- **离散重排**（不是连续橡皮膜位移）：按行分组，光标落在某字内则以该字中心为锚，落在字间则以光标 x 为界；左右逐字累积 `新中心 = 上一字右缘 + 放大后的原字距 + 额外字距 0.14·字宽·(k−1) + 本字半宽`，相邻框恒不重叠；整行再按 ay 上下推开（最多 5px），不压上下行；
- 基准**每帧读 `offsetLeft/offsetTop/offsetWidth/offsetHeight`**（transform 不影响这些布局量，天然不漂移），不要缓存 `getBoundingClientRect`，也不要读带 transform 的 rect；
- 离开文字 / 翻页 / 开视频时 `magRestore()` 用保存的 innerHTML 还原。

参数在 `render.py` 的 `MAG_AMP / MAG_SIG / MAG_EXTRA / MAG_PUSH`（想更克制就调小 AMP）。验证时无头 dump-dom 不跑 rAF，要手动调 `magApply()`；逐字对比按节点文本对齐（空白节点不算 `.mgc`）。

## 已知坑（都在脚本里修好了，改脚本前先读 references/pitfalls.md）

- 坐标：1px = 9525EMU，1280×720 端到端一套坐标系。
- 颜色全程留 sRGB，不要做 sRGB→linear 往返（会偏亮）。
- 渐变 id 必须按页唯一（`gr{页}_{hash}`）：一个 HTML 里有 N 个 `<svg>` 根，`url(#id)` 是全文档查找。
- 组合填充 `<a:grpFill/>` 要继承 `p:grpSpPr` 的填充（标题左侧橙色竖条就靠它）。
- 预设形状 `heart` / `mathMultiply` / `rightArrow` 不能退化成矩形（`preset_shape()`）。
- `p:style` 的 `fillRef idx=2` 是渐变不是纯色；`spPr` 有显式 `a:noFill` 时不能被 style 覆盖。
- `p:cNvPr hidden="1"` 要跳过；组的 hidden 要下传。
- 文字自适应：`textfit.json`（若存在）存 `{scale, grow}`；段落要带 run 字号，否则首行偏低。
- Wingdings 项目符号用 CSS 伪元素画：`l`● `n`■ `u`◆(dia) `Ø`➢ `ü`✓；空段落不画符号。
- 分步动画特异性：`html.js .slide.active .sh.step{animation:none;opacity:0;visibility:hidden}` 要压过 `riseIn`。
- 弹窗比例：`.vmodal.land`(16:9) / `.portrait`(9:16) / `.square`(1:1)，`data-fit` 决定。
- 无头浏览器 `--virtual-time-budget` 不推进 CSS transition：验证翻转/进度环时要临时注入 `transition:none!important` 再看终态，不要误判成 bug。
- 逐字拆分的两个隐蔽坑：①段落有 `text-indent:-30px` 时 inline-block 子元素宽度塌成 2px（整行叠成一团），必须给 `.mgc{text-indent:0}`；②把连续空格拆成多个文本节点会从 1 个空格变 2 个空格宽（整行右移 13px），空白必须整串保留。
- 逐字拆分第三个坑：`.mgc` 不能写 `will-change:transform`——祖先 `.slide` 有 `transform:scale(s)` 时，每个字的合成层渲染位置会和 DOM rect 对不上（rect 测得刚好贴合，截图却叠成一团，96px 大字最明显）；`.tb` 要 `position:relative`，`offsetLeft/offsetWidth` 才相对 `.tb`。

## 交付

- `present_files` 打开 `index.html`；汇报页数、视频卡位置与体积、分步页清单、差异均值（`shots.py` 输出）与已知差异来源（视频卡/游戏页/中文字宽导致的换行差异）。
- 页面里有大字号标题时，差异均值会比纯图文课件高（2~3% → 7~8%），这是 Chrome 与参考渲染器字形宽度不同，不是布局错。
- 每个课件做完在 workspace `.workbuddy/memory/YYYY-MM-DD.md` 记一条：页数、视频、新踩的坑与修法。
