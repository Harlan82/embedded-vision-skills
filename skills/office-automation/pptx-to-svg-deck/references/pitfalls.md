# 踩过的坑与修法（按出现顺序）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 表格位置错乱 | graphicFrame 用 `p:xfrm` | `read_xfrm` 加回退 |
| 2 | layout 背景图没并入 | rels 路径拼错 | `d + '/_rels/' + f + '.rels'` |
| 3 | 卡片白底盖住插画 | `a:noFill` 被 `p:style` fillRef 覆盖 | 只有 spPr 完全无 fill 才用 style |
| 4 | 字体族双引号截断 style | 外层 style 用双引号 | FONT_STACK 全单引号 |
| 5 | 颜色偏亮（D2480E→EA9142） | sRGB→linear 往返 | 去掉往返 |
| 6 | 图片 crop 溢出遮挡 | 未裁剪 | `picture()` 无条件 clipPath |
| 7 | 气泡尾巴方向错/重复 | 尾尖坐标 | `cx + a1*w/2`；重叠气泡只留一个 `_tail` |
| 8 | 跨页渐变 id 冲突 | `url(#id)` 全文档查找 | `gid = "gr%d_%s" % (页, hash)` |
| 9 | 隐藏形状/组内隐藏仍渲染 | hidden 未读/未下传 | 读 `p:cNvPr hidden="1"`，组 hidden 下传 |
| 10 | layout 形状与页面 id 撞号（出现两个视频卡） | 同一 id 空间 | layout 形状 id 加 `L` 前缀 |
| 11 | 标题投影丢失 | 阴影写在 run 的 `a:effectLst` | 读 run 级 `outerShdw` |
| 12 | 项目符号方块/三角大小不对 | Wingdings 字体缺失 | CSS 伪元素画 `.bu.sq/.cir/.dia/.arr` |
| 13 | 首行文字偏低 | 段落无字号，默认 16px strut | 段落带 `font-size = max(run sz)` |
| 14 | 答案在翻页瞬间露出 | `riseIn` 特异性压过 `.sh.step` | 用 `html.js .slide.active .sh.step` 压过 |
| 15 | 播放按钮压住封面文字 | 按钮居中偏右 | `.v-open` 移到右下角 |
| 16 | custGeom 全塌成矩形 | 只认 prstGeom | 解析 `a:custGeom/a:pathLst`（moveTo/lnTo/cubicBezTo/close） |
| 17 | custGeom 路径塌成一点 | 缩放 `n()` 取整 | `"%.8f" % sx` |
| 18 | 表格样式丢失 | 样式在 `tableStyles.xml` 命名样式里 | 补 wholeTbl/band/firstRow 解析 |
| 19 | 自动编号显示字面 "num" | `buAutoNum circleNumDbPlain` | 映射 ①②③… |
| 20 | WordArt 描边丢失 | run 级 outline | 补 `-webkit-text-stroke` + `paint-order:stroke fill` |
| 21 | 竖屏/方形视频被拉伸或留大黑边 | 弹窗只有 16:9 | `data-fit=portrait/square/land` + `.vmodal.square` |
| 22 | 标题左侧橙色竖条消失 | 形状用 `<a:grpFill/>` 继承组填充 | `read_group` 读 `p:grpSpPr` 填充并下发给带 `_grpfill` 的子形状 |
| 23 | 心形/乘号/右箭头变成矩形 | 预设形状未支持 | `preset_shape()`：heart 标准路径；mathMultiply 两根 ±45° 圆角条（占框 67%）；rightArrow 用 adj1/adj2 |
| 24 | ◆ 太小、✓ 变成空方框、空段落也出符号 | Wingdings 映射不全 | `u→dia`（CSS 旋转方块 .56em）、`ü→✓`；`if p["bullet"] and body.strip()` |
| 25 | 整页空白只剩橙色条 | PPT 里带退出动画的「幕布」形状压在最上层 | `DROP = {页: [id]}` 丢弃，直接显示底层内容 |
| 26 | 换行比参考图多一行 | Chrome 的微软雅黑比参考渲染器字形宽 ~7% | 不修；属已知差异，汇报时说明 |
| 27 | 无头截图里翻牌/进度环不动 | virtual-time 不推进 CSS transition | 验证时注入 `transition:none!important` 看终态 |

## 校验口径

- `verify.py`：页数、视频卡数量/位置/文件存在、占位文案已替换、step 元素数、资源引用全部命中、形状 id 唯一。
- `audit.py`：后绘制的不透明形状与文字框重叠 > 0 的列表。游戏页卡片、标签压图属预期。
- `diff.py`：逐页差异像素占比（阈值 18）。参考图 1920×1080，截图必须同尺寸，否则缩放会虚增差异。
- 差异高的页优先排查：视频卡页（封面裁切+按钮）、游戏页、大字号标题页、文字换行差异。

## 28. 放大镜（逐字鱼眼）五个坑
- **反馈漂移**：每帧用 `getBoundingClientRect()` 取字符中心再算位移，量到的是已经位移过的位置，正反馈累积，字符会越飘越远（「师」飘到「10」后面）。修法：基准改用 `offsetLeft/offsetTop/offsetWidth/offsetHeight`（transform 不改布局量），每帧现读，既无漂移也不会因字体晚加载/入场动画而缓存过期；`.tb` 必须 `position:relative`。
- **合成层叠字（最隐蔽）**：给 `.mgc` 写 `will-change:transform` 后，祖先 `.slide` 的 `transform:scale(s)` 会让每字的合成层渲染位置与 DOM rect 不一致——DOM 量出来 gap=1~2px，截图却整行叠在一起，字号越大越严重（96px 标题叠成一团，32px 正文才勉强正常）。修法：`.mgc` 不加 `will-change`。
- **挤字**：只 `scale(k)` 不改间距，放大的字会盖住邻字；连续橡皮膜位移 `translateX(±AMP·σ·√(π/2)·erf(...))` 在字宽≠字距（大字号、数字/标点混排）时也对不齐。修法：按行离散重排——以光标字为锚，左右逐字累积「上一字放大后右缘 + 放大后的原字距 + 额外字距 0.14·字宽·(k−1) + 本字半宽」，再整行按 ay 上下推开 5px。
- **宽度塌缩**：段落 `text-indent` 为负（悬挂缩进项目符号页）时，`display:inline-block` 的子元素宽度会算成 2px。修法：`.tb .mgc{text-indent:0}`。
- **空白变宽**：把 "老师  " 拆成 老/师 + 两个独立空格文本节点后，浏览器不再合并，整行右移 13px。修法：连续空白作为一个文本节点原样插回。
- **测试口径**：无头 `--dump-dom` 不跑 `requestAnimationFrame`，要手动调 `magApply()`；无头下要 `transition:none!important` 再看终态；DOM rect 贴合不代表渲染贴合，必须截图看像素（合成层 bug 只能靠截图发现）。
