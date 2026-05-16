#  PPG 调制信号治理实施路线

## 1. 当前项目要解决的问题

本项目要解决的是：在 green、red、IR 三通道 PPG 都受到调制/污染的情况下，尽可能恢复稳定的心搏周期结构，并为后续 HR 与 SpO2/R 值估计提供更可信的输入。

当前样例数据的主要现象是：

- red 和 IR 的视觉主峰被慢调制主导，表现为约 3-4 s 一个大波峰。
- green 也受到污染，但仍能看到约 1 s 左右的心搏细节。
- 频域诊断显示三通道存在共同慢调制峰，约 0.305 Hz，对应周期约 3.28 s。
- red/IR 的慢调制带功率远高于心搏带功率，因此真实心搏没有消失，但被低频共同调制压住。
- 日志 timestamp 存在突发/成簇写入现象，不能用相邻 timestamp 中位数代表采样率；当前主链应使用约 50 Hz 的统一采样时间轴。

因此，本阶段目标不是直接输出最终 SpO2，而是先建立可验证的算法治理链路：

1. 证明心搏成分仍可见。
2. 量化慢调制压制程度。
3. 逐步降低慢调制影响。
4. 用 green 建立心搏锚点。
5. 在 green beat window 内恢复 red/IR 的稳定 AC 特征。
6. 对 red/IR 投影做质量门扫描、轻量延迟校正和窗口级 R 特征汇总。
7. 再进入受保护 ANC、DST-like ratio sweep 与血氧标定。

## 2. 实施总顺序

### 第 0 步：固定时间轴与原始诊断

目的：避免后续所有频域、窗口、滤波和 ANC 逻辑被错误采样率带偏。

已完成内容：

- `ppg_raw_analysis.py` 已修正为使用包序号/总时长推断 50 Hz 采样时间轴。
- ACC motion rolling window 已改为基于 50 Hz 计算。
- `ppg_modulation_diagnosis.py` 已能证明 0.3 Hz 左右共同慢调制的存在。

### 第 1 步：固化 baseline metrics + dashboard

目的：在任何算法治理前，先保存原始数据的固定基线。后续每一个算法版本都必须与这套基线比较。

应输出：

- 全局频域指标。
- 滑窗指标。
- 跨通道相关性。
- 原始波形、慢调制带、心搏带和 PSD 可视化 dashboard。

核心指标：

- `slow_peak_hz`
- `heart_peak_hz`
- `estimated_hr_bpm`
- `slow_to_heart_power_ratio`
- `heart_peak_prominence_db`
- `slow_band_corr`
- `heart_band_corr`
- `quality_score`

当前样例数据的参考基线：

- red 慢调制峰约 0.305 Hz，慢调制/心搏功率比约 29-30x。
- IR 慢调制峰约 0.305 Hz，慢调制/心搏功率比约 25-26x。
- green 慢调制峰约 0.305 Hz，慢调制/心搏功率比约 5-6x。
- 心搏峰约 1.25 Hz，对应约 75 bpm。

### 第 1 阶段：预处理和分频视图

目的：把原始 txt 数据整理成后续算法可以复用的标准中间层，而不是只在图上观察。

当前实现：

- baseline 脚本：`0ppg_baseline_metrics.py`
- 预处理脚本：`1ppg_preprocess.py`
- 配置方式：所有输入、输出、窗口长度、频段、是否显示图像都在脚本顶部常量中修改。
- 输出目录：`preprocess_outputs/`

处理内容：

1. 使用包序号补齐完整 50 Hz 均匀采样网格。
2. 对缺失样本做线性插值，并记录 `observed_mask`。
3. 对每个 PPG 通道估计 `dc` / envelope。
4. 计算 `ac = (raw - dc) / dc`。
5. 计算 `log_od = -log(raw / dc)`。
6. 从 AC 中分离 `slow band = 0.15-0.45 Hz`。
7. 从 AC 中分离 `heart band = 0.70-1.80 Hz`。
8. 输出分频视图、频域指标、相关性矩阵和可复用 `.npz` 数据。

当前输出：

- `preprocess_outputs/preprocessed_ppg.npz`
- `preprocess_outputs/preprocessed_ppg_preview.csv`
- `preprocess_outputs/preprocess_metrics_summary.json`
- `preprocess_outputs/preprocess_frequency_view.png`

当前样例数据的预处理后检查结果：

- 序号估计缺失样本数为 70，实际插值补齐样本数为 70。
- AC normalized 后三通道仍能看到共同慢调制峰 0.305 Hz。
- AC normalized 后三通道仍能看到约 1.257 Hz 心搏峰，对应约 75.4 bpm。
- red/IR 的慢调制仍明显强于心搏，是下一阶段慢调制治理的主要目标。

### 第 2 步：慢调制治理

目的：优先削弱 0.15-0.45 Hz 的共同慢调制，让约 1 Hz 的真实心搏结构浮出来。

当前实现：

- 脚本：`2ppg_slow_modulation_suppression.py`
- 输入：`preprocess_outputs/preprocessed_ppg.npz`
- 输出目录：`slow_modulation_outputs/`

已实现三种方法对比：

1. 诊断版 bandstop/high-pass，对慢调制频段做可控削弱。
2. partial slow subtraction，从 AC 中减去一部分 0.15-0.45 Hz 慢调制成分。
3. 三通道 common-mode removal，用三通道共同 slow 分量做抵消。

验收指标：

- `slow_to_heart_power_ratio` 明显下降。
- `heart_peak_hz` 保持稳定。
- `heart_peak_prominence_db` 上升。
- heart band 跨通道相关性不下降。
- 可视化上 red/IR 不再主要表现为 3-4 s 大波峰。

当前输出：

- `slow_modulation_outputs/slow_modulation_metrics.json`
- `slow_modulation_outputs/r_proxy_window_metrics.csv`
- `slow_modulation_outputs/recommended_cleaned_ppg.npz`
- `slow_modulation_outputs/all_slow_suppression_methods.npz`
- `slow_modulation_outputs/slow_modulation_method_summary.png`
- `slow_modulation_outputs/recommended_slow_suppression_dashboard.png`
- `slow_modulation_outputs/aligned_ac_before_after.png`

当前样例数据结果：

- 当前指标推荐方法为 `bandstop_full`。
- red slow/heart 从 22.22x 降到 0.05x，heart retention 为 0.993。
- IR slow/heart 从 19.56x 降到 0.05x，heart retention 为 0.994。
- green slow/heart 从 5.36x 降到 0.01x，heart retention 为 0.998。
- red/IR heart-band correlation 保持约 0.990，red/IR heart lag 为 0 ms。
- 窗口级 R proxy 均值约 0.884，CV 约 0.033，治理前后基本不变，说明当前慢调制治理没有明显破坏 red/IR 心搏幅度比例。

注意：`bandstop_full` 是当前数据上最强的慢调制压制方法，但也是最激进的方法。后续如果遇到低心率人群、慢心率接近 0.45-0.70 Hz，需重新评估慢调制频段边界，避免误伤真实心搏。

#### 第 2 阶段如何看处理后的波形

优先看两张图：

- `recommended_slow_suppression_dashboard.png`：总览图。用于同时看 AC 前后、slow band 前后、heart band 前后、PSD 前后和窗口级 R proxy。
- `aligned_ac_before_after.png`：肉眼对比图。上排是治理前 AC，下排是治理后 AC；三列分别是 red、IR、green；同一通道上下两张图使用治理前 AC 作为归一化参考，所以可以直接观察 3-4 s 大起伏是否被压低，以及约 1 s 的心搏细节是否仍保留。

当前阶段的结论是：三通道已经被整理成“可继续计算心搏特征”的状态，但还不是最终可直接输出 SpO2 的状态。现在的 `clean_ac` 更适合进入下一步 green peak detection、beat window、red/IR beat-synchronous projection 和 R 值稳定性验证。

#### AC 和 DC 应处理到什么状态

`DC` 可以理解为 PPG 的慢变化基线，主要包含皮肤接触、光路、佩戴压力、整体透光量和很慢的包络变化。理想状态下，DC 应该平滑、缓慢，不应跟着每 1 秒左右的心搏峰一起明显上下跳。如果 DC 估计窗口太短，会把真实心搏也当成基线吃掉；如果窗口太长，又可能跟不上明显的佩戴/调制变化。

`AC` 可以理解为相对脉动成分，当前代码中主要使用：

`ac = (raw - dc) / dc`

这样做的目的不是把波形抹平，而是去掉每个通道不同的绝对光强量级，让 red、IR、green 都变成“相对于自身 DC 的微小脉动”。只要 DC 的估计窗口明显长于心搏周期，green 里那些约 1 s 的小凸起不会被 normalize 抹掉；真正要避免的是把 DC/envelope 估计得过短、过贴近原始波形。

第 2 阶段治理后的 AC 目标状态：

- 0.15-0.45 Hz 的慢调制被明显削弱。
- 0.70-1.80 Hz 的心搏带能量尽量保留。
- red/IR 不再主要表现为 3-4 s 一轮的大波峰。
- green 的心搏细节仍清楚，后续可以作为 beat timing 锚点。
- red/IR 的心搏带相位关系稳定，不能因为滤波导致明显错位。

#### 如何判断 R 较稳定且存在血氧特征

当前阶段的 R 还只是 `R proxy`，不是最终临床 SpO2 的 R，也不能直接换算血氧。它的作用是提前检查 red/IR 的相对心搏幅度有没有被算法破坏。

可以认为“开始具备血氧特征”的最低条件是：

- red 和 IR 在 heart band 中都有稳定的心搏成分。
- red/IR 的 heart-band 相关性高，且相位延迟接近 0 或稳定。
- `R proxy = RMS(red heart) / RMS(IR heart)` 在滑窗内波动小。
- `R proxy` 不应明显跟 0.3 Hz 慢调制强度一起上下漂。
- 慢调制治理后，`heart_power_retention` 不能明显下降。

当前样例里 `red_ir_heart_corr` 约 0.990，`red_ir_heart_lag_ms` 为 0 ms，`R proxy CV` 约 0.033，说明 red/IR 的心搏带相对关系目前没有被第 2 阶段破坏。但这只能说明“后续做 R 值估计有基础”，还不能说明已经完成血氧估计。

#### `slow_modulation_metrics.json` 指标解释

`recommended_method`：当前脚本根据综合评分自动推荐的方法。这个推荐只代表当前样例数据和当前评分规则下的最优，不代表所有场景都固定使用同一方法。

`method_score`：方法综合分。主要奖励慢调制压制、心搏能量保留、green 心搏保留和 R proxy 稳定。分数越高越适合当前数据，但它是工程评分，不是医学指标。

`slow_peak_hz`：0.15-0.45 Hz 慢调制频段里最强的频率。当前约 0.305 Hz，对应约 3.28 s 一轮的大起伏。

`slow_peak_period_seconds`：慢调制周期，等于 `1 / slow_peak_hz`。它能把频率换成肉眼更容易理解的“几秒一个波峰”。

`heart_peak_hz`：0.70-1.80 Hz 心搏频段里最强的频率。当前约 1.257 Hz。

`estimated_hr_bpm`：由 `heart_peak_hz * 60` 得到的估计心率。当前约 75 bpm。

`slow_power`：慢调制频段的能量。第 2 阶段希望它明显下降。

`heart_power`：心搏频段的能量。第 2 阶段希望它尽量保持，而不是被慢调制治理一起滤掉。

`slow_band_rms`：慢调制频段的均方根幅度，可以理解为慢调制波动强度。

`heart_band_rms`：心搏频段的均方根幅度，可以理解为心搏波动强度。

`slow_to_heart_power_ratio`：慢调制能量 / 心搏能量，是当前最重要的污染强度指标。数值越大，说明 3-4 s 的慢调制越压过约 1 s 的心搏；治理后应明显下降。

`heart_peak_prominence_db`：心搏主峰相对于心搏频段背景的突出程度。越高代表心搏频率在频谱上越清楚。

`residual_slow_fraction`：治理后的慢调制能量 / 治理前慢调制能量。越低越好。例如 0.002 表示只剩约 0.2% 的慢调制能量。

`heart_power_retention`：治理后的心搏能量 / 治理前心搏能量。越接近 1 越好。若明显低于 0.90，需要警惕算法误伤了真实心搏。

`heart_peak_shift_bpm`：治理后心搏主峰相对治理前偏移了多少 bpm。理想状态应接近 0，表示治理没有把心率主峰带偏。

`slow_band_corr`：三通道在慢调制频段的相关性矩阵。治理前如果三通道都强相关，说明它们受到共同慢调制影响。治理后如果慢调制残留已经很小，这个相关性本身的重要性会下降。

`heart_band_corr`：三通道在心搏频段的相关性矩阵。治理后应保持较高，尤其 red 和 IR 不应明显下降。

`red_ir_heart_corr`：red 与 IR 在心搏频段的相关性。越接近 1，说明两者心搏形态越同步；当前约 0.990 是好的信号。

`red_ir_heart_lag_ms`：red 与 IR 心搏带之间的时间延迟，单位毫秒。越接近 0 越好；如果稳定但有小延迟，也可以在后续 beat-synchronous projection 中处理。

#### `r_proxy_window_metrics.csv` 指标解释

`method`：对应的方法名，例如 `input_ac`、`bandstop_full`。

`window_start_seconds` / `window_end_seconds` / `window_center_seconds`：滑动窗口的起点、终点和中心时间。当前使用 30 s 窗口、10 s 步进。

`red_heart_rms`：该窗口内 red 心搏带的 RMS 幅度。

`ir_heart_rms`：该窗口内 IR 心搏带的 RMS 幅度。

`r_heart_rms`：窗口级 R proxy，计算方式为 `RMS(red heart) / RMS(IR heart)`。它用于观察 red/IR 相对心搏幅度是否稳定。

`red_ir_slow_strength`：该窗口内 red 和 IR 慢调制强度的平均值。它用于检查 R proxy 是否仍被慢调制拖着走。

`r_heart_rms_mean`：所有窗口 R proxy 的均值。

`r_heart_rms_std`：所有窗口 R proxy 的标准差，越低表示窗口间波动越小。

`r_heart_rms_cv`：`std / mean`，即变异系数。它比标准差更适合比较不同幅度尺度下的稳定性，越低越好。

`r_heart_rms_mad`：R proxy 的 median absolute deviation，抗异常值能力比标准差更强，越低越好。

`r_slow_coupling`：R proxy 与慢调制强度的相关性。绝对值越接近 0 越好，表示 R proxy 不再明显受慢调制牵引；正负号只表示同向或反向，重点看绝对值。

#### 第 2 阶段输出文件解释

`recommended_cleaned_ppg.npz`：推荐方法输出的可复用数据。包含 `red_clean_ac`、`ir_clean_ac`、`green_clean_ac`，以及每个通道重新分离出的 `clean_slow` 和 `clean_heart`。

`all_slow_suppression_methods.npz`：所有候选方法的 AC 输出。用于后续横向比较或回放不同方法。

`slow_modulation_method_summary.png`：方法对比图。主要看 slow/heart 是否下降、heart retention 是否接近 1、R proxy CV 是否稳定。

`recommended_slow_suppression_dashboard.png`：推荐方法总览图。主要看治理前后 AC、slow band、heart band、PSD 和 R proxy 时间线。

`aligned_ac_before_after.png`：分通道 AC 前后对齐图。用于肉眼确认 red、IR、green 治理前后的 AC 是否真的从慢调制主导变成更接近心搏主导。

### 第 3 步：green 心搏锚点

目的：用污染较轻、心搏更清晰的 green 通道建立 beat timing，而不是让 red/IR 自由找峰。

当前实现：

- 脚本：`3ppg_green_beat_anchor.py`
- 输入：`slow_modulation_outputs/recommended_cleaned_ppg.npz`
- 输出目录：`green_beat_outputs/`

流程：

1. green 预处理。
2. heart band filter。
3. peak detection。
4. beat interval sanity check。
5. green pulse template。
6. 每拍质量评分。

当前脚本的具体做法：

1. 读取 `green_clean_ac` 和 `green_clean_heart`。
2. 对 `green_clean_heart` 做 z-score 和轻微平滑。
3. 自动选择 peak polarity，当前样例选择 `positive`。
4. 使用 peak distance 和 prominence 约束检测 green 心搏峰。
5. 按每个峰截取 `-0.35s ~ +0.55s` 的 beat segment。
6. 用通过基础筛选的 beat 生成 median template。
7. 对每一拍计算 interval、instant HR、template correlation、peak prominence 和 segment RMS 幅度一致性。
8. 输出有效 beat anchor，供下一阶段 red/IR beat-synchronous projection 使用。

验收指标：

- green estimated HR 与 PSD 主峰一致。
- beat interval CV 可控。
- green template correlation 稳定。
- beat overlay 中主要形态能对齐。

当前输出：

- `green_beat_outputs/green_beat_metrics.json`
- `green_beat_outputs/green_beat_table.csv`
- `green_beat_outputs/green_beat_anchor.npz`
- `green_beat_outputs/green_peak_detection.png`
- `green_beat_outputs/green_beat_overlay.png`
- `green_beat_outputs/green_quality_timeline.png`

当前样例数据结果：

- PSD heart peak 为 1.257 Hz，对应约 75.4 bpm。
- green peak 检测得到 609 个候选心搏锚点。
- 质量筛选后有效 beat 为 604 个，有效比例约 0.992。
- peak HR 中位数约 75.9 bpm，与 PSD HR 基本一致。
- IBI 中位数约 0.790 s，IBI CV 约 0.030。
- template correlation 中位数约 0.990，p05 约 0.928。
- peak prominence 中位数约 2.76 z。
- 幅度一致性门限剔除了 2 个 segment RMS 异常的 beat。

#### 第 3 阶段如何看图

`green_peak_detection.png`：上图是 green cleaned AC 的时域背景，下图是在 green heart-band 上标出的有效心搏锚点。理想状态是锚点约每 0.8 s 一个，不能跟 3-4 s 慢调制走。

`green_beat_overlay.png`：把有效 beat 按锚点对齐后叠加。绿色细线是单拍，黑色粗线是 median template。理想状态是大多数单拍围绕模板聚在一起，而不是散成一团。

`green_quality_timeline.png`：按时间展示每拍质量。包括 instant HR、template correlation、peak prominence、segment RMS 幅度一致性。红色叉表示被剔除的 beat。

#### 第 3 阶段指标解释

`selected_polarity`：实际用于找峰的方向。当前为 `positive`，表示使用 green heart-band 的正峰作为心搏锚点。

`detected_peak_count`：初步检测到的 green 心搏峰数量。

`valid_beat_count`：通过所有质量筛选的心搏数量。

`valid_beat_fraction`：有效 beat 比例，等于 `valid_beat_count / detected_peak_count`。越高说明这段 green 信号越适合作为心搏锚点。

`median_interval_seconds`：有效 beat 的中位峰间期，也就是典型一拍间隔。

`interval_cv`：峰间期变异系数，等于峰间期标准差 / 平均值。越低表示心搏锚点越稳定。

`median_hr_bpm`：由峰间期换算出的中位心率。

`peak_vs_psd_hr_delta_bpm`：peak detection 得到的 HR 与 PSD 主峰 HR 的差值。越接近 0，说明时域找峰和频域心率互相验证。

`template_corr_median`：每一拍与 green median template 的相关性中位数。越接近 1，说明单拍形态越稳定。

`template_corr_p05`：template correlation 的 5 分位数，用于观察较差的那部分 beat 是否仍然可接受。

`peak_prominence_median_z`：峰突出度中位数。突出度越高，说明峰相对周围波形越明确。

`segment_rms_median_z`：beat segment 的 RMS 幅度中位数。用于观察单拍幅度的整体水平。

`segment_rms_robust_z_p95`：beat segment RMS 的鲁棒 z-score 绝对值 95 分位数。越低表示单拍幅度越一致。

`amplitude_rejected_count`：因为 beat segment 幅度异常而被剔除的 beat 数量。这样可以避免“形状相关性高但幅度明显异常”的拍进入后续 red/IR 投影。

#### `green_beat_table.csv` 字段解释

`beat_index`：心搏序号。

`peak_sample` / `peak_time_seconds`：心搏锚点所在的采样点和时间。

`peak_value_z`：锚点处的 green heart-band z-score 值。

`peak_prominence_z`：峰突出度。

`previous_interval_seconds` / `next_interval_seconds`：当前峰与前后峰之间的时间间隔。

`local_interval_seconds`：当前 beat 的局部峰间期估计。

`instant_hr_bpm`：由 `local_interval_seconds` 换算的瞬时心率。

`template_corr`：该 beat segment 与 median template 的相关性。

`segment_rms_z`：该 beat segment 的 RMS 幅度。

`segment_rms_robust_z`：该 beat segment RMS 相对整体 beat RMS 的鲁棒 z-score。

`full_window_available`：该峰前后是否有完整的 beat window。

`interval_ok`：峰间期是否落在合理 HR 范围内。

`prominence_ok`：峰突出度是否达到门限。

`template_corr_ok`：模板相关性是否达到门限。

`amplitude_ok`：beat segment 幅度是否未出现明显异常。

`is_valid`：该 beat 是否最终可用。

#### 第 3 阶段输出文件解释

`green_beat_anchor.npz`：下一阶段最重要的中间文件。包含 `valid_peak_samples`、`valid_peak_times_seconds`、`green_heart_template`、`green_heart_segments_valid` 等内容。

`green_beat_table.csv`：逐拍质量表，便于检查哪些 beat 被使用、哪些被剔除。

`green_beat_metrics.json`：第 3 阶段整体质量指标。

注意：第 3 阶段成功不等于 red/IR 已经可以直接算最终 R 值。它解决的是“每一拍发生在哪里”这个问题。下一阶段需要在这些 green beat window 内提取 red/IR 的同步 AC 幅度，才能进入更稳定的 R 值估计。

### 第 4 步：red/IR beat-synchronous projection

目的：在 green beat window 内估计 red/IR 的稳定 AC 振幅，避免 red/IR 被慢调制伪峰带偏。

当前实现：

- 脚本：`4ppg_red_ir_beat_projection.py`
- 输入 1：`slow_modulation_outputs/recommended_cleaned_ppg.npz`
- 输入 2：`green_beat_outputs/green_beat_anchor.npz`
- 输出目录：`red_ir_projection_outputs/`

流程：

1. 使用 green peak 建立每拍窗口。
2. 将 green template 投影到 red/IR。
3. 得到 `aR`、`aIR`。
4. 计算 `Rproj = abs(aR) / abs(aIR)`。
5. 输出逐拍 R、red/IR 相关性、幅度质量门和离群标记。

注意：当前 `aR`、`aIR` 来自 `red_clean_heart`、`ir_clean_heart`，而它们已经来自 `ac = (raw - dc) / dc`。因此当前阶段不再重复乘除 DC。若后续改为 raw-domain AC 幅度，再使用传统 `R = (AC_red / DC_red) / (AC_ir / DC_ir)`。

当前脚本的具体做法：

1. 读取第 3 阶段筛出的 `valid_peak_samples`。
2. 对每个 green 有效锚点，截取 red、IR、green 同一段 beat window。
3. 使用 green median template 对 red/IR heart segment 做投影。
4. 同时计算 red/IR 与 green template 的相关性。
5. 同时计算 peak-to-peak R 作为参考，不作为主输出。
6. 先按 red/IR template correlation 筛掉形态不可靠的 beat。
7. 再按投影幅度分位数筛掉幅度过小、容易导致 R 爆炸的 beat。
8. 最后用 log-R 的 robust z-score 剔除 Rproj 离群点。

验收指标：

- `aR`、`aIR` beat-to-beat CV 下降。
- `Rproj` beat-to-beat CV 下降。
- red/IR 与 green template correlation 上升。
- red/IR 相对 green 的相位延迟更稳定。

当前输出：

- `red_ir_projection_outputs/red_ir_projection_metrics.json`
- `red_ir_projection_outputs/red_ir_projection_table.csv`
- `red_ir_projection_outputs/red_ir_projection_features.npz`
- `red_ir_projection_outputs/r_projection_timeline.png`
- `red_ir_projection_outputs/red_ir_projection_overlay.png`
- `red_ir_projection_outputs/projection_quality_dashboard.png`

当前样例数据结果：

- green 有效 beat 输入为 604 个。
- red/IR 投影质量筛选后有效 beat 为 433 个，有效比例约 0.717。
- Rproj 中位数约 0.8398，均值约 0.8419。
- Rproj CV 约 0.0841，MAD 约 0.0438，p05-p95 为 0.7144-0.9557。
- red template correlation 中位数约 0.900，p05 约 0.558。
- IR template correlation 中位数约 0.920，p05 约 0.631。
- red/IR projection amplitude correlation 约 0.970。
- red/IR segment correlation 中位数约 0.997。
- Rproj 与慢调制强度的 coupling 约 0.0375，接近 0，是好信号。
- peak-to-peak reference 的 R 中位数约 0.8704，CV 约 0.0749。
- 剔除原因：相关性不达标 103 个，幅度过小 31 个，R 离群 37 个。

注意：第 4 阶段的有效比例低于第 3 阶段是正常的。第 3 阶段只要求 green beat 可靠；第 4 阶段要求 red 和 IR 在同一个 green beat window 内也同时可靠，所以质量门更严格。

#### 第 4 阶段如何看图

`r_projection_timeline.png`：第一行是逐拍 Rproj，绿色点为有效 beat，红叉为剔除 beat，黑线是有效 Rproj 中位数，浅绿色区域是 p05-p95。理想状态是绿色点围绕中位数稳定波动，红叉吸收掉尖峰和异常点。

`red_ir_projection_overlay.png`：把有效 red/IR beat segment 按 green anchor 对齐叠加。黑色虚线是 green template。理想状态是 red/IR 的中位形态与 green template 同步，单拍不要散成完全无结构。

`projection_quality_dashboard.png`：展示 red/IR template correlation、投影幅度、Rproj robust outlier gate 和 red/IR segment correlation。它用于定位 beat 被剔除的原因。

#### 第 4 阶段指标解释和方向

`source_green_valid_beat_count`：输入的 green 有效 beat 数量。记录型指标；在同等数据长度下越大代表可用心搏越多，但不是单独越大越好。

`valid_projection_count`：通过 red/IR 投影质量门的 beat 数量。同等阈值下越大越好。

`valid_projection_fraction`：`valid_projection_count / source_green_valid_beat_count`。同等阈值下越大越好；但不能为了变大而无限放松质量门。

`corr_rejected_count`：red 或 IR 与 green template 相关性不足而剔除的数量。越小越好。

`amplitude_rejected_count`：red 或 IR 投影幅度过小而剔除的数量。越小越好。

`r_outlier_rejected_count`：Rproj 离群而剔除的数量。越小越好，但前提是离群门限合理。

`red_abs_amplitude_median`：red 逐拍投影幅度中位数。不是简单越大越好；过小会导致 R 不稳定，异常过大可能代表污染，重点看稳定性和与 IR 的同步性。

`ir_abs_amplitude_median`：IR 逐拍投影幅度中位数。不是简单越大越好；判断逻辑同 red。

`red_abs_amplitude_cv`：red 投影幅度变异系数。越小越稳定。

`ir_abs_amplitude_cv`：IR 投影幅度变异系数。越小越稳定。

`red_ir_projection_amp_corr`：red 与 IR 逐拍投影幅度的相关性。越大越好，说明 red/IR 的心搏幅度变化更同步。

`red_template_corr_median`：red beat segment 与 green template 相关性的中位数。越大越好。

`red_template_corr_p05`：red template correlation 的 5 分位数。越大越好，它反映较差那部分 red beat 是否仍可接受。

`ir_template_corr_median`：IR beat segment 与 green template 相关性的中位数。越大越好。

`ir_template_corr_p05`：IR template correlation 的 5 分位数。越大越好。

`green_template_corr_median`：green segment 与 green template 的相关性中位数。越大越好，用于确认第 3 阶段锚点在第 4 阶段仍然一致。

`red_ir_segment_corr_median`：red 与 IR beat segment 之间的相关性中位数。越大越好。

`r_proj_median`：逐拍 Rproj 中位数。它是血氧相关特征值本身，没有绝对越大越好或越小越好，后续需要结合标定。

`r_proj_mean`：逐拍 Rproj 均值。记录型指标，没有绝对越大越好或越小越好。

`r_proj_std`：逐拍 Rproj 标准差。越小越稳定。

`r_proj_cv`：逐拍 Rproj 变异系数，等于 `std / mean`。越小越稳定，是当前最重要的 R 稳定性指标之一。

`r_proj_mad`：逐拍 Rproj 的 median absolute deviation。越小越稳定，且比标准差更抗异常点。

`r_proj_p05` / `r_proj_p95`：有效 Rproj 的 5 分位数和 95 分位数。二者间距越窄越稳定；单独某一个值没有绝对好坏。

`log_r_proj_mad`：log-R 空间里的 MAD。越小越稳定，适合观察比例型指标的波动。

`r_proj_robust_z_abs_p95`：Rproj robust z-score 绝对值的 95 分位数。越小越好，表示大多数有效 beat 离中心值不远。

`r_proj_slow_coupling`：Rproj 与 red/IR 慢调制强度的相关性。绝对值越接近 0 越好，说明 Rproj 不再明显被慢调制牵引。

`r_peak_to_peak_median`：peak-to-peak 方式得到的参考 R 中位数。记录型指标，用于和 projection R 对照，不代表越大越好。

`r_peak_to_peak_cv`：peak-to-peak R 的变异系数。越小越稳定。

`r_peak_to_peak_mad`：peak-to-peak R 的 MAD。越小越稳定。

#### `red_ir_projection_table.csv` 字段解释和方向

`beat_index`：逐拍序号。记录型字段。

`peak_sample` / `peak_time_seconds`：green 锚点所在采样点和时间。记录型字段。

`red_projection_amplitude` / `ir_projection_amplitude`：带符号投影幅度。不是简单越大越好；符号代表与 green template 的方向，后续 R 使用绝对值。

`red_abs_projection_amplitude` / `ir_abs_projection_amplitude`：投影幅度绝对值。不是简单越大越好；过小不可靠，异常过大也可能是污染。

`r_proj`：当前主 R 特征，等于 `abs(red_projection_amplitude) / abs(ir_projection_amplitude)`。没有绝对越大越好或越小越好；重点看稳定性和后续标定关系。

`red_template_corr` / `ir_template_corr`：red/IR 与 green template 的相关性。越大越好。

`green_template_corr`：green 与 green template 的相关性。越大越好。

`red_ir_segment_corr`：red 与 IR beat segment 相关性。越大越好。

`red_peak_to_peak` / `ir_peak_to_peak`：red/IR 单拍 robust peak-to-peak 幅度。不是简单越大越好，作为 projection 的对照。

`r_peak_to_peak`：peak-to-peak 参考 R。没有绝对越大越好或越小越好；主要用于和 `r_proj` 比较。

`red_segment_rms` / `ir_segment_rms`：red/IR 单拍 RMS 幅度。不是简单越大越好；重点看是否稳定、是否异常。

`red_ir_slow_strength`：该 beat window 内 red/IR 慢调制残留强度。越小越好。

`r_proj_robust_z`：该 beat 的 log-R robust z-score。绝对值越小越好，超过门限会被认为是 R 离群。

`full_window_available`：窗口是否完整。`True` 更好。

`red_corr_ok` / `ir_corr_ok`：red/IR template correlation 是否通过门限。`True` 更好。

`red_amplitude_ok` / `ir_amplitude_ok`：red/IR 投影幅度是否通过最低幅度门。`True` 更好。

`r_outlier_ok`：Rproj 是否没有离群。`True` 更好。

`is_valid_projection`：该 beat 是否最终进入 Rproj 有效集合。`True` 更好。

#### 第 4 阶段输出文件解释

`red_ir_projection_features.npz`：下一阶段最重要的中间文件。包含逐拍 red/IR segment、投影幅度、Rproj、质量标记和有效 beat 时间。

`red_ir_projection_table.csv`：逐拍投影表，适合人工排查每一拍为什么有效或被剔除。

`red_ir_projection_metrics.json`：第 4 阶段总体质量指标。

### 第 5 步：red/IR projection refinement

目的：在第 4 阶段已经能提取 red/IR 逐拍投影幅度之后，进一步回答三个问题：

- 第 4 阶段的质量门是否过严或过松。
- red/IR 与 green template 是否存在小范围时间偏移。
- 按 30 s 窗口聚合后，R 特征是否足够稳定，能否支撑后续血氧相关处理。

当前实现：

- 脚本：`5ppg_projection_refinement.py`
- 输入 1：`slow_modulation_outputs/recommended_cleaned_ppg.npz`
- 输入 2：`green_beat_outputs/green_beat_anchor.npz`
- 输入 3：`red_ir_projection_outputs/red_ir_projection_features.npz`
- 输入 4：`red_ir_projection_outputs/red_ir_projection_metrics.json`
- 输出目录：`projection_refinement_outputs/`

核心做法：

1. 仍然使用第 3 阶段得到的 green beat anchor。
2. 对每个 beat，在 red/IR heart-band segment 上做小范围 lag search。
3. lag search 的范围由脚本顶部 `MAX_LAG_MS` 控制，当前为 100 ms。
4. 对每个候选 lag，计算 red/IR segment 与 green template 的相关性。
5. 选择相关性最高的 lag，再重新计算 red/IR projection amplitude。
6. 对 `corr_threshold`、`amplitude_percentile`、`r_robust_z_limit` 做网格扫描。
7. 在候选质量门中，优先选择有效比例更高、R CV 不明显变差、慢调制耦合仍接近 0 的组合。
8. 最后输出逐拍 refined R 和 30 s 滑窗 R 特征。

当前样例数据结果：

- 推荐质量门为 `corr_threshold >= 0.50`、`amplitude_percentile = 1.0`、`R robust z <= 2.5`。
- 有效 red/IR projection beat 从 433 个提升到 454 个。
- 有效比例从 0.717 提升到 0.752。
- Rproj 中位数从 0.8398 变为 0.8497。
- Rproj CV 从 0.0841 轻微升高到 0.0855。
- Rproj MAD 从 0.0438 轻微升高到 0.0452。
- Rproj 与慢调制强度 coupling 从 0.0375 变为 0.0527，仍然接近 0。
- lag 后 red template correlation 中位数约 0.955。
- lag 后 IR template correlation 中位数约 0.964。
- red/IR projection amplitude correlation 约 0.968。
- red lag 绝对值 p95 为 100 ms，IR lag 绝对值 p95 为 100 ms。

阶段判断：第 5 阶段目前属于“保守改善”，不是决定性改善。它让更多 beat 进入可用集合，且 red/IR 与 green template 的相关性明显提高；但 Rproj CV 和 MAD 没有下降，说明当前 lag correction 可能也引入了一部分自由度。尤其是 red/IR 的 lag p95 打到 100 ms 搜索边界，说明部分 beat 的最佳 lag 可能不是稳定生理延迟，而是噪声或局部形态被搜索过程吸收。因此下一步若继续强化该路线，应考虑更严格的 lag 约束，例如缩小 lag 范围、要求 red/IR 共用 lag、或只在 zero-lag correlation 较差时才启用 lag correction。

当前输出：

- `projection_refinement_outputs/projection_refinement_metrics.json`
- `projection_refinement_outputs/projection_gate_sweep.csv`
- `projection_refinement_outputs/window_r_features.csv`
- `projection_refinement_outputs/projection_refined_beat_table.csv`
- `projection_refinement_outputs/projection_refinement_features.npz`
- `projection_refinement_outputs/projection_gate_sweep.png`
- `projection_refinement_outputs/window_r_comparison.png`
- `projection_refinement_outputs/lag_alignment_dashboard.png`

#### 第 5 阶段如何看图

`projection_gate_sweep.png`：展示不同质量门组合下，有效 beat 比例、Rproj CV 和慢调制耦合之间的取舍。横轴 `valid_projection_fraction` 越靠右越好，纵轴 `r_proj_cv` 越靠下越好，颜色对应 `abs(r_proj_slow_coupling)`，颜色代表的数值越小越好。红色星号是脚本推荐的质量门。理想点在右下角且慢调制耦合低；当前推荐点提高了有效比例，但 R CV 只允许轻微变差。

`lag_alignment_dashboard.png`：第一行是每个 beat 的 red/IR 最佳 lag，单位 ms；绝对值越小越稳定。第二行是 lag 分布，若大量贴住正负搜索边界，说明 lag search 可能过自由。第三行比较 zero-lag correlation 和 best-lag correlation；点越靠上代表 lag 后相关性越好。若 best-lag 明显高于 zero-lag，说明小范围对齐确实改善了形态匹配；但还要结合 R 稳定性判断是否值得采用。

`window_r_comparison.png`：按 30 s 窗口观察 R 特征。第一行比较 refined R median、refined R weighted mean、第 4 阶段 projection R median 和 peak-to-peak R median；这些值本身没有绝对越大越好，重点看是否平稳、是否互相接近。第二行比较每个窗口的有效 beat 比例；越高越好。第三行是窗口内 R MAD；越低越好。第四行是窗口内 red/IR median lag；越接近 0 且越稳定越好。

#### 第 5 阶段指标解释和方向

`recommended.corr_threshold`：推荐使用的 red/IR template correlation 门限。记录型配置，不是越大越好；门限越高越严格，有效 beat 会减少。

`recommended.amplitude_percentile`：推荐使用的投影幅度最低分位门。记录型配置，不是越大越好；数值越高越严格，能剔除小幅度不稳定 beat，但也会减少有效 beat。

`recommended.r_robust_z_limit`：推荐使用的 R 离群门限。记录型配置，不是越大越好；数值越小越严格。

`valid_projection_count`：通过 refined 质量门的 beat 数量。同等数据长度和质量要求下越大越好。

`valid_projection_fraction`：通过 refined 质量门的 beat 比例。越大越好，但前提是 R 稳定性不能明显变差。

`valid_projection_count_delta_vs_stage4`：相比第 4 阶段增加或减少的有效 beat 数。越大通常越好，但必须和 R CV、R MAD 一起看。

`valid_projection_fraction_delta_vs_stage4`：相比第 4 阶段有效比例的变化。越大通常越好，但不能以放松质量为代价。

`r_proj_median`：refined Rproj 的中位数。记录型指标，没有绝对越大越好或越小越好，后续需要结合标定。

`r_proj_mean`：refined Rproj 的均值。记录型指标。

`r_proj_std`：refined Rproj 标准差。越小越稳定。

`r_proj_cv`：refined Rproj 变异系数，等于 `std / mean`。越小越稳定。

`r_proj_cv_delta_vs_stage4`：相比第 4 阶段 R CV 的变化。越小越好；负数代表稳定性改善，正数代表稳定性变差。

`r_proj_mad`：refined Rproj 的 median absolute deviation。越小越稳定，且比标准差更抗异常点。

`r_proj_p05` / `r_proj_p95`：refined Rproj 的 5 分位数和 95 分位数。二者间距越窄越稳定；单独某一个值没有绝对好坏。

`log_r_proj_mad`：log-R 空间里的 MAD。越小越稳定。

`r_proj_slow_coupling`：refined Rproj 与 red/IR 慢调制强度的相关性。绝对值越接近 0 越好。

`red_template_corr_median`：lag 后 red segment 与 green template 相关性的中位数。越大越好。

`red_template_corr_p05`：lag 后 red template correlation 的 5 分位数。越大越好，代表较差那部分 beat 也更可靠。

`ir_template_corr_median`：lag 后 IR segment 与 green template 相关性的中位数。越大越好。

`ir_template_corr_p05`：lag 后 IR template correlation 的 5 分位数。越大越好。

`red_ir_projection_amp_corr`：red 与 IR refined projection amplitude 的相关性。越大越好。

`red_ir_segment_corr_median`：red 与 IR beat segment 之间的相关性中位数。越大越好。

`red_abs_lag_ms_median`：red 最佳 lag 绝对值的中位数。越小越好。

`red_abs_lag_ms_p95`：red 最佳 lag 绝对值的 95 分位数。越小越好；若等于 `MAX_LAG_MS`，说明不少 beat 打到搜索边界，需要谨慎。

`ir_abs_lag_ms_median`：IR 最佳 lag 绝对值的中位数。越小越好。

`ir_abs_lag_ms_p95`：IR 最佳 lag 绝对值的 95 分位数。越小越好；若等于 `MAX_LAG_MS`，说明不少 beat 打到搜索边界，需要谨慎。

`window_count`：窗口数量。记录型指标。

`median_window_valid_fraction`：30 s 滑窗有效 beat 比例的中位数。越大越好，但仍需和窗口 R 稳定性一起看。

`median_window_r_proj_median`：30 s 滑窗 Rproj 中位数的中位数。记录型指标。

`median_window_r_proj_mad`：30 s 滑窗 Rproj MAD 的中位数。越小越稳定。

`median_base_window_valid_fraction`：第 4 阶段在相同窗口中的有效 beat 比例中位数。记录型对照值；用于比较 refined 是否提升可用性。

#### `projection_gate_sweep.csv` 字段解释和方向

`corr_threshold`：当前扫描使用的 template correlation 门限。记录型配置。

`amplitude_percentile`：当前扫描使用的投影幅度最低分位门。记录型配置。

`r_robust_z_limit`：当前扫描使用的 R robust z 离群门限。记录型配置。

`red_min_amplitude` / `ir_min_amplitude`：由 `amplitude_percentile` 换算出的 red/IR 最小投影幅度。不是简单越大越好；过低会保留不稳定 beat，过高会丢掉太多 beat。

`median_log_r`：该质量门下 log-R 的中心值。记录型指标。

`sigma_log_r`：该质量门下 log-R 的鲁棒尺度。越小越稳定。

`valid_projection_count` / `valid_projection_fraction`：该质量门下有效 beat 数量和比例。越大越好，但要和 R 稳定性一起看。

`r_proj_cv` / `r_proj_mad`：该质量门下 Rproj 的离散程度。越小越好。

`r_proj_slow_coupling`：该质量门下 Rproj 与慢调制强度的相关性。绝对值越接近 0 越好。

#### `window_r_features.csv` 字段解释和方向

`window_start_seconds` / `window_end_seconds` / `window_center_seconds`：窗口起止时间和中心时间。记录型字段。

`total_beat_count`：窗口内 green anchor beat 总数。记录型字段。

`valid_beat_count`：窗口内通过 refined 质量门的 beat 数。越大越好。

`valid_fraction`：窗口内有效 beat 比例。越大越好，但不能牺牲 R 稳定性。

`r_proj_median`：窗口内 refined Rproj 中位数。记录型指标，重点看跨窗口是否平稳。

`r_proj_weighted_mean`：按 red/IR 投影幅度加权后的窗口 R 均值。记录型指标；与 `r_proj_median` 接近通常更可信。

`r_proj_mad`：窗口内 refined Rproj MAD。越小越稳定。

`r_proj_cv`：窗口内 refined Rproj CV。越小越稳定。

`r_proj_p05` / `r_proj_p95`：窗口内 refined Rproj 的 5 分位数和 95 分位数。二者间距越窄越稳定。

`base_r_proj_median` / `base_r_proj_mad` / `base_valid_fraction`：第 4 阶段在同一窗口内的 R 中位数、MAD 和有效比例。记录型对照值，用于观察第 5 阶段是否改善。

`base_p2p_r_median` / `base_p2p_r_mad`：第 4 阶段 peak-to-peak 参考 R 的窗口中位数和 MAD。记录型对照值。

`red_lag_median_ms` / `ir_lag_median_ms`：窗口内 red/IR 最佳 lag 的中位数。越接近 0 且越稳定越好。

`red_template_corr_median` / `ir_template_corr_median`：窗口内 red/IR 与 green template correlation 的中位数。越大越好。

#### `projection_refined_beat_table.csv` 字段解释和方向

`beat_index`：逐拍序号。记录型字段。

`peak_sample` / `peak_time_seconds`：green 锚点所在采样点和时间。记录型字段。

`red_best_lag_ms` / `ir_best_lag_ms`：该 beat 上 red/IR 最佳 lag。绝对值越小越好；若经常等于搜索边界，需要谨慎。

`red_zero_lag_corr` / `ir_zero_lag_corr`：不做 lag correction 时 red/IR 与 green template 的相关性。越大越好。

`red_best_corr` / `ir_best_corr`：lag correction 后 red/IR 与 green template 的最佳相关性。越大越好。

`red_projection_amplitude` / `ir_projection_amplitude`：lag 后带符号投影幅度。不是简单越大越好；后续 R 使用绝对值。

`red_abs_projection_amplitude` / `ir_abs_projection_amplitude`：lag 后投影幅度绝对值。不是简单越大越好；过小不可靠，异常过大也可能是污染。

`r_proj`：lag 后 refined Rproj，等于 `abs(red_projection_amplitude) / abs(ir_projection_amplitude)`。没有绝对越大越好或越小越好，重点看稳定性。

`r_proj_robust_z`：该 beat 的 log-R robust z-score。绝对值越小越好。

`r_peak_to_peak`：同一 beat 的 peak-to-peak 参考 R。记录型对照值。

`red_ir_segment_corr`：red 与 IR beat segment 相关性。越大越好。

`red_ir_slow_strength`：该 beat window 内 red/IR 慢调制残留强度。越小越好。

`corr_ok`：red/IR 相关性是否通过门限。`True` 更好。

`amplitude_ok`：red/IR 投影幅度是否通过最低幅度门。`True` 更好。

`r_outlier_ok`：Rproj 是否没有离群。`True` 更好。

`is_valid_refined`：该 beat 是否最终进入 refined R 有效集合。`True` 更好。

#### 第 5 阶段输出文件解释

`projection_refinement_features.npz`：第 5 阶段最重要的中间文件。包含 lag 后投影幅度、refined R、质量门、窗口统计和推荐参数。

`projection_refinement_metrics.json`：第 5 阶段总体质量指标，以及与第 4 阶段的对比。

`projection_gate_sweep.csv`：所有质量门组合的扫描结果，用来选择有效比例和 R 稳定性的平衡点。

`window_r_features.csv`：窗口级 R 特征表，是后续 ratio sweep 或血氧标定前最重要的输入之一。

`projection_refined_beat_table.csv`：逐拍 refined 投影表，适合人工排查每一拍为什么有效或被剔除。

### 第 6 步：受保护 ANC

目的：使用 ACC/压力等参考信号治理运动相关污染，但避免把真实心搏一起抵消。

当前实现：

- 脚本：`6ppg_protected_anc.py`
- 输入 1：`slow_modulation_outputs/recommended_cleaned_ppg.npz`
- 输入 2：`preprocess_outputs/preprocessed_ppg.npz`
- 输入 3：`green_beat_outputs/green_beat_anchor.npz`
- 输入 4：`projection_refinement_outputs/projection_refinement_metrics.json`
- 输出目录：`protected_anc_outputs/`

核心做法：

1. 从第 2 步 cleaned PPG 中读取 red/IR/green 的 `clean_ac`。
2. 从第 1 阶段预处理结果中读取 `acc_x`、`acc_y`、`acc_z`、`acc_mag`。
3. 将 ACC 参考信号限制在 `0.15-0.60 Hz`，避免直接碰 `0.70-1.80 Hz` 心搏带。
4. 以 12 s 窗口、4 s 步长做窗口级 ridge regression，估计 ACC 能解释的 PPG 低频残差。
5. 每个窗口先生成 candidate ANC 结果。
6. 只有同时满足局部保护条件时，才临时接受该窗口 candidate。
7. 局部窗口合成后，再做通道级全局保护门。
8. 如果某个通道的 candidate 全局慢调制功率反而升高，或心搏能量损失过多，该通道整体回滚为 ANC 前结果。

因此第 6 阶段有两个概念：

- `candidate`：窗口级 ANC 尝试结果，用于诊断 ACC 是否能解释 PPG 残差。
- `final` / `cleaned`：经过全局保护门后的安全输出，后续算法只能使用这个结果。

当前输出：

- `protected_anc_outputs/protected_anc_metrics.json`
- `protected_anc_outputs/protected_anc_window_metrics.csv`
- `protected_anc_outputs/protected_anc_r_window_metrics.csv`
- `protected_anc_outputs/protected_anc_cleaned_ppg.npz`
- `protected_anc_outputs/protected_anc_candidate_ppg.npz`
- `protected_anc_outputs/protected_anc_dashboard.png`
- `protected_anc_outputs/protected_anc_psd_compare.png`
- `protected_anc_outputs/protected_anc_r_quality.png`

当前样例数据结果：

- red 局部 candidate 接受窗口为 66/119，比例约 0.555。
- IR 局部 candidate 接受窗口为 64/119，比例约 0.538。
- green 局部 candidate 接受窗口为 67/119，比例约 0.563。
- 但 red candidate 全局慢调制功率变为原来的 1.711 倍。
- IR candidate 全局慢调制功率变为原来的 1.734 倍。
- green candidate 全局慢调制功率变为原来的 1.932 倍。
- 因此三个通道全部触发 `global_slow_increased`，最终 `protected_anc_cleaned_ppg.npz` 回滚为 ANC 前结果。
- final R 指标保持不变：fixed-anchor R valid fraction 为 0.727，R CV 为 0.0949，R MAD 为 0.0463。
- `protected_anc_is_globally_recommended = false`。

阶段判断：第 6 阶段在当前样例数据上不建议作为后续主链处理。局部窗口里 ACC 与 PPG 低频残差确实有相关性，但合成到全局后会放大慢调制残留。这说明在第 2 步已经强力削弱 0.3 Hz 慢调制之后，ACC 不再是一个可靠的进一步清理参考源。当前正确做法是保留第 6 步作为诊断和保护框架，但不要把 candidate 结果送入后续 R 或血氧流程。

#### 第 6 阶段如何看图

`protected_anc_dashboard.png`：前三行分别是 red、IR、green 的 ANC 前、candidate、final 波形对比。灰色是 before，浅色是 candidate，深色是 final。第四行是 ACC 参考信号。第五行标出哪些时间段的局部窗口曾经通过保护门。当前图中会看到虽然存在局部 accepted window，但 final 基本回到 before，因为通道级全局保护门拒绝了 candidate。

`protected_anc_psd_compare.png`：展示每个通道 ANC 前、candidate、final 的 PSD。橙色区域是慢调制带，绿色区域是心搏带。理想情况是 candidate/final 在橙色区域下降，同时绿色区域不下降。当前 candidate 在橙色慢调制带反而升高，因此 final 回滚。

`protected_anc_r_quality.png`：展示 fixed-anchor projection 的 R 质量对比。包含有效比例、R CV、R MAD 和慢调制耦合。当前 final 与 before 一致，说明全局保护门成功避免了一个会让慢调制变差的 ANC 候选结果进入后续流程。

#### 第 6 阶段指标解释和方向

`protected_anc_is_globally_recommended`：第 6 阶段结果是否建议进入后续主链。`true` 更好；当前为 `false`，表示只作为诊断，不作为后续输入。

`accepted_channel_count`：通过通道级全局保护门的通道数量。越大越好，但前提是慢调制下降且 R 稳定性不变差。

`candidate_window_count`：该通道尝试 ANC 的窗口数量。记录型指标。

`accepted_window_count`：该通道局部通过保护门的窗口数量。越大通常越好，但还必须通过通道级全局保护门。

`accepted_window_fraction`：局部通过保护门的窗口比例。越大通常越好，但不能单独作为验收依据。

`accepted_sample_fraction`：有多少采样点被至少一个局部 accepted window 覆盖。越大通常代表 ANC 介入范围越大，但不是单独越大越好。

`median_abs_acc_ppg_corr_all`：所有窗口中 ACC 拟合分量与 PPG 目标低频分量的相关性绝对值中位数。越大说明 ACC 越能解释 PPG 残差。

`median_abs_acc_ppg_corr_accepted`：accepted window 内的 ACC-PPG 相关性绝对值中位数。越大越好。

`median_slow_reduction_ratio_accepted`：accepted window 内 candidate 慢调制 RMS / before 慢调制 RMS 的中位数。越小越好，小于 1 表示局部慢调制下降。

`median_heart_retention_accepted`：accepted window 内 candidate 心搏 RMS / before 心搏 RMS 的中位数。越接近 1 越好；明显低于 1 表示伤到心搏，明显高于 1 也可能是引入伪心搏。

`median_fit_motion_rms_accepted`：accepted window 内 ACC 拟合出的运动分量 RMS。记录型指标；过大可能代表过拟合。

`global_candidate.slow_power`：candidate 全局慢调制功率。越小越好。

`global_candidate.heart_power`：candidate 全局心搏带功率。不是简单越大越好，应接近 before，避免心搏被削弱或异常放大。

`candidate_global_slow_power_ratio_after_before`：candidate 全局慢调制功率 / before 全局慢调制功率。越小越好；大于 1 表示 candidate 让慢调制变差。

`candidate_global_heart_retention`：candidate 全局心搏功率 / before 全局心搏功率。越接近 1 越好。

`channel_global_accepted`：该通道 candidate 是否通过全局保护门。`true` 更好；当前三个通道均为 `false`。

`global_reject_reason`：通道级全局保护门拒绝原因。当前为 `global_slow_increased`，表示 candidate 让全局慢调制功率升高。

`global_slow_power_ratio_after_before`：final 全局慢调制功率 / before 全局慢调制功率。越小越好；当前接近 1，因为 final 回滚为 before。

`global_heart_retention`：final 全局心搏功率 / before 全局心搏功率。越接近 1 越好；当前接近 1，因为 final 回滚为 before。

`fixed_anchor_projection_before`：用 green anchor 和固定投影方法在 ANC 前计算的 R 质量。记录型对照。

`fixed_anchor_projection_candidate`：用同一方法在 candidate 上计算的 R 质量。用于观察 ANC 候选是否会改善或破坏 R。

`fixed_anchor_projection_after`：用同一方法在 final 上计算的 R 质量。后续只应参考这个结果。

`valid_projection_fraction_delta`：final 相比 before 的有效 R beat 比例变化。越大越好，但不能牺牲 R 稳定性。

`r_proj_cv_delta`：final 相比 before 的 R CV 变化。越小越好；负数代表改善，正数代表变差。

`r_proj_mad_delta`：final 相比 before 的 R MAD 变化。越小越好；负数代表改善。

`abs_slow_coupling_delta`：final 相比 before 的 R 与慢调制耦合绝对值变化。越小越好；负数代表 R 更少受慢调制影响。

#### `protected_anc_window_metrics.csv` 字段解释和方向

`window_index`：窗口序号。记录型字段。

`window_start_seconds` / `window_end_seconds`：窗口起止时间。记录型字段。

`channel`：当前窗口对应的通道。记录型字段。

`accepted`：该窗口 candidate 是否通过局部保护门。`true` 更好，但还要看全局保护门。

`reject_reason`：局部窗口拒绝原因。`accepted` 表示该窗口局部通过；其他值如 `low_acc_ppg_corr`、`slow_not_reduced`、`heart_loss` 表示拒绝原因。

`acc_ppg_corr`：ACC 拟合分量与 PPG 目标低频分量的相关性。绝对值越大，说明 ACC 越能解释该窗口残差。

`reference_rms`：该窗口 ACC 参考矩阵 RMS。记录型指标；过低说明参考信号几乎没有可用运动信息。

`fitted_motion_rms`：ACC 拟合出的运动分量 RMS。记录型指标；过大可能过拟合。

`target_motion_rms`：PPG 目标低频分量 RMS。记录型指标。

`before_slow_rms` / `after_slow_rms`：局部 ANC 前后慢调制 RMS。`after` 应低于 `before`。

`slow_reduction_ratio`：`after_slow_rms / before_slow_rms`。越小越好，小于 1 表示局部慢调制下降。

`before_heart_rms` / `after_heart_rms`：局部 ANC 前后心搏 RMS。`after` 应接近 `before`。

`heart_retention`：`after_heart_rms / before_heart_rms`。越接近 1 越好。

#### `protected_anc_r_window_metrics.csv` 字段解释和方向

`window_start_seconds` / `window_end_seconds` / `window_center_seconds`：R 统计窗口起止和中心时间。记录型字段。

`total_beat_count`：窗口内 green anchor beat 总数。记录型字段。

`before_valid_count` / `after_valid_count`：ANC 前后窗口内有效 R beat 数。越大越好，但要结合 R 稳定性。

`before_valid_fraction` / `after_valid_fraction`：ANC 前后窗口内有效 R beat 比例。越大越好，但不能牺牲 R 稳定性。

`before_r_proj_median` / `after_r_proj_median`：ANC 前后窗口内 Rproj 中位数。记录型指标，重点看跨窗口是否平稳。

`before_r_proj_mad` / `after_r_proj_mad`：ANC 前后窗口内 Rproj MAD。越小越稳定。

`before_r_proj_cv` / `after_r_proj_cv`：ANC 前后窗口内 Rproj CV。越小越稳定。

验收指标：

- candidate 或 final 的慢调制功率不能升高。
- final heart retention 应接近 1。
- final `Rproj` CV、MAD 不应变差。
- final `Rproj` 与慢调制耦合不应升高。
- 如果 candidate 局部有效但全局变差，必须回滚，不能进入后续主链。

### 第 7 步：DST-like ratio sweep

目的：在前面波形治理稳定后，对 red/IR 的比值域做最后一层扫描，输出窗口级 `r_star`、置信度和最终可视化的 R-ready 波形。这个阶段是当前主链里最接近最终 R 提取与血氧标定的一步。

当前实现：

- 脚本：`7ppg_ratio_sweep.py`
- 输入 1：`slow_modulation_outputs/recommended_cleaned_ppg.npz`
- 输入 2：`projection_refinement_outputs/projection_refinement_features.npz`
- 输入 3：`projection_refinement_outputs/projection_refinement_metrics.json`
- 输入 4：`projection_refinement_outputs/window_r_features.csv`
- 输出目录：`ratio_sweep_outputs/`

核心做法：

1. 直接复用第 5 步的 30 s 窗口和 10 s 步长，让 ratio sweep 和 `Rproj` 严格对齐。
2. 只在第 5 步的有效 beat 集合上做候选 ratio 扫描。
3. ratio 搜索范围当前是 `0.20-1.40`，步长 `0.02`。
4. 每个候选 ratio 同时计算三个评分分量：
   - waveform residual：`red_flat - r * ir_flat` 的残差能量。
   - amplitude residual：逐 beat `abs(red_amp) - r * abs(ir_amp)` 的残差能量。
   - residual-green corr：残差与 green beat 形态的相关性，越小越好。
5. 将三个分量做鲁棒归一化后合成总分，选择最小值对应的 `r_star`。
6. 同时输出 `r_star_wave`、`r_star_amp`、`score_margin`、`score_width` 和 `confidence`。
7. 只有当窗口内有效 beat 足够、`confidence` 足够、`r_star` 与第 5 步 `Rproj` 接近、且 residual 相比 `r=1` 明显改善时，才把该窗口标成 accepted。
8. 把所有 accepted window 的 `r_star` 插值成连续的 `ratio_series`，生成最终的 ratio-ready 波形和 residual 波形，供肉眼观察。

当前样例数据结果：

- `accepted_windows = 32/45`，有效比例约 `0.711`。
- `r_star` 中位数约 `0.870`，CV 约 `0.028`，MAD 约 `0.020`。
- `confidence` 中位数约 `0.520`。
- `r_star` 与第 5 步 `Rproj` 中位数的差异中位数约 `0.009`。
- `wave residual ratio to unity` 中位数约 `0.616`，说明最佳 ratio 明显优于简单 `r=1`。
- `amp residual ratio to unity` 中位数约 `0.430`。
- `ratio_ready_recommended = true`。

阶段判断：第 7 步已经不是单纯“再滤一次”，而是在回答“当前波形是否足以稳定提取 R”。这份数据上，主链可以从第 5 步直接进入第 7 步，第 6 步只保留诊断旁路。第 5 步把 beat 和 R 投影结构整理出来，第 7 步进一步确认 ratio curve 是否有清晰最优点、窗口级 `r_star` 是否连续、以及最终的 ratio-ready 波形是否肉眼可接受。

#### 第 7 阶段如何看图

`ratio_sweep_dashboard.png`：第一行是第 5 步后的 cleaned heart-band PPG 总览；第二行是代表性窗口里 red 与 `r_star * ir` 的叠加，以及 `red - r_star * ir` 残差；第三行是代表性窗口的 ratio sweep score curve，黑线是总分，蓝/橙/绿分别是 waveform residual、amplitude residual、residual-green corr；第四行是窗口级 `Rproj` 和 `r_star` 以及 confidence 时间线；第五行是 accepted ratio windows。理想状态是第二行中 red 与 `r_star * ir` 趋向贴合，残差明显比原波形更弱，第四行中 `r_star` 走势与 `Rproj` 大致同步。

`ratio_sweep_score_gallery.png`：展示多个代表窗口的 score curve。建议优先看一个高 confidence 的 accepted 窗口、一个中位 confidence 窗口、一个低 confidence 或 rejected 窗口。理想状态是好窗口的黑色总分曲线有清晰谷底，坏窗口的曲线更平、更宽或直接贴边。

`ratio_sweep_psd_compare.png`：展示 red、IR、green 和 residual 的 PSD。橙色区域是慢调制带，绿色区域是心搏带。理想状态是 residual 在心搏带仍有结构但整体能量下降，同时不会把心搏主峰彻底抹平。

#### 第 7 阶段指标解释和方向

`window_count`：窗口总数。记录型指标。

`candidate_window_count`：成功完成 candidate sweep 的窗口数。越大越好。

`accepted_window_count`：通过 ratio readiness 门的窗口数。越大越好，但前提是 score curve 和 R 连续性没有变差。

`accepted_window_fraction`：通过 ratio readiness 门的窗口比例。越大越好。

`global_r_star_median`：最终 `r_star` 的中位数。记录型指标，后续要和标定一起看。

`global_r_star_mean`：最终 `r_star` 的均值。记录型指标。

`global_r_star_std`：最终 `r_star` 的标准差。越小越稳定。

`global_r_star_cv`：最终 `r_star` 的变异系数。越小越稳定，是第 7 步最重要的窗口一致性指标之一。

`global_r_star_mad`：最终 `r_star` 的 MAD。越小越稳定，且比标准差更抗异常点。

`global_r_star_p05` / `global_r_star_p95`：最终 `r_star` 的 5 分位数和 95 分位数。二者间距越窄越稳定。

`global_confidence_median`：窗口 confidence 的中位数。越大越好。

`global_confidence_p05`：窗口 confidence 的 5 分位数。越大越好，用来看较差那批窗口是否还能接受。

`global_score_margin_median`：最佳候选与第二候选的分数间隔中位数。越大越好，说明最优解更有辨识度。

`global_score_width_median`：低分区域的 ratio 宽度中位数。越小越好，表示谷底更尖锐。

`global_agreement_with_projection_median`：`r_star` 与第 5 步 `Rproj` 中位数的差异。越小越好。

`global_agreement_with_projection_p95`：`r_star` 与第 5 步 `Rproj` 差异的 95 分位数。越小越好。

`global_wave_residual_ratio_median`：最优 ratio 下的 waveform residual / `r=1` residual。越小越好，小于 1 表示 ratio sweep 确实改善了抵消效果。

`global_amp_residual_ratio_median`：最优 ratio 下的 amplitude residual / `r=1` residual。越小越好。

`global_valid_fraction_median`：通过第 5 步窗口的有效 beat 比例中位数。越大越好，但它本身属于前置质量，不是 ratio sweep 的直接目标。

`global_r_proj_reference_median`：第 5 步 `Rproj` 的参考中位数。记录型指标，用来和 `r_star` 对照。

`global_ratio_series_available_fraction`：插值后 ratio_series 可用的采样点比例。越大越好；当前理想情况下应接近 1。

`global_ratio_ready_recommended`：是否建议把当前 ratio sweep 结果作为后续 R / SpO2 入口。`true` 更好。

`global_sample_ready_fraction`：ratio-ready 波形可用采样点比例。越大越好。

`r_star`：窗口内最优 ratio。记录型主指标，后续要和标定曲线一起看。

`r_star_wave`：只看 waveform residual 时得到的最优 ratio。记录型对照值。

`r_star_amp`：只看 amplitude residual 时得到的最优 ratio。记录型对照值。

`best_score`：该窗口最优 candidate 的总分。越小越好。

`score_margin`：最优和次优之间的分数差。越大越好。

`score_margin_fraction`：分数间隔归一化后的大小。越大越好。

`score_width`：低分区域的 ratio 宽度。越小越好。

`score_width_fraction`：低分区域宽度占总搜索范围的比例。越小越好。

`confidence`：ratio 可信度。越大越好，是第 7 步最重要的门控指标之一。

`agreement_with_projection`：`r_star` 与第 5 步 `Rproj` 的差异。越小越好。

`wave_residual_ratio_to_unity`：最优 ratio 的 waveform residual 相比 `r=1` 的比例。越小越好。

`amp_residual_ratio_to_unity`：最优 ratio 的 amplitude residual 相比 `r=1` 的比例。越小越好。

`green_residual_corr_at_r_star`：最优 ratio 下残差与 green 形态的相关性。越小越好。

`accepted`：该窗口是否通过 ratio readiness 门。`true` 更好。

`reject_reason`：拒绝原因。`accepted` 表示该窗口可用于后续主链。

#### 第 7 阶段输出文件解释

`ratio_sweep_features.npz`：第 7 阶段最重要的中间文件。包含 `ratio_series`、`confidence_series`、`scaled_ir_series`、`residual_series` 和窗口中心序列。

`ratio_ready_ppg.npz`：可以直接用于肉眼观察的 ratio-ready 波形包。后续如果要继续画图或调试，这个文件最方便。

`ratio_sweep_window_metrics.csv`：逐窗 ratio sweep 指标表，适合人工筛查 `r_star`、confidence、agreement 和 residual 改善程度。

`ratio_sweep_curve.csv`：逐窗逐 candidate 的 score 曲线明细。适合排查为什么某个窗口被判定为好或坏。

`ratio_sweep_dashboard.png`：第 7 阶段总览图，适合快速看全局是否已经可以进入 R / SpO2 标定。

`ratio_sweep_score_gallery.png`：代表性窗口的 score curve 图，适合看谷底是否清晰。

`ratio_sweep_psd_compare.png`：red/IR/green/residual 的 PSD 对比图，适合看 ratio sweep 后是否还保留心搏主峰。

### 第 8 步：标定曲线换算与 SpO2 readiness 检查

目的：把第 7 步得到的 `r_star` 接入设备标定曲线，生成估算 SpO2 时间线，并判断“当前 R 是否已经适合进入血氧显示/后处理”。这一阶段不是在证明血氧准确度，因为当前没有真实参考血氧；它回答的是：R 是否稳定、是否落在标定范围内、换算后的 SpO2 是否连续合理、是否仍跟慢调制或运动同步漂移。

当前实现：

- 脚本：`8ppg_spo2_calibration_readiness.py`
- 输入 1：`ratio_sweep_outputs/ratio_sweep_window_metrics.csv`
- 输入 2：`ratio_sweep_outputs/ratio_sweep_features.npz`
- 输入 3：`ratio_sweep_outputs/ratio_sweep_metrics.json`
- 输入 4：`slow_modulation_outputs/recommended_cleaned_ppg.npz`
- 输入 5：`preprocess_outputs/preprocessed_ppg.npz`
- 输出目录：`spo2_calibration_outputs/`

当前脚本支持两种设备标定曲线，默认使用第一条 piecewise 曲线。可在 `8ppg_spo2_calibration_readiness.py` 顶部修改 `CALIBRATION_MODEL`：

```text
CALIBRATION_MODEL = "piecewise"

piecewiseCoeffs = [113.5, -26.34, 0.7, -54.55, -38.55, 0.87]

if R <= 0.7:
    SpO2 = 113.5 - 26.34 * R
elif R <= 0.87:
    SpO2 = 113.5 - 26.34 * 0.7 - 54.55 * (R - 0.7)
else:
    SpO2 = 113.5 - 26.34 * 0.7 - 54.55 * (0.87 - 0.7) - 38.55 * (R - 0.87)

SpO2 is clipped to 65-100.
```

脚本中也保留了二次曲线，只要把 `CALIBRATION_MODEL` 改成 `"quadratic"` 即可切换：

```text
quadraticCoeffs = [-1.755350847, -29.573163045, 110.586417515]
```

注意：分段曲线中的 `0.7` 和 `0.87` 是分段拐点，不等同于完整的“有效 R 范围”。脚本顶部当前把 `CALIBRATION_VALID_R_RANGE` 设为 `0.20-1.40`，这是为了先覆盖当前 ratio sweep 搜索范围；如果后续能确认设备标定数据真实覆盖的 R 最小/最大值，需要直接在脚本顶部修改这个范围。

核心做法：

1. 读取第 7 步的窗口级 `r_star`、第 5 步参考 `Rproj`、confidence 和 accepted 标记。
2. 将每个 accepted window 的 `r_star` 代入当前选择的标定曲线，得到 `spo2_from_r_star`。
3. 同时将第 5 步 `Rproj` 代入同一标定曲线，得到 `spo2_from_r_proj`，用于观察两条 R 路径换算后的差异。
4. 将连续 `ratio_series` 代入标定曲线，得到连续 `spo2_series`。
5. 统计 R 是否在标定范围内、SpO2 是否被 clip、SpO2 是否平滑、SpO2 是否与慢调制/ACC 运动强度相关。
6. 输出 readiness 结论和 warning。

当前样例数据结果：

- accepted windows 为 `32/45`，比例约 `0.711`。
- `r_star` 中位数约 `0.870`，CV 约 `0.028`。
- `r_star` 在当前设定的标定 R 范围内比例为 `1.000`。
- 在 `8min_data.txt` 样例上，默认 piecewise 曲线下估算 SpO2 中位数约 `85.87%`，5-95 分位约 `85.06%-88.52%`。
- SpO2 window-to-window jump 的 95 分位约 `1.09 pp/10s`，说明时间线本身比较平滑。
- SpO2 与慢调制强度的相关性约 `0.319`，略高于当前门限 `0.30`。
- SpO2 与 ACC 运动强度的相关性约 `-0.253`，在当前门限内。
- 当前 `spo2_calibration_ready_recommended = false`。
- warning 为 `estimated_spo2_mostly_below_normal_resting_range`。

阶段判断：第 8 步显示，当前 `R` 层面已经较稳定，且可以被标定曲线连续换算；但如果某份正常静息数据换算后的 SpO2 整体偏低，就要优先核对“当前算法输出的 R 定义”和“设备标定曲线训练时的 inputR 定义”是否完全一致。尤其要确认标定时用的是不是同样的 `(AC_red/DC_red)/(AC_ir/DC_ir)`、同样的滤波频段、同样的取幅值方法、同样的窗口聚合方式。

#### 第 8 阶段如何看图

`spo2_calibration_dashboard.png`：第一行是进入标定前的 red/IR/green heart-band 波形，用来看第 7 步之后的输入波形是否仍有清楚心搏。第二行是 `r_star` 与第 5 步 `Rproj` 的时间线，绿色背景是当前设置的标定 R 有效范围，两条灰色横线是分段曲线的两个拐点 `0.7` 和 `0.87`。第三行是用标定曲线换算出的 SpO2 时间线，蓝色浅区是常见静息正常范围，绿色浅区是脚本设置的生理显示范围。第四行是相邻窗口 SpO2 跳变量，越低越平滑。第五行把 SpO2、慢调制强度和 ACC 运动强度做鲁棒 z-score 后画在一起，用来看 SpO2 是否还跟残余污染同步漂移。

#### 第 8 阶段指标解释和方向

`accepted_window_count`：进入 SpO2 标定检查的 accepted 窗口数量。越大越好。

`accepted_window_fraction`：accepted 窗口比例。越大越好。

`r_star_median`：accepted 窗口的 `r_star` 中位数。记录型指标，本身没有绝对越大越好或越小越好。

`r_star_cv`：accepted 窗口 `r_star` 的变异系数。越小越稳定。

`r_star_mad`：accepted 窗口 `r_star` 的 MAD。越小越稳定。

`r_star_p05` / `r_star_p95`：accepted 窗口 `r_star` 的 5 分位数和 95 分位数。二者间距越窄越稳定。

`r_in_calibration_range_fraction`：`r_star` 落在 `CALIBRATION_VALID_R_RANGE` 内的比例。越大越好。

`spo2_median`：用 `r_star` 代入标定曲线后的 SpO2 中位数。记录型指标，需要结合真实场景判断是否合理。

`spo2_std` / `spo2_cv` / `spo2_mad`：估算 SpO2 的离散程度。越小越稳定，但不能小到完全失去生理变化。

`spo2_p05` / `spo2_p95`：估算 SpO2 的 5 分位数和 95 分位数。二者间距越窄代表时间线越稳定。

`spo2_unclamped_min` / `spo2_unclamped_max`：clip 之前的 SpO2 最小值和最大值。记录型指标，用来判断标定曲线本身是否把结果推到异常范围。

`spo2_in_physiological_range_fraction`：估算 SpO2 落在脚本设置生理显示范围内的比例。越大越好。

`spo2_in_normal_resting_range_fraction`：估算 SpO2 落在常见静息正常范围 `90%-100%` 内的比例。越大通常越好，但不默认作为硬门限，因为真实受试者可能低氧。

`spo2_clamped_fraction`：估算 SpO2 被 `65-100` clip 的比例。越小越好；如果大量被 clip，说明 R 或标定曲线不匹配。

`spo2_step_from_previous_median_pp`：相邻 accepted 窗口 SpO2 跳变的中位数，单位是百分点。越小越平滑。

`spo2_step_per_10s_p95_pp`：折算到每 10 秒 SpO2 跳变的 95 分位数。越小越好，是判断时间线是否大跳的重要指标。

`spo2_projection_agreement_median_pp`：`r_star` 换算 SpO2 与 `Rproj` 换算 SpO2 的差值中位数，单位是百分点。越小越好。

`r_star_slow_coupling`：`r_star` 与慢调制强度的相关性。绝对值越接近 0 越好。

`r_star_acc_coupling`：`r_star` 与 ACC 运动强度的相关性。绝对值越接近 0 越好。

`spo2_slow_coupling`：估算 SpO2 与慢调制强度的相关性。绝对值越接近 0 越好。

`spo2_acc_coupling`：估算 SpO2 与 ACC 运动强度的相关性。绝对值越接近 0 越好。

`spo2_series_available_fraction`：连续 SpO2 时间线中可用采样点比例。越大越好。

`spo2_calibration_ready_recommended`：是否建议把当前标定 SpO2 结果继续作为主链输出。`true` 更好；当前为 `false`，主要因为 SpO2 与慢调制耦合略超门限，同时估算值整体低于常见静息正常范围。

`warnings`：非硬门限提醒。当前的 `estimated_spo2_mostly_below_normal_resting_range` 表示估算 SpO2 大多低于 `90%`，应核对 R 定义和标定曲线适配性。

#### 第 8 阶段输出文件解释

`spo2_calibration_metrics.json`：第 8 阶段总体指标、门限、标定曲线和 readiness 结论。

`spo2_calibration_window_metrics.csv`：逐窗口 R、SpO2、平滑度、慢调制强度和 ACC 运动强度明细。

`spo2_calibration_features.npz`：连续 `spo2_series`、窗口级 `r_star`、窗口级 SpO2 和上下文强度数组。

`spo2_calibration_dashboard.png`：第 8 阶段总览图，适合快速判断标定后 SpO2 是否可用于后续显示或后处理。

## 3. 每一步都必须保存的证据

后续每个算法版本都应固定输出：

- `before_metrics`
- `after_metrics`
- `delta_metrics`
- `before_after_waveform.png`
- `psd_compare.png`
- `beat_overlay.png`
- `quality_timeline.png`
- `ratio_sweep_dashboard.png`
- `ratio_sweep_score_gallery.png`
- `ratio_sweep_psd_compare.png`
- `spo2_calibration_dashboard.png`

不只看波形是否变平滑，而要同时检查：

- 慢调制/心搏功率比是否下降。
- 心搏主峰是否更尖锐。
- 心搏主峰频率是否稳定。
- green/red/IR 心搏频率是否一致。
- template correlation 是否上升。
- `Rproj` 或 AC/DC 相关特征是否更稳定。
- 可用窗口比例是否上升。
- `r_star` 是否和第 5 步 `Rproj` 同步。
- ratio sweep 的 score curve 是否有清晰谷底。
- ratio-ready residual 是否比 `r=1` 更小。
- `r_star` 是否落在设备标定 R 范围内。
- 标定后的 SpO2 是否平滑、是否被大量 clip。
- 标定后的 SpO2 是否仍与慢调制或 ACC 运动强度同步漂移。

## 4. 当前代码约定

本项目脚本不使用 argparse。所有输入文件、输出文件、窗口长度、频段、是否显示图像等配置，都在脚本顶部常量中修改。

### 一键总流程脚本

脚本：`9ppg_full_pipeline.py`

用途：把当前主链串成一个入口，按顺序执行第 0、1、2、3、4、5、7、8 步。第 6 步 protected ANC 仍保留为诊断旁路，默认不进入主链。

当前默认输入：

```text
INPUT_FILE = "/Users/shiqissszj/Desktop/Sleepon/PPG_Modulated_Signal/Modulated Data/lightXYX114ST.txt"
```

当前最终血氧标定：

```text
FINAL_CALIBRATION_MODEL = "piecewise"
FINAL_PIECEWISE_MODEL_COEFFS = [113.5, -26.34, 0.7, -54.55, -38.55, 0.87]
```

使用方式：

```bash
python 9ppg_full_pipeline.py
```

运行 `lightXYX114ST.txt` 的当前结果：

- 数据时长约 `24468.34 s`，即约 `6.80 h`。
- ratio sweep accepted windows 为 `1197/2442`，比例约 `0.490`。
- `r_star` 中位数约 `0.720`，CV 约 `0.131`。
- piecewise SpO2 中位数约 `93.97%`。
- SpO2 5-95 分位约 `84.63%-97.70%`。
- SpO2 window-to-window jump 的 95 分位约 `1.70 pp/10s`。
- SpO2 与慢调制强度相关性约 `0.023`，与 ACC 运动强度相关性约 `0.146`。
- 当前 `spo2_calibration_ready_recommended = false`，主要因为 accepted window 比例不足、`r_star` CV 偏高。

解释：这份长数据的血氧中位数看起来比 `8min_data.txt` 更接近正常范围，且 SpO2 与慢调制/ACC 的耦合不高；但窗口接受比例只有约一半，`r_star` 跨窗口离散度较大，所以更适合先作为“长时趋势参考”，还不应直接作为完全稳定的最终血氧输出。
