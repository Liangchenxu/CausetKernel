# Paper 数值与静态语法核验报告

- 手稿：paper/main.tex（SHA-256 ff8d14c51e288378）
- 数值宏文件：paper/verified_values.tex（SHA-256 b80dec3a3a6d4040）
- 核验宏数量：145
- TeX 编译器：本机未安装

## 核验闸门

| 核验项 | 结果 | 证据 |
|---|---|---|
| Summary JSON finite scan | 通过 | 0 NaN/Inf in exp10/11/12/12b |
| Numeric macro refresh | 通过 | 145 macros match finalized JSON |
| Macro usage | 通过 | all generated macros used |
| Braces | 通过 | balance=0 |
| LaTeX environments | 通过 | balanced |
| Placeholders | 通过 | none |
| left/right pairing | 通过 | left=3, right=3 |
| Citation keys | 通过 | all cited keys defined |
| Bibliography coverage | 通过 | all entries cited |
| Figure files | 通过 | 5 paths, all present |
| Label definitions | 通过 | 37 labels, no duplicates |
| Cross references | 通过 | 14 references resolved |

## 核心数值来源

| 宏 | finalized JSON 派生值 |
|---|---|
| \BinetMaxErr | 4.103\times10^{-16} |
| \BinetFluct | 6.921\times10^{-15} |
| \BinetPairs | 50 |
| \BinetThreshold | 1.000\times10^{-10} |
| \BinetFluctThreshold | 1.000\times10^{-11} |
| \TransViolations | 0 |
| \MilneCV | 1.636\times10^{-13} |
| \MassDimMink | 3.994 |
| \MassDimMinkStd | 0.02028 |
| \CollapseCount | 11 |
| \OldAxisRtwo | 0.8323 |
| \NewAxisRtwo | 0.9846 |
| \EtaJac | 0.9069 |
| \Ccont | 0.3023 |
| \CrossEtaCV | 0.05168 |
| \ContNbg | 100000 |
| \ContMw | 2500 |
| \ContMinkDip | 0.009136 |
| \ContMinkDipStd | 0.002998 |
| \PpEtaLow | 0.9325 |
| \PpEtaMid | 1.002 |
| \PpEtaHigh | 0.918 |
| \NarEtaLow | 0.9388 |
| \NarEtaMid | 0.8901 |
| \NarEtaHigh | 0.9399 |
| \NarContDip | 0.1748 |
| \NarContDipStd | 0.001317 |
| \NarContJthree | -0.9899 |
| \NarContJthreeStd | 0.002665 |
| \CoordSliceDip | 0.1308 |
| \SolverErrTen | 0.003405 |
| \SolverErrFour | 0.02012 |
| \SchwContNbg | 20000 |
| \SchwContMw | 5000 |
| \SchwSafeP | 0.921 |
| \SchwSafePlow | 0.921 |
| \SchwSafePhigh | 0.921 |
| \SchwSafeRtwo | 1 |
| \SchwSafeMOriginRtwo | -1.911 |
| \SchwSafeCvOriginRtwo | -1.709 |
| \SchwStrongP | 3.144 |
| \SchwStrongPlow | 3.144 |
| \SchwStrongPhigh | 3.144 |
| \SchwStrongRtwo | 1 |
| \SchwStrongMOriginRtwo | 0.9981 |
| \SchwStrongCvOriginRtwo | 0.9809 |
| \SchwSafeJthree | -0.5835 |
| \SchwSafeJthreeStd | 0.3325 |
| \SchwStrongJthree | -0.5784 |
| \SchwStrongJthreeStd | 0.406 |
| \SchwFlatDip | 0.01224 |
| \SchwFlatDipStd | 0.003753 |
| \SchwFlatITwo | 4.918\times10^{-4} |
| \SchwFlatITwoStd | 2.756\times10^{-4} |
| \SchwFlatJthree | 0.5959 |
| \SchwFlatJthreeStd | 0.3887 |
| \SchwFlatSamples | 2 |
| \SchwSafeEffN | 2 |
| \SchwStrongEffN | 2 |
| \SchwSafeEffRzero | 4, 6 |
| \SchwStrongEffRzero | 4, 4.65 |
| \SchwSafeAllP | 1.03 |
| \SchwSafeAllPlow | 0.4247 |
| \SchwSafeAllPhigh | 1.568 |
| \SchwSafeAllRtwo | 0.723 |
| \SchwSafeAllMOriginRtwo | -0.04636 |
| \SchwStrongAllP | 1.641 |
| \SchwStrongAllPlow | 1.271 |
| \SchwStrongAllPhigh | 2.133 |
| \SchwStrongAllRtwo | 0.9479 |
| \SchwStrongAllMOriginRtwo | 0.7968 |
| \DiamondChecks | 4400 |
| \DiamondViolations | 0 |
| \DiamondRatioDeficit | 2.968\times10^{-5} |
| \WideN | 15000 |
| \WideSamples | 10 |
| \WideTotal | 50 |
| \WideMinkDip | 0.0287 |
| \WideMinkITwo | 0.002594 |
| \WideDeltaWeylP | 1.863 |
| \WideDeltaWeylPlow | 0.2978 |
| \WideDeltaWeylPhigh | 4.229 |
| \WideDeltaWeylRtwo | 0.8712 |
| \WideDeltaITwoP | 1.605 |
| \WideDeltaITwoPlow | 0.4033 |
| \WideDeltaITwoPhigh | 4.209 |
| \WideDeltaITwoRtwo | 0.8017 |
| \WideVthreeStrong | 0.8341 |
| \WideVthreeWeak | 0.6265 |
| \WideVfourRate | 0 |
| \JthreeN | 0.3701 |
| \JthreeUfour | -0.1053 |
| \JthreeUtwo | -0.6486 |
| \JthreeUone | -0.9438 |
| \TheoryN | 0.2524 |
| \TheoryUfour | -0.5399 |
| \TheoryUtwo | -0.8417 |
| \TheoryUone | -1 |
| \AccNIJthree | 65.62\% |
| \AccNIskew | 65.62\% |
| \AccIDJthree | 78.12\% |
| \AccIDskew | 81.25\% |
| \AccNDJthree | 96.88\% |
| \AccNDskew | 93.75\% |
| \DNIJthree | 1.085 |
| \DIDJthree | 2.073 |
| \DNDJthree | 3.277 |
| \FivePointP | 1.307 |
| \FivePointPlow | 0.7005 |
| \FivePointPhigh | 1.957 |
| \FivePointRtwo | 0.9296 |
| \FivePointCvOriginRtwo | -0.1697 |
| \MinkAnovaPChain | 0.9477 |
| \MinkAnovaPDip | 0.7254 |
| \MinkAnovaPJthree | 0.2688 |
| \DopplerSlope | 2.025 |
| \DopplerRtwo | 0.9829 |
| \ConfN | 15000 |
| \ConfAlphaRtwo | 0.902 |
| \ConfOmegaRtwo | 0.7441 |
| \ConfOmegaWperpRtwo | 0.7246 |
| \BlindPpEich | 50\% |
| \BlindPpDmm | 58.33\% |
| \BlindPpVseven | 91.67\% |
| \BlindMinkEich | 54.17\% |
| \BlindMinkDmm | 45.83\% |
| \BlindMinkVseven | 75\% |
| \SchwAxisStwo | 0.6981 |
| \SchwAxisRadial | 0.02077 |
| \SchwVthree | 0.8216 |
| \SchwVfourRate | 0 |
| \WaistLow | 0.35 |
| \WaistHigh | 0.65 |
| \WaistSePpLow | 2.911 |
| \WaistSePpHigh | 4.081 |
| \WaistSeSchLow | 1.135 |
| \WaistSeSchHigh | 1.507 |
| \ExpTwelvebElapsed | 3774 |
| \ExpTwelvebPeak | 9.717 |

## 结构与编译说明

- 所有标量宏及六张数据表的完整行宏均由 scripts/verify_paper_numbers.py 重新读取 results/**/summary.json 后逐字比对。
- 脚本同时检查花括号、left/right、LaTeX 环境配对、占位符、图文件路径、references.bib 引用键完整性与所有文献条目覆盖。
- 本机没有 pdflatex/xelatex/latexmk/bibtex/tectonic，因此无法产出 paper/main.pdf；已按任务预案改做静态语法与引用审计，并生成 arXiv 源包。
