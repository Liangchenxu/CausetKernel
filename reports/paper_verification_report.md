# Paper 数值与静态语法核验报告

- 手稿：paper/main.tex（SHA-256 fc423be5bfb7edda）
- 数值宏文件：paper/verified_values.tex（SHA-256 76d8bd4591e5f8f0）
- 核验宏数量：124
- TeX 编译器：本机未安装

## 核验闸门

| 核验项 | 结果 | 证据 |
|---|---|---|
| Summary JSON finite scan | 通过 | 0 NaN/Inf in exp10/11/12/12b |
| Numeric macro refresh | 通过 | 124 macros match finalized JSON |
| Macro usage | 通过 | all generated macros used |
| Braces | 通过 | balance=0 |
| LaTeX environments | 通过 | balanced |
| Placeholders | 通过 | none |
| left/right pairing | 通过 | left=3, right=3 |
| Citation keys | 通过 | all cited keys defined |
| Bibliography coverage | 通过 | all entries cited |
| Figure files | 通过 | 5 paths, all present |
| Label definitions | 通过 | 37 labels, no duplicates |
| Cross references | 通过 | 13 references resolved |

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
| \ContMinkDip | 0.02873 |
| \ContMinkDipStd | 0.007643 |
| \PpEtaLow | 1.417 |
| \PpEtaMid | 0.8909 |
| \PpEtaHigh | 0.9956 |
| \NarEtaLow | 1.073 |
| \NarEtaMid | 0.8555 |
| \NarEtaHigh | 0.9782 |
| \NarContDip | 0.1819 |
| \NarContDipStd | 0.001811 |
| \NarContJthree | -0.8907 |
| \NarContJthreeStd | 0.05401 |
| \CoordSliceDip | 0.1308 |
| \SolverErrTen | 0.003405 |
| \SolverErrFour | 0.02012 |
| \SchwContNbg | 40000 |
| \SchwContMw | 1200 |
| \SchwSafeP | 0.3834 |
| \SchwSafePlow | -0.879 |
| \SchwSafePhigh | 1.851 |
| \SchwSafeRtwo | 0.1527 |
| \SchwSafeMOriginRtwo | -5.202 |
| \SchwSafeCvOriginRtwo | -5.052 |
| \SchwStrongP | -0.0692 |
| \SchwStrongPlow | -0.4807 |
| \SchwStrongPhigh | 0.7692 |
| \SchwStrongRtwo | 0.02567 |
| \SchwStrongMOriginRtwo | -21.85 |
| \SchwStrongCvOriginRtwo | -20.73 |
| \SchwSafeJthree | -0.4591 |
| \SchwSafeJthreeStd | 0.3525 |
| \SchwStrongJthree | -0.2364 |
| \SchwStrongJthreeStd | 0.6852 |
| \DiamondChecks | 4000 |
| \DiamondViolations | 0 |
| \DiamondRatioDeficit | 3.939\times10^{-5} |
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
| \ExpTwelvebElapsed | 2901 |
| \ExpTwelvebPeak | 9.717 |

## 结构与编译说明

- 所有标量宏及六张数据表的完整行宏均由 scripts/verify_paper_numbers.py 重新读取 results/**/summary.json 后逐字比对。
- 脚本同时检查花括号、left/right、LaTeX 环境配对、占位符、图文件路径、references.bib 引用键完整性与所有文献条目覆盖。
- 本机没有 pdflatex/xelatex/latexmk/bibtex/tectonic，因此无法产出 paper/main.pdf；已按任务预案改做静态语法与引用审计，并生成 arXiv 源包。
