# Paper 数值与静态语法核验报告

- 手稿：paper/main.tex（SHA-256 a4361baa0d87f40b）
- 数值宏文件：paper/verified_values.tex（SHA-256 8a206c16f658138f）
- 核验宏数量：208
- TeX 编译器：本机未安装

## 核验闸门

| 核验项 | 结果 | 证据 |
|---|---|---|
| Summary JSON finite scan | 通过 | 0 NaN/Inf in exp10/11/12/12b |
| Numeric macro refresh | 通过 | 208 macros match finalized JSON |
| Macro usage | 通过 | all generated macros used |
| Braces | 通过 | balance=0 |
| LaTeX environments | 通过 | balanced |
| Placeholders | 通过 | none |
| left/right pairing | 通过 | left=3, right=3 |
| Citation keys | 通过 | all cited keys defined |
| Bibliography coverage | 通过 | all entries cited |
| Figure files | 通过 | 5 paths, all present |
| Label definitions | 通过 | 43 labels, no duplicates |
| Cross references | 通过 | 20 references resolved |
| Uppercase custom macro definitions | 通过 | 208 uppercase custom macros resolved |
| Pure ASCII sources | 通过 | 0 non-ASCII bytes in main.tex/verified_values.tex/references.bib |
| Wide-table overflow guard | 通过 | 5 wide tables compliant |
| BibTeX field and escape audit | 通过 | 11 entries compliant |
| Hard-coded path scan | 通过 | 0 local-path/unrelated-name leaks across 18 files |
| ORCID, attribution, and license metadata | 通过 | orcid=True, attribution=True, license=True |
| 2026 neighbor-reference identifiers and authors | 通过 | five entries verified |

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
| \SchwContMw | 4000 |
| \SchwSafeP | 1.03 |
| \SchwSafePlow | 0.4247 |
| \SchwSafePhigh | 1.568 |
| \SchwSafeRtwo | 0.723 |
| \SchwSafeMOriginRtwo | -0.04636 |
| \SchwStrongP | 2.543 |
| \SchwStrongPlow | 1.531 |
| \SchwStrongPhigh | 3.297 |
| \SchwStrongRtwo | 0.9217 |
| \SchwStrongMOriginRtwo | 0.906 |
| \SchwSafeDeltaP | 1.817 |
| \SchwSafeDeltaPlow | 0.5191 |
| \SchwSafeDeltaPhigh | 2.895 |
| \SchwSafeDeltaRtwo | 0.7779 |
| \SchwSafeDeltaMOrigin | 0.65 |
| \SchwSafeDeltaITwoP | 1.819 |
| \SchwSafeDeltaITwoPlow | 0.8403 |
| \SchwSafeDeltaITwoPhigh | 2.965 |
| \SchwSafeDeltaITwoRtwo | 0.797 |
| \SchwSafeDeltaITwoMOrigin | 0.6373 |
| \SchwSafeDeltaITwoCvOrigin | 0.6464 |
| \SchwStrongDeltaP | 2.825 |
| \SchwStrongDeltaPlow | 1.584 |
| \SchwStrongDeltaPhigh | 3.756 |
| \SchwStrongDeltaRtwo | 0.9241 |
| \SchwStrongDeltaMOrigin | 0.9206 |
| \SchwStrongDeltaITwoP | 2.715 |
| \SchwStrongDeltaITwoPlow | 1.468 |
| \SchwStrongDeltaITwoPhigh | 3.566 |
| \SchwStrongDeltaITwoRtwo | 0.9118 |
| \SchwStrongDeltaITwoMOrigin | 0.9129 |
| \SchwStrongDeltaITwoCvOrigin | 0.919 |
| \SchwSafeJthree | -0.5835 |
| \SchwSafeJthreeStd | 0.3325 |
| \SchwStrongJthree | -0.6531 |
| \SchwStrongJthreeStd | 0.4187 |
| \SchwFlatDip | 0.009322 |
| \SchwFlatDipStd | 0.001285 |
| \SchwFlatITwo | 2.657\times10^{-4} |
| \SchwFlatITwoStd | 6.807\times10^{-5} |
| \SchwFlatJthree | 0.04728 |
| \SchwFlatJthreeStd | 0.3816 |
| \SchwFlatSamples | 4 |
| \SchwSafeFlatDip | 0.01224 |
| \SchwSafeFlatDipStd | 0.003753 |
| \SchwSafeFlatMw | 5000 |
| \SchwSafeNPoints | 5 |
| \SchwStrongNPoints | 5 |
| \SchwSafeRzero | 4, 4.8, 6, 7.5, 9.5 |
| \SchwStrongRzero | 3.8, 4.2, 4.75, 5.4, 6.2 |
| \DiamondChecks | 6800 |
| \DiamondViolations | 0 |
| \DiamondRatioDeficit | 1.481\times10^{-6} |
| \AblChainMink | 0.03865 |
| \AblVolMink | 0.03923 |
| \AblChainSnr | 4.033 |
| \AblVolSnr | 4.006 |
| \AblChainAcc | 93.75\% |
| \AblVolAcc | 93.75\% |
| \AblChainD | 2.632 |
| \AblVolD | 3.263 |
| \AblNoneSnr | 3.208 |
| \AblOneSnr | 1.316 |
| \AblTauSnr | 0.7921 |
| \AblURadSnr | 4.017 |
| \AblFullSnr | 4.033 |
| \AblTauVfour | 100\% |
| \AblURadvfour | 0\% |
| \AblFullVfour | 0\% |
| \AblURadMink | 0.03854 |
| \AblFullMink | 0.03865 |
| \BombelliC | 2.589 |
| \BombelliAlpha | 0.4619 |
| \BombelliRtwo | 0.8977 |
| \BombelliAlphaLow | 0.3994 |
| \BombelliAlphaHigh | 0.7745 |
| \BombelliSingleN | 2.235\times10^{6} |
| \BombelliK | 8 |
| \BombelliEnsemblePer | 2.353\times10^{5} |
| \BombelliEnsembleTotal | 1.883\times10^{6} |
| \BombelliBenchmark | 1.000\times10^{8} |
| \IthreeKasN | 7.570\times10^{-4} |
| \IthreeKasNlow | 2.307\times10^{-4} |
| \IthreeKasNhigh | 0.001459 |
| \IthreeKasUfour | -1.605\times10^{-4} |
| \IthreeKasUfourlow | -5.162\times10^{-4} |
| \IthreeKasUfourhigh | 2.134\times10^{-4} |
| \IthreeKasUtwo | -7.132\times10^{-4} |
| \IthreeKasUtwolow | -9.656\times10^{-4} |
| \IthreeKasUtwohigh | -4.831\times10^{-4} |
| \IthreeKasUone | -0.001108 |
| \IthreeKasUonelow | -0.001449 |
| \IthreeKasUonehigh | -7.809\times10^{-4} |
| \IthreeSchwFour | -1.621\times10^{-4} |
| \IthreeSchwFourlow | -2.766\times10^{-4} |
| \IthreeSchwFourhigh | -3.769\times10^{-5} |
| \IthreeSchwFiveFive | -7.544\times10^{-5} |
| \IthreeSchwFiveFivelow | -1.374\times10^{-4} |
| \IthreeSchwFiveFivehigh | -1.796\times10^{-5} |
| \IthreeSchwNegCount | 5 |
| \IthreeWideNegCount | 1 |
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
| \WaistVfourRate | 0\% |
| \ExpTwelvebElapsed | 5370 |
| \ExpTwelvebPeak | 9.717 |

## 结构与编译说明

- 所有标量宏及数据表的完整行宏均由 scripts/verify_paper_numbers.py 重新读取 results/**/summary.json 后逐字比对。
- 脚本同时检查花括号、left/right、LaTeX 环境配对、占位符、图文件路径、references.bib 引用键完整性与所有文献条目覆盖。
- 本机没有 pdflatex/xelatex/latexmk/bibtex/tectonic，因此无法产出 paper/main.pdf；已按任务预案改做静态语法与引用审计，并生成 arXiv 源包。
