# Grouped GEMM audit

**NEGATIVE_RESULT, GATE_FAIL, CV_UNSTABLE**

Latency CV uses sample SD / mean over five rounds. Speedup uses the ratio of median latencies. Each GPU must pass all six B comparisons at ≥ 1.10×. Seed 42 is audited and excluded from evaluation.

A measures GEMM, B includes GPU task table construction or offset scan, C includes routing, pack and unpack. Plots show medians across three evaluation seeds. GAP indicates missing data.

Idle CTA share = (U−Q)/U. Tail padding share = (64Q−R)/(64Q). Dense padded BMM waste requires per-expert counts unavailable in this CSV. Timing ratios isolate launch variants. Hardware causes require profiling.

## NVIDIA GeForce RTX 4090 (sm_89) · 211ad3638d2f11d19b72532c77e820e5e6e0e7f1

### B primary gate

|Cell|Seed|Static ms|Persistent ms|Speedup ×|Result|
|---|---:|---:|---:|---:|---|
|T512_hotspot|123|0.7532|0.6814|1.1052|PASS|
|T512_hotspot|456|0.7527|0.6899|1.0910|NEGATIVE_RESULT|
|T512_hotspot|789|0.7598|0.6966|1.0907|NEGATIVE_RESULT|
|T4096_hotspot|123|2.3681|1.4660|1.6153|PASS|
|T4096_hotspot|456|2.3762|1.4712|1.6152|PASS|
|T4096_hotspot|789|2.3519|1.4526|1.6191|PASS|

### B attribution

|Cell|Seed|Static/Tight ×|Tight/Persistent ×|Static/Persistent ×|Idle CTA %|Tail padding %|
|---|---:|---:|---:|---:|---:|---:|
|T32_balanced|123|0.9999|1.1033|1.1033|9.8361|96.3636|
|T32_balanced|456|0.9993|1.1088|1.1080|16.3934|96.0784|
|T32_balanced|789|0.9970|1.0832|1.0799|9.8361|96.3636|
|T32_hotspot|123|1.0040|1.0222|1.0263|42.6230|94.2857|
|T32_hotspot|456|1.0029|1.0606|1.0637|39.3443|94.5946|
|T32_hotspot|789|0.9944|1.0542|1.0483|39.3443|94.5946|
|T32_concentrated|123|1.7342|1.0106|1.7526|91.8033|60.0000|
|T32_concentrated|456|1.7701|0.9926|1.7570|91.8033|60.0000|
|T32_concentrated|789|1.7194|0.9985|1.7167|91.8033|60.0000|
|T512_balanced|123|1.0001|1.1070|1.1071|34.0659|46.6667|
|T512_balanced|456|1.0012|1.0921|1.0934|34.0659|46.6667|
|T512_balanced|789|0.9984|1.1005|1.0987|34.0659|46.6667|
|T512_hotspot|123|1.0012|1.1039|1.1052|16.4835|57.8947|
|T512_hotspot|456|0.9914|1.1004|1.0910|15.3846|58.4416|
|T512_hotspot|789|1.0011|1.0895|1.0907|14.2857|58.9744|
|T512_concentrated|123|1.0008|0.9406|0.9413|61.5385|8.5714|
|T512_concentrated|456|0.9989|0.9338|0.9328|61.5385|8.5714|
|T512_concentrated|789|0.9978|0.9167|0.9147|61.5385|8.5714|
|T4096_balanced|123|1.0026|1.9190|1.9241|6.9841|12.6280|
|T4096_balanced|456|1.0023|1.9357|1.9402|7.9365|11.7241|
|T4096_balanced|789|0.9994|1.9678|1.9667|7.3016|12.3288|
|T4096_hotspot|123|0.9928|1.6270|1.6153|11.1111|8.5714|
|T4096_hotspot|456|0.9983|1.6179|1.6152|11.7460|7.9137|
|T4096_hotspot|789|0.9998|1.6193|1.6191|11.7460|7.9137|
|T4096_concentrated|123|0.9855|1.0175|1.0027|17.7778|1.1583|
|T4096_concentrated|456|1.0001|0.9918|0.9919|17.7778|1.1583|
|T4096_concentrated|789|0.9878|1.0113|0.9990|17.7778|1.1583|

### v1 -> v2 Evolution Ladder & `torch._grouped_mm` / `triton_tuned` Comparison

Values are latency (ms): median across 5 rounds per seed, then median across 3 evaluation seeds.

|Regime|Cell|v1 Static|cuda_v2_static|v1 Tight|cuda_v2_tight|v1 Persistent|cuda_v2_persistent|torch_grouped_mm|triton_tuned|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B|T32_balanced|0.6451|0.6452|0.6471|0.6443|0.5974|0.6363|0.7961|0.3563|
|B|T32_hotspot|0.4376|0.4403|0.4401|0.4395|0.4174|0.4338|0.6014|0.2438|
|B|T32_concentrated|0.0401|0.0450|0.0231|0.0276|0.0229|0.0280|0.2681|0.0643|
|B|T512_balanced|0.7839|0.7825|0.7852|0.7843|0.7093|0.7383|1.0781|0.4076|
|B|T512_hotspot|0.7532|0.7768|0.7589|0.7762|0.6899|0.7374|0.9435|0.4142|
|B|T512_concentrated|0.1719|0.1286|0.1720|0.1265|0.1868|0.1416|0.2458|0.1007|
|B|T4096_balanced|2.5124|2.2319|2.5058|2.2337|1.3009|1.0262|0.9436|0.6454|
|B|T4096_hotspot|2.3681|2.2153|2.3802|2.2183|1.4660|1.3384|1.3075|0.7395|
|B|T4096_concentrated|1.2574|0.9458|1.2729|0.9453|1.2586|0.9341|0.7807|0.5566|
|C|T32_balanced|0.8230|0.8222|0.8231|0.8208|0.7700|0.8117|1.0286|0.6157|
|C|T32_hotspot|0.6143|0.6165|0.6126|0.6145|0.5920|0.6143|0.8267|0.5045|
|C|T32_concentrated|0.2125|0.2177|0.2041|0.2038|0.2021|0.2073|0.5019|0.2999|
|C|T512_balanced|0.9795|0.9782|0.9805|0.9787|0.9060|0.9331|1.2899|0.6925|
|C|T512_hotspot|0.9474|0.9697|0.9550|0.9666|0.8857|0.9218|1.1774|0.6983|
|C|T512_concentrated|0.3500|0.3066|0.3509|0.3050|0.3611|0.3166|0.4680|0.3672|
|C|T4096_balanced|2.9005|2.6132|2.8948|2.6151|1.6747|1.4199|1.3362|1.0629|
|C|T4096_hotspot|2.7408|2.5925|2.7481|2.5939|1.8120|1.6958|1.7185|1.1371|
|C|T4096_concentrated|1.6195|1.3095|1.6243|1.3059|1.6436|1.2942|1.1934|0.9667|

## GATE_FAIL

- results.csv:8 ('sm_89', (32, 'balanced'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020688673248514533 row=0.00022029846149962395
- results.csv:24 ('sm_89', (32, 'balanced'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:26 ('sm_89', (32, 'balanced'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:30 ('sm_89', (32, 'balanced'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:31 ('sm_89', (32, 'balanced'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020688673248514533 row=0.00022029846149962395
- results.csv:35 ('sm_89', (32, 'balanced'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:58 ('sm_89', (32, 'balanced'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:60 ('sm_89', (32, 'balanced'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:73 ('sm_89', (32, 'balanced'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020688673248514533 row=0.00022029846149962395
- results.csv:86 ('sm_89', (32, 'balanced'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020688673248514533 row=0.00022029846149962395
- results.csv:106 ('sm_89', (32, 'balanced'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:109 ('sm_89', (32, 'balanced'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:127 ('sm_89', (32, 'balanced'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:133 ('sm_89', (32, 'balanced'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.0002068831818178296 row=0.00022026161605026573
- results.csv:137 ('sm_89', (32, 'balanced'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020688673248514533 row=0.00022029846149962395
- results.csv:157 ('sm_89', (32, 'balanced'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:162 ('sm_89', (32, 'balanced'), 456, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:167 ('sm_89', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020725917420350015 row=0.0002185063494835049
- results.csv:170 ('sm_89', (32, 'balanced'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:175 ('sm_89', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020725917420350015 row=0.0002185063494835049
- results.csv:191 ('sm_89', (32, 'balanced'), 456, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:198 ('sm_89', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020725917420350015 row=0.0002185063494835049
- results.csv:200 ('sm_89', (32, 'balanced'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:202 ('sm_89', (32, 'balanced'), 456, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:226 ('sm_89', (32, 'balanced'), 456, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:240 ('sm_89', (32, 'balanced'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:246 ('sm_89', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020725917420350015 row=0.0002185063494835049
- results.csv:256 ('sm_89', (32, 'balanced'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:266 ('sm_89', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020725917420350015 row=0.0002185063494835049
- results.csv:273 ('sm_89', (32, 'balanced'), 456, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020726221555378288 row=0.0002185063494835049
- results.csv:285 ('sm_89', (32, 'balanced'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:300 ('sm_89', (32, 'balanced'), 789, 'C', 'Static') round 1 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:324 ('sm_89', (32, 'balanced'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:328 ('sm_89', (32, 'balanced'), 789, 'C', 'Static') round 2 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:338 ('sm_89', (32, 'balanced'), 789, 'C', 'Static') round 3 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:341 ('sm_89', (32, 'balanced'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:366 ('sm_89', (32, 'balanced'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:384 ('sm_89', (32, 'balanced'), 789, 'C', 'Static') round 4 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:407 ('sm_89', (32, 'balanced'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:411 ('sm_89', (32, 'balanced'), 789, 'C', 'Static') round 5 pass_gate=False rel=0.00020677066640928388 row=0.00021816164371557534
- results.csv:428 ('sm_89', (32, 'hotspot'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020735377620439976 row=0.00021827869932167232
- results.csv:444 ('sm_89', (32, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:446 ('sm_89', (32, 'hotspot'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:450 ('sm_89', (32, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:451 ('sm_89', (32, 'hotspot'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020735377620439976 row=0.00021827869932167232
- results.csv:455 ('sm_89', (32, 'hotspot'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:478 ('sm_89', (32, 'hotspot'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:480 ('sm_89', (32, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:493 ('sm_89', (32, 'hotspot'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020735377620439976 row=0.00021827869932167232
- results.csv:506 ('sm_89', (32, 'hotspot'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020735377620439976 row=0.00021827869932167232
- results.csv:526 ('sm_89', (32, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:529 ('sm_89', (32, 'hotspot'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:547 ('sm_89', (32, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:553 ('sm_89', (32, 'hotspot'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.00020734606368932873 row=0.00021827869932167232
- results.csv:557 ('sm_89', (32, 'hotspot'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020735377620439976 row=0.00021827869932167232
- results.csv:577 ('sm_89', (32, 'hotspot'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:582 ('sm_89', (32, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:587 ('sm_89', (32, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002062696439679712 row=0.00022242280829232186
- results.csv:590 ('sm_89', (32, 'hotspot'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:595 ('sm_89', (32, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002062696439679712 row=0.00022242280829232186
- results.csv:611 ('sm_89', (32, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:618 ('sm_89', (32, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002062696439679712 row=0.00022242280829232186
- results.csv:620 ('sm_89', (32, 'hotspot'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:622 ('sm_89', (32, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:646 ('sm_89', (32, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:660 ('sm_89', (32, 'hotspot'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:666 ('sm_89', (32, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002062696439679712 row=0.00022242280829232186
- results.csv:676 ('sm_89', (32, 'hotspot'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:686 ('sm_89', (32, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002062696439679712 row=0.00022242280829232186
- results.csv:693 ('sm_89', (32, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020627972844522446 row=0.00022242280829232186
- results.csv:705 ('sm_89', (32, 'hotspot'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:719 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:720 ('sm_89', (32, 'hotspot'), 789, 'C', 'Static') round 1 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:722 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:731 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:741 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:744 ('sm_89', (32, 'hotspot'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:748 ('sm_89', (32, 'hotspot'), 789, 'C', 'Static') round 2 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:758 ('sm_89', (32, 'hotspot'), 789, 'C', 'Static') round 3 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:761 ('sm_89', (32, 'hotspot'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:777 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:781 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:786 ('sm_89', (32, 'hotspot'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:802 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:804 ('sm_89', (32, 'hotspot'), 789, 'C', 'Static') round 4 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:807 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:815 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:823 ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:827 ('sm_89', (32, 'hotspot'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:831 ('sm_89', (32, 'hotspot'), 789, 'C', 'Static') round 5 pass_gate=False rel=0.00020710164972115308 row=0.00021794484928250313
- results.csv:846 ('sm_89', (32, 'concentrated'), 123, 'B', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:848 ('sm_89', (32, 'concentrated'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:854 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.bmm') round 1 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:864 ('sm_89', (32, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020681113528553396 row=0.0002185938210459426
- results.csv:866 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.0002068111498374492 row=0.0002185938210459426
- results.csv:870 ('sm_89', (32, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020681113528553396 row=0.0002185938210459426
- results.csv:871 ('sm_89', (32, 'concentrated'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:875 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.0002068111498374492 row=0.0002185938210459426
- results.csv:879 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.bmm') round 2 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:889 ('sm_89', (32, 'concentrated'), 123, 'B', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:898 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.0002068111498374492 row=0.0002185938210459426
- results.csv:900 ('sm_89', (32, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020681113528553396 row=0.0002185938210459426
- results.csv:904 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.bmm') round 3 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:913 ('sm_89', (32, 'concentrated'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:918 ('sm_89', (32, 'concentrated'), 123, 'B', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:926 ('sm_89', (32, 'concentrated'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:928 ('sm_89', (32, 'concentrated'), 123, 'B', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:946 ('sm_89', (32, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020681113528553396 row=0.0002185938210459426
- results.csv:948 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.bmm') round 4 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:949 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.0002068111498374492 row=0.0002185938210459426
- results.csv:954 ('sm_89', (32, 'concentrated'), 123, 'B', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:956 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.bmm') round 5 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:967 ('sm_89', (32, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020681113528553396 row=0.0002185938210459426
- results.csv:973 ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.0002068111498374492 row=0.0002185938210459426
- results.csv:977 ('sm_89', (32, 'concentrated'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020683513139374554 row=0.00021860630658920854
- results.csv:983 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:986 ('sm_89', (32, 'concentrated'), 456, 'C', 'triton_matched') round 1 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:997 ('sm_89', (32, 'concentrated'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1002 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1004 ('sm_89', (32, 'concentrated'), 456, 'C', 'Persistent') round 1 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1005 ('sm_89', (32, 'concentrated'), 456, 'A', 'triton_matched') round 1 pass_gate=False rel=0.00020656330161727965 row=0.00021772069158032537
- results.csv:1007 ('sm_89', (32, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020653939282055944 row=0.00021770402963738889
- results.csv:1010 ('sm_89', (32, 'concentrated'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1012 ('sm_89', (32, 'concentrated'), 456, 'A', 'triton_matched') round 2 pass_gate=False rel=0.00020656330161727965 row=0.00021772069158032537
- results.csv:1015 ('sm_89', (32, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020653939282055944 row=0.00021770402963738889
- results.csv:1027 ('sm_89', (32, 'concentrated'), 456, 'C', 'triton_matched') round 2 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1031 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1033 ('sm_89', (32, 'concentrated'), 456, 'C', 'Persistent') round 2 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1035 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1038 ('sm_89', (32, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020653939282055944 row=0.00021770402963738889
- results.csv:1040 ('sm_89', (32, 'concentrated'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1042 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1045 ('sm_89', (32, 'concentrated'), 456, 'A', 'triton_matched') round 3 pass_gate=False rel=0.00020656330161727965 row=0.00021772069158032537
- results.csv:1049 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1063 ('sm_89', (32, 'concentrated'), 456, 'C', 'triton_matched') round 3 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1064 ('sm_89', (32, 'concentrated'), 456, 'C', 'Persistent') round 3 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1066 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1073 ('sm_89', (32, 'concentrated'), 456, 'A', 'triton_matched') round 4 pass_gate=False rel=0.00020656330161727965 row=0.00021772069158032537
- results.csv:1076 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1080 ('sm_89', (32, 'concentrated'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1081 ('sm_89', (32, 'concentrated'), 456, 'C', 'triton_matched') round 4 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1083 ('sm_89', (32, 'concentrated'), 456, 'C', 'Persistent') round 4 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1086 ('sm_89', (32, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020653939282055944 row=0.00021770402963738889
- results.csv:1094 ('sm_89', (32, 'concentrated'), 456, 'A', 'triton_matched') round 5 pass_gate=False rel=0.00020656330161727965 row=0.00021772069158032537
- results.csv:1095 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1096 ('sm_89', (32, 'concentrated'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1104 ('sm_89', (32, 'concentrated'), 456, 'C', 'triton_matched') round 5 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1106 ('sm_89', (32, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020653939282055944 row=0.00021770402963738889
- results.csv:1111 ('sm_89', (32, 'concentrated'), 456, 'C', 'Persistent') round 5 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1113 ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.0002065633307211101 row=0.00021772069158032537
- results.csv:1125 ('sm_89', (32, 'concentrated'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1128 ('sm_89', (32, 'concentrated'), 789, 'B', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1130 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_tuned') round 1 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1139 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1140 ('sm_89', (32, 'concentrated'), 789, 'C', 'Static') round 1 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1142 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1143 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_matched') round 1 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1150 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_tuned') round 2 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1151 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1161 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1164 ('sm_89', (32, 'concentrated'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1168 ('sm_89', (32, 'concentrated'), 789, 'C', 'Static') round 2 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1171 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_matched') round 2 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1176 ('sm_89', (32, 'concentrated'), 789, 'B', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1178 ('sm_89', (32, 'concentrated'), 789, 'C', 'Static') round 3 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1180 ('sm_89', (32, 'concentrated'), 789, 'B', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1181 ('sm_89', (32, 'concentrated'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1183 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_matched') round 3 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1186 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_tuned') round 3 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1197 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1201 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1206 ('sm_89', (32, 'concentrated'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1207 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_matched') round 4 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1210 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_tuned') round 4 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1218 ('sm_89', (32, 'concentrated'), 789, 'B', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1222 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1224 ('sm_89', (32, 'concentrated'), 789, 'C', 'Static') round 4 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1227 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1234 ('sm_89', (32, 'concentrated'), 789, 'B', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1235 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1243 ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1247 ('sm_89', (32, 'concentrated'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1251 ('sm_89', (32, 'concentrated'), 789, 'C', 'Static') round 5 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1252 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_matched') round 5 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1258 ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_tuned') round 5 pass_gate=False rel=0.00020692322868853807 row=0.00021768620354123414
- results.csv:1268 ('sm_89', (512, 'balanced'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020689652592409402 row=0.00022564438404515386
- results.csv:1284 ('sm_89', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1286 ('sm_89', (512, 'balanced'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1290 ('sm_89', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1291 ('sm_89', (512, 'balanced'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020689652592409402 row=0.00022564438404515386
- results.csv:1295 ('sm_89', (512, 'balanced'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1318 ('sm_89', (512, 'balanced'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1320 ('sm_89', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1333 ('sm_89', (512, 'balanced'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020689652592409402 row=0.00022564438404515386
- results.csv:1346 ('sm_89', (512, 'balanced'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020689652592409402 row=0.00022564438404515386
- results.csv:1366 ('sm_89', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1369 ('sm_89', (512, 'balanced'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1387 ('sm_89', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1393 ('sm_89', (512, 'balanced'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.0002068704052362591 row=0.00022562574304174632
- results.csv:1397 ('sm_89', (512, 'balanced'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020689652592409402 row=0.00022564438404515386
- results.csv:1417 ('sm_89', (512, 'balanced'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1422 ('sm_89', (512, 'balanced'), 456, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1427 ('sm_89', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020703465270344168 row=0.0002249489480163902
- results.csv:1430 ('sm_89', (512, 'balanced'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1435 ('sm_89', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020703465270344168 row=0.0002249489480163902
- results.csv:1451 ('sm_89', (512, 'balanced'), 456, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1458 ('sm_89', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020703465270344168 row=0.0002249489480163902
- results.csv:1460 ('sm_89', (512, 'balanced'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1462 ('sm_89', (512, 'balanced'), 456, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1486 ('sm_89', (512, 'balanced'), 456, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1500 ('sm_89', (512, 'balanced'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1506 ('sm_89', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020703465270344168 row=0.0002249489480163902
- results.csv:1516 ('sm_89', (512, 'balanced'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1526 ('sm_89', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020703465270344168 row=0.0002249489480163902
- results.csv:1533 ('sm_89', (512, 'balanced'), 456, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020706106442958117 row=0.00022496067686006427
- results.csv:1545 ('sm_89', (512, 'balanced'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1560 ('sm_89', (512, 'balanced'), 789, 'C', 'Static') round 1 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1584 ('sm_89', (512, 'balanced'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1588 ('sm_89', (512, 'balanced'), 789, 'C', 'Static') round 2 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1598 ('sm_89', (512, 'balanced'), 789, 'C', 'Static') round 3 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1601 ('sm_89', (512, 'balanced'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1626 ('sm_89', (512, 'balanced'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1644 ('sm_89', (512, 'balanced'), 789, 'C', 'Static') round 4 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1667 ('sm_89', (512, 'balanced'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1671 ('sm_89', (512, 'balanced'), 789, 'C', 'Static') round 5 pass_gate=False rel=0.00020711307297460735 row=0.00022407447977457196
- results.csv:1688 ('sm_89', (512, 'hotspot'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020716121071018279 row=0.000223716429900378
- results.csv:1704 ('sm_89', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020715122809633613 row=0.00022369174985215068
- results.csv:1706 ('sm_89', (512, 'hotspot'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.00020715119899250567 row=0.00022369174985215068
- results.csv:1710 ('sm_89', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020715122809633613 row=0.00022369174985215068
- results.csv:1711 ('sm_89', (512, 'hotspot'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020716121071018279 row=0.000223716429900378
- results.csv:1715 ('sm_89', (512, 'hotspot'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.00020715119899250567 row=0.00022369174985215068
- results.csv:1738 ('sm_89', (512, 'hotspot'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.00020715119899250567 row=0.00022369174985215068
- results.csv:1740 ('sm_89', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020715122809633613 row=0.00022369174985215068
- results.csv:1753 ('sm_89', (512, 'hotspot'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020716121071018279 row=0.000223716429900378
- results.csv:1766 ('sm_89', (512, 'hotspot'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020716121071018279 row=0.000223716429900378
- results.csv:1786 ('sm_89', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020715122809633613 row=0.00022369174985215068
- results.csv:1789 ('sm_89', (512, 'hotspot'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.00020715119899250567 row=0.00022369174985215068
- results.csv:1807 ('sm_89', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020715122809633613 row=0.00022369174985215068
- results.csv:1813 ('sm_89', (512, 'hotspot'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.00020715119899250567 row=0.00022369174985215068
- results.csv:1817 ('sm_89', (512, 'hotspot'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020716121071018279 row=0.000223716429900378
- results.csv:1837 ('sm_89', (512, 'hotspot'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1842 ('sm_89', (512, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1847 ('sm_89', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002070500049740076 row=0.00022497129975818098
- results.csv:1850 ('sm_89', (512, 'hotspot'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1855 ('sm_89', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002070500049740076 row=0.00022497129975818098
- results.csv:1871 ('sm_89', (512, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1878 ('sm_89', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002070500049740076 row=0.00022497129975818098
- results.csv:1880 ('sm_89', (512, 'hotspot'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1882 ('sm_89', (512, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1906 ('sm_89', (512, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1920 ('sm_89', (512, 'hotspot'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1926 ('sm_89', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002070500049740076 row=0.00022497129975818098
- results.csv:1936 ('sm_89', (512, 'hotspot'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1946 ('sm_89', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002070500049740076 row=0.00022497129975818098
- results.csv:1953 ('sm_89', (512, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020705776114482433 row=0.00022497129975818098
- results.csv:1965 ('sm_89', (512, 'hotspot'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:1980 ('sm_89', (512, 'hotspot'), 789, 'C', 'Static') round 1 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2004 ('sm_89', (512, 'hotspot'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2008 ('sm_89', (512, 'hotspot'), 789, 'C', 'Static') round 2 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2018 ('sm_89', (512, 'hotspot'), 789, 'C', 'Static') round 3 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2021 ('sm_89', (512, 'hotspot'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2046 ('sm_89', (512, 'hotspot'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2064 ('sm_89', (512, 'hotspot'), 789, 'C', 'Static') round 4 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2087 ('sm_89', (512, 'hotspot'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2091 ('sm_89', (512, 'hotspot'), 789, 'C', 'Static') round 5 pass_gate=False rel=0.00020703983318526298 row=0.0002228452794952318
- results.csv:2108 ('sm_89', (512, 'concentrated'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2124 ('sm_89', (512, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020703421614598483 row=0.0002253844286315143
- results.csv:2126 ('sm_89', (512, 'concentrated'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2130 ('sm_89', (512, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020703421614598483 row=0.0002253844286315143
- results.csv:2131 ('sm_89', (512, 'concentrated'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2135 ('sm_89', (512, 'concentrated'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2158 ('sm_89', (512, 'concentrated'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2160 ('sm_89', (512, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020703421614598483 row=0.0002253844286315143
- results.csv:2173 ('sm_89', (512, 'concentrated'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2186 ('sm_89', (512, 'concentrated'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2206 ('sm_89', (512, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020703421614598483 row=0.0002253844286315143
- results.csv:2209 ('sm_89', (512, 'concentrated'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2227 ('sm_89', (512, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020703421614598483 row=0.0002253844286315143
- results.csv:2233 ('sm_89', (512, 'concentrated'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2237 ('sm_89', (512, 'concentrated'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.0002070342015940696 row=0.0002253844286315143
- results.csv:2243 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2248 ('sm_89', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 1 pass_gate=False rel=0.00020712103287223727 row=0.00022411734971683472
- results.csv:2257 ('sm_89', (512, 'concentrated'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2262 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2265 ('sm_89', (512, 'concentrated'), 456, 'A', 'triton_matched') round 1 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2267 ('sm_89', (512, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2270 ('sm_89', (512, 'concentrated'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2272 ('sm_89', (512, 'concentrated'), 456, 'A', 'triton_matched') round 2 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2275 ('sm_89', (512, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2289 ('sm_89', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 2 pass_gate=False rel=0.00020712103287223727 row=0.00022411734971683472
- results.csv:2291 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2295 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2298 ('sm_89', (512, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2300 ('sm_89', (512, 'concentrated'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2302 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2305 ('sm_89', (512, 'concentrated'), 456, 'A', 'triton_matched') round 3 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2309 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2315 ('sm_89', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 3 pass_gate=False rel=0.00020712103287223727 row=0.00022411734971683472
- results.csv:2326 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2327 ('sm_89', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 4 pass_gate=False rel=0.00020712103287223727 row=0.00022411734971683472
- results.csv:2333 ('sm_89', (512, 'concentrated'), 456, 'A', 'triton_matched') round 4 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2336 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2340 ('sm_89', (512, 'concentrated'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2346 ('sm_89', (512, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2354 ('sm_89', (512, 'concentrated'), 456, 'A', 'triton_matched') round 5 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2355 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2356 ('sm_89', (512, 'concentrated'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2366 ('sm_89', (512, 'concentrated'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2373 ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020714083802886307 row=0.00022416913998313248
- results.csv:2381 ('sm_89', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 5 pass_gate=False rel=0.00020712103287223727 row=0.00022411734971683472
- results.csv:2385 ('sm_89', (512, 'concentrated'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2390 ('sm_89', (512, 'concentrated'), 789, 'A', 'triton_tuned') round 1 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2399 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2400 ('sm_89', (512, 'concentrated'), 789, 'C', 'Static') round 1 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2402 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2410 ('sm_89', (512, 'concentrated'), 789, 'A', 'triton_tuned') round 2 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2411 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2421 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2424 ('sm_89', (512, 'concentrated'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2428 ('sm_89', (512, 'concentrated'), 789, 'C', 'Static') round 2 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2438 ('sm_89', (512, 'concentrated'), 789, 'C', 'Static') round 3 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2441 ('sm_89', (512, 'concentrated'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2446 ('sm_89', (512, 'concentrated'), 789, 'A', 'triton_tuned') round 3 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2457 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2461 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2466 ('sm_89', (512, 'concentrated'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2470 ('sm_89', (512, 'concentrated'), 789, 'A', 'triton_tuned') round 4 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2482 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2484 ('sm_89', (512, 'concentrated'), 789, 'C', 'Static') round 4 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2487 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2495 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2503 ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2507 ('sm_89', (512, 'concentrated'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2511 ('sm_89', (512, 'concentrated'), 789, 'C', 'Static') round 5 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2518 ('sm_89', (512, 'concentrated'), 789, 'A', 'triton_tuned') round 5 pass_gate=False rel=0.00020725801005028188 row=0.00022347693447954953
- results.csv:2544 ('sm_89', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2546 ('sm_89', (4096, 'balanced'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2550 ('sm_89', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2555 ('sm_89', (4096, 'balanced'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2578 ('sm_89', (4096, 'balanced'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2580 ('sm_89', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2626 ('sm_89', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2629 ('sm_89', (4096, 'balanced'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2647 ('sm_89', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2653 ('sm_89', (4096, 'balanced'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.00020698811567854136 row=0.00022821487800683826
- results.csv:2687 ('sm_89', (4096, 'balanced'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020704040070995688 row=0.0002247109223389998
- results.csv:2695 ('sm_89', (4096, 'balanced'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020704040070995688 row=0.0002247109223389998
- results.csv:2718 ('sm_89', (4096, 'balanced'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020704040070995688 row=0.0002247109223389998
- results.csv:2766 ('sm_89', (4096, 'balanced'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020704040070995688 row=0.0002247109223389998
- results.csv:2786 ('sm_89', (4096, 'balanced'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020704040070995688 row=0.0002247109223389998
- results.csv:2805 ('sm_89', (4096, 'balanced'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.000207048055017367 row=0.0002263257629238069
- results.csv:2844 ('sm_89', (4096, 'balanced'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.000207048055017367 row=0.0002263257629238069
- results.csv:2861 ('sm_89', (4096, 'balanced'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.000207048055017367 row=0.0002263257629238069
- results.csv:2886 ('sm_89', (4096, 'balanced'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.000207048055017367 row=0.0002263257629238069
- results.csv:2927 ('sm_89', (4096, 'balanced'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.000207048055017367 row=0.0002263257629238069
- results.csv:2964 ('sm_89', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020698070875369012 row=0.0002248442906420678
- results.csv:2966 ('sm_89', (4096, 'hotspot'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.00020698072330560535 row=0.0002248442906420678
- results.csv:2970 ('sm_89', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020698070875369012 row=0.0002248442906420678
- results.csv:2975 ('sm_89', (4096, 'hotspot'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.00020698072330560535 row=0.0002248442906420678
- results.csv:2998 ('sm_89', (4096, 'hotspot'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.00020698072330560535 row=0.0002248442906420678
- results.csv:3000 ('sm_89', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020698070875369012 row=0.0002248442906420678
- results.csv:3046 ('sm_89', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020698070875369012 row=0.0002248442906420678
- results.csv:3049 ('sm_89', (4096, 'hotspot'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.00020698072330560535 row=0.0002248442906420678
- results.csv:3067 ('sm_89', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020698070875369012 row=0.0002248442906420678
- results.csv:3073 ('sm_89', (4096, 'hotspot'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.00020698072330560535 row=0.0002248442906420678
- results.csv:3107 ('sm_89', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020692229736596346 row=0.0002291874261572957
- results.csv:3115 ('sm_89', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020692229736596346 row=0.0002291874261572957
- results.csv:3138 ('sm_89', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020692229736596346 row=0.0002291874261572957
- results.csv:3186 ('sm_89', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020692229736596346 row=0.0002291874261572957
- results.csv:3206 ('sm_89', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020692229736596346 row=0.0002291874261572957
- results.csv:3225 ('sm_89', (4096, 'hotspot'), 789, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020710828539449722 row=0.0002271435660077259
- results.csv:3264 ('sm_89', (4096, 'hotspot'), 789, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020710828539449722 row=0.0002271435660077259
- results.csv:3281 ('sm_89', (4096, 'hotspot'), 789, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020710828539449722 row=0.0002271435660077259
- results.csv:3306 ('sm_89', (4096, 'hotspot'), 789, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020710828539449722 row=0.0002271435660077259
- results.csv:3347 ('sm_89', (4096, 'hotspot'), 789, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020710828539449722 row=0.0002271435660077259

## CV_UNSTABLE

- ('sm_89', (32, 'balanced'), 123, 'B', 'torch_grouped_mm') CV 27.1284162%
- ('sm_89', (32, 'balanced'), 123, 'C', 'Persistent') CV 12.4230425%
- ('sm_89', (32, 'balanced'), 123, 'C', 'torch.mm') CV 8.03064172%
- ('sm_89', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') CV 29.7615039%
- ('sm_89', (32, 'balanced'), 456, 'C', 'Tight') CV 11.6595684%
- ('sm_89', (32, 'balanced'), 456, 'C', 'cuda_v2_tight') CV 11.7851622%
- ('sm_89', (32, 'balanced'), 789, 'C', 'Static') CV 8.73155411%
- ('sm_89', (32, 'balanced'), 789, 'C', 'triton_tuned') CV 18.849975%
- ('sm_89', (32, 'concentrated'), 123, 'B', 'cuda_v2_tight') CV 24.4778771%
- ('sm_89', (32, 'concentrated'), 123, 'B', 'torch_grouped_mm') CV 55.5123985%
- ('sm_89', (32, 'concentrated'), 123, 'C', 'Persistent') CV 50.5751612%
- ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.bmm') CV 12.6904108%
- ('sm_89', (32, 'concentrated'), 123, 'C', 'torch.mm') CV 36.8955716%
- ('sm_89', (32, 'concentrated'), 456, 'A', 'triton_matched') CV 48.982997%
- ('sm_89', (32, 'concentrated'), 456, 'B', 'torch_grouped_mm') CV 17.8544551%
- ('sm_89', (32, 'concentrated'), 456, 'C', 'Persistent') CV 6.14376521%
- ('sm_89', (32, 'concentrated'), 456, 'C', 'Tight') CV 39.3576076%
- ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_static') CV 17.5165544%
- ('sm_89', (32, 'concentrated'), 456, 'C', 'cuda_v2_tight') CV 10.7503669%
- ('sm_89', (32, 'concentrated'), 456, 'C', 'triton_matched') CV 6.75615539%
- ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_matched') CV 25.6316243%
- ('sm_89', (32, 'concentrated'), 789, 'A', 'triton_tuned') CV 63.8357634%
- ('sm_89', (32, 'concentrated'), 789, 'B', 'cuda_v2_tight') CV 24.8034434%
- ('sm_89', (32, 'concentrated'), 789, 'C', 'Static') CV 50.5729474%
- ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_static') CV 34.0413525%
- ('sm_89', (32, 'concentrated'), 789, 'C', 'cuda_v2_tight') CV 38.9032343%
- ('sm_89', (32, 'concentrated'), 789, 'C', 'triton_tuned') CV 49.6400714%
- ('sm_89', (32, 'hotspot'), 123, 'B', 'torch_grouped_mm') CV 35.2515596%
- ('sm_89', (32, 'hotspot'), 123, 'C', 'Persistent') CV 15.6093284%
- ('sm_89', (32, 'hotspot'), 123, 'C', 'torch.mm') CV 15.5180922%
- ('sm_89', (32, 'hotspot'), 456, 'B', 'torch_grouped_mm') CV 36.1267673%
- ('sm_89', (32, 'hotspot'), 456, 'C', 'Tight') CV 16.6362043%
- ('sm_89', (32, 'hotspot'), 456, 'C', 'cuda_v2_tight') CV 14.3736185%
- ('sm_89', (32, 'hotspot'), 789, 'C', 'Static') CV 10.5964409%
- ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_static') CV 7.10850235%
- ('sm_89', (32, 'hotspot'), 789, 'C', 'cuda_v2_tight') CV 5.17674143%
- ('sm_89', (32, 'hotspot'), 789, 'C', 'triton_tuned') CV 23.6160377%
- ('sm_89', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') CV 18.1823909%
- ('sm_89', (512, 'balanced'), 123, 'C', 'Persistent') CV 7.95343343%
- ('sm_89', (512, 'balanced'), 123, 'C', 'torch.mm') CV 6.11743692%
- ('sm_89', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') CV 17.2645732%
- ('sm_89', (512, 'balanced'), 456, 'C', 'Tight') CV 7.7853908%
- ('sm_89', (512, 'balanced'), 456, 'C', 'cuda_v2_tight') CV 7.41509473%
- ('sm_89', (512, 'balanced'), 789, 'C', 'Static') CV 7.56221954%
- ('sm_89', (512, 'balanced'), 789, 'C', 'triton_tuned') CV 17.6345672%
- ('sm_89', (512, 'concentrated'), 123, 'B', 'torch_grouped_mm') CV 54.6977406%
- ('sm_89', (512, 'concentrated'), 123, 'C', 'Persistent') CV 27.4926022%
- ('sm_89', (512, 'concentrated'), 123, 'C', 'torch.mm') CV 8.65523223%
- ('sm_89', (512, 'concentrated'), 456, 'A', 'triton_matched') CV 12.1141885%
- ('sm_89', (512, 'concentrated'), 456, 'B', 'torch_grouped_mm') CV 57.4748021%
- ('sm_89', (512, 'concentrated'), 456, 'C', 'Tight') CV 29.3058427%
- ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_static') CV 23.9001454%
- ('sm_89', (512, 'concentrated'), 456, 'C', 'cuda_v2_tight') CV 34.7552978%
- ('sm_89', (512, 'concentrated'), 456, 'C', 'torch.bmm') CV 17.5565301%
- ('sm_89', (512, 'concentrated'), 789, 'A', 'triton_tuned') CV 18.0821367%
- ('sm_89', (512, 'concentrated'), 789, 'C', 'Static') CV 30.7339205%
- ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_static') CV 14.5366499%
- ('sm_89', (512, 'concentrated'), 789, 'C', 'cuda_v2_tight') CV 18.1904263%
- ('sm_89', (512, 'concentrated'), 789, 'C', 'triton_tuned') CV 36.664028%
- ('sm_89', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') CV 18.282661%
- ('sm_89', (512, 'hotspot'), 123, 'C', 'Persistent') CV 10.0754472%
- ('sm_89', (512, 'hotspot'), 123, 'C', 'torch.mm') CV 5.84693661%
- ('sm_89', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') CV 19.3998037%
- ('sm_89', (512, 'hotspot'), 456, 'C', 'Tight') CV 9.23244722%
- ('sm_89', (512, 'hotspot'), 456, 'C', 'cuda_v2_tight') CV 6.51450567%
- ('sm_89', (512, 'hotspot'), 789, 'C', 'Static') CV 9.36169356%
- ('sm_89', (512, 'hotspot'), 789, 'C', 'triton_tuned') CV 17.9714081%
- ('sm_89', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') CV 21.1613517%
- ('sm_89', (4096, 'balanced'), 123, 'C', 'torch.mm') CV 6.85526022%
- ('sm_89', (4096, 'balanced'), 456, 'B', 'torch_grouped_mm') CV 19.4784238%
- ('sm_89', (4096, 'balanced'), 789, 'C', 'triton_tuned') CV 11.1687541%
- ('sm_89', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') CV 9.05401354%
- ('sm_89', (4096, 'hotspot'), 123, 'C', 'torch.mm') CV 6.71230409%
- ('sm_89', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') CV 9.53086753%
- ('sm_89', (4096, 'hotspot'), 789, 'C', 'triton_tuned') CV 9.18578434%

## Round audit

|GPU|Cell|Seed|Regime|Impl|Rounds|CV %|Median ms|Median TFLOPS|
|---|---|---:|---|---|---:|---:|---:|---:|
|sm_89|T32_balanced|123|A|Persistent|5|0.0972|0.5964|1.2377|
|sm_89|T32_balanced|123|A|Static|5|0.0736|0.6585|1.1211|
|sm_89|T32_balanced|123|A|Tight|5|0.7259|0.6584|1.1211|
|sm_89|T32_balanced|123|A|cuda_v2_persistent|5|0.0287|0.6341|1.1641|
|sm_89|T32_balanced|123|A|cuda_v2_static|5|0.0540|0.6699|1.1019|
|sm_89|T32_balanced|123|A|cuda_v2_tight|5|0.0978|0.6712|1.0998|
|sm_89|T32_balanced|123|A|triton_matched|5|0.0380|0.6754|1.0929|
|sm_89|T32_balanced|123|A|triton_tuned|5|0.0281|0.3540|2.0853|
|sm_89|T32_balanced|123|B|Persistent|5|0.0571|0.5988|1.2327|
|sm_89|T32_balanced|123|B|Static|5|0.1470|0.6607|1.1174|
|sm_89|T32_balanced|123|B|Tight|5|0.0578|0.6607|1.1173|
|sm_89|T32_balanced|123|B|cuda_v2_persistent|5|0.0416|0.6363|1.1601|
|sm_89|T32_balanced|123|B|cuda_v2_static|5|0.0181|0.6721|1.0983|
|sm_89|T32_balanced|123|B|cuda_v2_tight|5|0.1174|0.6738|1.0955|
|sm_89|T32_balanced|123|B|torch_grouped_mm|5|27.1284|0.8191|0.9012|
|sm_89|T32_balanced|123|B|triton_matched|5|0.0417|0.6786|1.0879|
|sm_89|T32_balanced|123|B|triton_tuned|5|0.0683|0.3565|2.0706|
|sm_89|T32_balanced|123|C|Persistent|5|12.4230|0.7730|0.9550|
|sm_89|T32_balanced|123|C|Static|5|0.2084|0.8347|0.8843|
|sm_89|T32_balanced|123|C|Tight|5|0.2070|0.8354|0.8836|
|sm_89|T32_balanced|123|C|cuda_v2_persistent|5|0.1503|0.8117|0.9094|
|sm_89|T32_balanced|123|C|cuda_v2_static|5|0.0862|0.8457|0.8729|
|sm_89|T32_balanced|123|C|cuda_v2_tight|5|0.1905|0.8506|0.8678|
|sm_89|T32_balanced|123|C|torch.bmm|5|0.7698|2.2138|0.3335|
|sm_89|T32_balanced|123|C|torch.mm|5|8.0306|1.7436|0.4234|
|sm_89|T32_balanced|123|C|torch_grouped_mm|5|1.3005|1.0410|0.7092|
|sm_89|T32_balanced|123|C|triton_matched|5|0.1479|0.9313|0.7927|
|sm_89|T32_balanced|123|C|triton_tuned|5|0.1400|0.6164|1.1975|
|sm_89|T32_balanced|456|A|Persistent|5|0.0642|0.5501|1.3419|
|sm_89|T32_balanced|456|A|Static|5|0.0440|0.6097|1.2108|
|sm_89|T32_balanced|456|A|Tight|5|0.0363|0.6090|1.2121|
|sm_89|T32_balanced|456|A|cuda_v2_persistent|5|0.0366|0.5937|1.2434|
|sm_89|T32_balanced|456|A|cuda_v2_static|5|0.0609|0.6126|1.2051|
|sm_89|T32_balanced|456|A|cuda_v2_tight|5|0.0727|0.6128|1.2047|
|sm_89|T32_balanced|456|A|triton_matched|5|0.4269|0.6232|1.1845|
|sm_89|T32_balanced|456|A|triton_tuned|5|0.0262|0.3322|2.2220|
|sm_89|T32_balanced|456|B|Persistent|5|0.0658|0.5524|1.3363|
|sm_89|T32_balanced|456|B|Static|5|0.0704|0.6121|1.2060|
|sm_89|T32_balanced|456|B|Tight|5|0.0336|0.6125|1.2052|
|sm_89|T32_balanced|456|B|cuda_v2_persistent|5|0.0397|0.5962|1.2382|
|sm_89|T32_balanced|456|B|cuda_v2_static|5|0.0467|0.6148|1.2007|
|sm_89|T32_balanced|456|B|cuda_v2_tight|5|0.0303|0.6157|1.1990|
|sm_89|T32_balanced|456|B|torch_grouped_mm|5|29.7615|0.7640|0.9663|
|sm_89|T32_balanced|456|B|triton_matched|5|0.0676|0.6258|1.1797|
|sm_89|T32_balanced|456|B|triton_tuned|5|0.0178|0.3346|2.2062|
|sm_89|T32_balanced|456|C|Persistent|5|0.3367|0.7263|1.0164|
|sm_89|T32_balanced|456|C|Static|5|0.1513|0.7870|0.9380|
|sm_89|T32_balanced|456|C|Tight|5|11.6596|0.7912|0.9330|
|sm_89|T32_balanced|456|C|cuda_v2_persistent|5|0.2207|0.7708|0.9576|
|sm_89|T32_balanced|456|C|cuda_v2_static|5|3.0587|0.7888|0.9358|
|sm_89|T32_balanced|456|C|cuda_v2_tight|5|11.7852|0.7906|0.9338|
|sm_89|T32_balanced|456|C|torch.bmm|5|2.4343|2.0755|0.3557|
|sm_89|T32_balanced|456|C|torch.mm|5|0.6285|1.6595|0.4448|
|sm_89|T32_balanced|456|C|torch_grouped_mm|5|0.4952|0.9818|0.7519|
|sm_89|T32_balanced|456|C|triton_matched|5|0.2178|0.8763|0.8424|
|sm_89|T32_balanced|456|C|triton_tuned|5|0.4168|0.5941|1.2425|
|sm_89|T32_balanced|789|A|Persistent|5|0.0234|0.5939|1.2429|
|sm_89|T32_balanced|789|A|Static|5|0.0484|0.6428|1.1483|
|sm_89|T32_balanced|789|A|Tight|5|0.0291|0.6443|1.1458|
|sm_89|T32_balanced|789|A|cuda_v2_persistent|5|0.0691|0.6389|1.1554|
|sm_89|T32_balanced|789|A|cuda_v2_static|5|0.0456|0.6439|1.1465|
|sm_89|T32_balanced|789|A|cuda_v2_tight|5|0.0979|0.6422|1.1494|
|sm_89|T32_balanced|789|A|triton_matched|5|0.0749|0.6506|1.1346|
|sm_89|T32_balanced|789|A|triton_tuned|5|0.4386|0.3539|2.0858|
|sm_89|T32_balanced|789|B|Persistent|5|0.0897|0.5974|1.2357|
|sm_89|T32_balanced|789|B|Static|5|0.0322|0.6451|1.1443|
|sm_89|T32_balanced|789|B|Tight|5|0.0560|0.6471|1.1408|
|sm_89|T32_balanced|789|B|cuda_v2_persistent|5|0.0785|0.6417|1.1504|
|sm_89|T32_balanced|789|B|cuda_v2_static|5|0.1011|0.6452|1.1441|
|sm_89|T32_balanced|789|B|cuda_v2_tight|5|0.1533|0.6443|1.1457|
|sm_89|T32_balanced|789|B|torch_grouped_mm|5|1.4762|0.7961|0.9273|
|sm_89|T32_balanced|789|B|triton_matched|5|0.0503|0.6536|1.1295|
|sm_89|T32_balanced|789|B|triton_tuned|5|0.0310|0.3563|2.0720|
|sm_89|T32_balanced|789|C|Persistent|5|0.2488|0.7700|0.9587|
|sm_89|T32_balanced|789|C|Static|5|8.7316|0.8230|0.8970|
|sm_89|T32_balanced|789|C|Tight|5|0.1389|0.8231|0.8969|
|sm_89|T32_balanced|789|C|cuda_v2_persistent|5|0.4784|0.8190|0.9013|
|sm_89|T32_balanced|789|C|cuda_v2_static|5|3.1558|0.8222|0.8979|
|sm_89|T32_balanced|789|C|cuda_v2_tight|5|3.8401|0.8208|0.8994|
|sm_89|T32_balanced|789|C|torch.bmm|5|0.4176|2.2186|0.3327|
|sm_89|T32_balanced|789|C|torch.mm|5|0.4851|1.7536|0.4210|
|sm_89|T32_balanced|789|C|torch_grouped_mm|5|0.6711|1.0286|0.7177|
|sm_89|T32_balanced|789|C|triton_matched|5|0.2626|0.9054|0.8153|
|sm_89|T32_balanced|789|C|triton_tuned|5|18.8500|0.6157|1.1990|
|sm_89|T32_concentrated|123|A|Persistent|5|0.1843|0.0209|35.3207|
|sm_89|T32_concentrated|123|A|Static|5|0.7193|0.0381|19.3953|
|sm_89|T32_concentrated|123|A|Tight|5|0.1517|0.0211|34.9102|
|sm_89|T32_concentrated|123|A|cuda_v2_persistent|5|0.1420|0.0259|28.4883|
|sm_89|T32_concentrated|123|A|cuda_v2_static|5|0.1089|0.0430|17.1526|
|sm_89|T32_concentrated|123|A|cuda_v2_tight|5|0.0977|0.0255|28.9633|
|sm_89|T32_concentrated|123|A|triton_matched|5|1.2569|0.0419|17.6186|
|sm_89|T32_concentrated|123|A|triton_tuned|5|0.8444|0.0459|16.0962|
|sm_89|T32_concentrated|123|B|Persistent|5|0.1671|0.0229|32.2332|
|sm_89|T32_concentrated|123|B|Static|5|0.9845|0.0401|18.3920|
|sm_89|T32_concentrated|123|B|Tight|5|0.2311|0.0231|31.8945|
|sm_89|T32_concentrated|123|B|cuda_v2_persistent|5|0.1165|0.0279|26.4622|
|sm_89|T32_concentrated|123|B|cuda_v2_static|5|0.1350|0.0450|16.3920|
|sm_89|T32_concentrated|123|B|cuda_v2_tight|5|24.4779|0.0275|26.8565|
|sm_89|T32_concentrated|123|B|torch_grouped_mm|5|55.5124|0.2681|2.7536|
|sm_89|T32_concentrated|123|B|triton_matched|5|1.0455|0.0601|12.2906|
|sm_89|T32_concentrated|123|B|triton_tuned|5|1.2686|0.0641|11.5233|
|sm_89|T32_concentrated|123|C|Persistent|5|50.5752|0.2018|3.6588|
|sm_89|T32_concentrated|123|C|Static|5|4.3232|0.2112|3.4956|
|sm_89|T32_concentrated|123|C|Tight|5|1.1828|0.2041|3.6165|
|sm_89|T32_concentrated|123|C|cuda_v2_persistent|5|0.6759|0.2015|3.6631|
|sm_89|T32_concentrated|123|C|cuda_v2_static|5|1.1182|0.2177|3.3916|
|sm_89|T32_concentrated|123|C|cuda_v2_tight|5|0.8120|0.2038|3.6230|
|sm_89|T32_concentrated|123|C|torch.bmm|5|12.6904|0.5609|1.3160|
|sm_89|T32_concentrated|123|C|torch.mm|5|36.8956|0.4827|1.5292|
|sm_89|T32_concentrated|123|C|torch_grouped_mm|5|1.2284|0.5019|1.4707|
|sm_89|T32_concentrated|123|C|triton_matched|5|0.6459|0.2913|2.5343|
|sm_89|T32_concentrated|123|C|triton_tuned|5|0.6706|0.2963|2.4912|
|sm_89|T32_concentrated|456|A|Persistent|5|0.0724|0.0208|35.4292|
|sm_89|T32_concentrated|456|A|Static|5|0.5100|0.0379|19.4576|
|sm_89|T32_concentrated|456|A|Tight|5|0.1198|0.0207|35.6614|
|sm_89|T32_concentrated|456|A|cuda_v2_persistent|5|0.0337|0.0260|28.4209|
|sm_89|T32_concentrated|456|A|cuda_v2_static|5|0.0403|0.0430|17.1589|
|sm_89|T32_concentrated|456|A|cuda_v2_tight|5|0.0404|0.0256|28.8560|
|sm_89|T32_concentrated|456|A|triton_matched|5|48.9830|0.0457|16.1705|
|sm_89|T32_concentrated|456|A|triton_tuned|5|2.4927|0.0487|15.1596|
|sm_89|T32_concentrated|456|B|Persistent|5|0.6043|0.0229|32.2837|
|sm_89|T32_concentrated|456|B|Static|5|0.3923|0.0402|18.3742|
|sm_89|T32_concentrated|456|B|Tight|5|0.0462|0.0227|32.5241|
|sm_89|T32_concentrated|456|B|cuda_v2_persistent|5|0.0353|0.0280|26.3630|
|sm_89|T32_concentrated|456|B|cuda_v2_static|5|0.0478|0.0450|16.3933|
|sm_89|T32_concentrated|456|B|cuda_v2_tight|5|0.0218|0.0276|26.7717|
|sm_89|T32_concentrated|456|B|torch_grouped_mm|5|17.8545|0.2820|2.6178|
|sm_89|T32_concentrated|456|B|triton_matched|5|2.1282|0.0625|11.8155|
|sm_89|T32_concentrated|456|B|triton_tuned|5|2.8834|0.0673|10.9747|
|sm_89|T32_concentrated|456|C|Persistent|5|6.1438|0.2082|3.5448|
|sm_89|T32_concentrated|456|C|Static|5|3.9368|0.2125|3.4740|
|sm_89|T32_concentrated|456|C|Tight|5|39.3576|0.2112|3.4959|
|sm_89|T32_concentrated|456|C|cuda_v2_persistent|5|3.2325|0.2088|3.5348|
|sm_89|T32_concentrated|456|C|cuda_v2_static|5|17.5166|0.2205|3.3471|
|sm_89|T32_concentrated|456|C|cuda_v2_tight|5|10.7504|0.2093|3.5264|
|sm_89|T32_concentrated|456|C|torch.bmm|5|1.5755|0.5791|1.2748|
|sm_89|T32_concentrated|456|C|torch.mm|5|1.4263|0.4932|1.4968|
|sm_89|T32_concentrated|456|C|torch_grouped_mm|5|1.7546|0.5113|1.4438|
|sm_89|T32_concentrated|456|C|triton_matched|5|6.7562|0.2972|2.4836|
|sm_89|T32_concentrated|456|C|triton_tuned|5|1.3513|0.3075|2.4008|
|sm_89|T32_concentrated|789|A|Persistent|5|0.0336|0.0213|34.7085|
|sm_89|T32_concentrated|789|A|Static|5|0.2401|0.0381|19.3855|
|sm_89|T32_concentrated|789|A|Tight|5|0.1057|0.0212|34.8133|
|sm_89|T32_concentrated|789|A|cuda_v2_persistent|5|0.0410|0.0260|28.4041|
|sm_89|T32_concentrated|789|A|cuda_v2_static|5|0.0335|0.0431|17.1391|
|sm_89|T32_concentrated|789|A|cuda_v2_tight|5|0.0251|0.0256|28.8589|
|sm_89|T32_concentrated|789|A|triton_matched|5|25.6316|0.0419|17.6317|
|sm_89|T32_concentrated|789|A|triton_tuned|5|63.8358|0.0456|16.1841|
|sm_89|T32_concentrated|789|B|Persistent|5|0.0148|0.0233|31.7331|
|sm_89|T32_concentrated|789|B|Static|5|0.4011|0.0399|18.4845|
|sm_89|T32_concentrated|789|B|Tight|5|0.0458|0.0232|31.7820|
|sm_89|T32_concentrated|789|B|cuda_v2_persistent|5|0.0420|0.0280|26.3582|
|sm_89|T32_concentrated|789|B|cuda_v2_static|5|0.0566|0.0451|16.3802|
|sm_89|T32_concentrated|789|B|cuda_v2_tight|5|24.8034|0.0276|26.7717|
|sm_89|T32_concentrated|789|B|torch_grouped_mm|5|1.7506|0.2661|2.7742|
|sm_89|T32_concentrated|789|B|triton_matched|5|1.4356|0.0601|12.2906|
|sm_89|T32_concentrated|789|B|triton_tuned|5|0.7534|0.0643|11.4876|
|sm_89|T32_concentrated|789|C|Persistent|5|2.0140|0.2021|3.6531|
|sm_89|T32_concentrated|789|C|Static|5|50.5729|0.2128|3.4682|
|sm_89|T32_concentrated|789|C|Tight|5|0.8994|0.2030|3.6362|
|sm_89|T32_concentrated|789|C|cuda_v2_persistent|5|3.9572|0.2073|3.5612|
|sm_89|T32_concentrated|789|C|cuda_v2_static|5|34.0414|0.2149|3.4348|
|sm_89|T32_concentrated|789|C|cuda_v2_tight|5|38.9032|0.2015|3.6633|
|sm_89|T32_concentrated|789|C|torch.bmm|5|1.3188|0.5566|1.3263|
|sm_89|T32_concentrated|789|C|torch.mm|5|1.2861|0.4769|1.5480|
|sm_89|T32_concentrated|789|C|torch_grouped_mm|5|0.7055|0.5006|1.4747|
|sm_89|T32_concentrated|789|C|triton_matched|5|0.9313|0.2905|2.5412|
|sm_89|T32_concentrated|789|C|triton_tuned|5|49.6401|0.2999|2.4615|
|sm_89|T32_hotspot|123|A|Persistent|5|0.1029|0.4027|1.8331|
|sm_89|T32_hotspot|123|A|Static|5|0.0426|0.4135|1.7853|
|sm_89|T32_hotspot|123|A|Tight|5|0.0679|0.4120|1.7918|
|sm_89|T32_hotspot|123|A|cuda_v2_persistent|5|0.0559|0.4142|1.7824|
|sm_89|T32_hotspot|123|A|cuda_v2_static|5|0.0991|0.4148|1.7796|
|sm_89|T32_hotspot|123|A|cuda_v2_tight|5|0.0559|0.4148|1.7796|
|sm_89|T32_hotspot|123|A|triton_matched|5|0.1002|0.4300|1.7167|
|sm_89|T32_hotspot|123|A|triton_tuned|5|0.0388|0.2312|3.1933|
|sm_89|T32_hotspot|123|B|Persistent|5|0.0799|0.4053|1.8212|
|sm_89|T32_hotspot|123|B|Static|5|0.1229|0.4160|1.7745|
|sm_89|T32_hotspot|123|B|Tight|5|0.1140|0.4143|1.7816|
|sm_89|T32_hotspot|123|B|cuda_v2_persistent|5|0.0279|0.4162|1.7735|
|sm_89|T32_hotspot|123|B|cuda_v2_static|5|0.0862|0.4170|1.7701|
|sm_89|T32_hotspot|123|B|cuda_v2_tight|5|0.1128|0.4177|1.7673|
|sm_89|T32_hotspot|123|B|torch_grouped_mm|5|35.2516|0.5840|1.2641|
|sm_89|T32_hotspot|123|B|triton_matched|5|0.0994|0.4327|1.7060|
|sm_89|T32_hotspot|123|B|triton_tuned|5|0.0812|0.2336|3.1606|
|sm_89|T32_hotspot|123|C|Persistent|5|15.6093|0.5787|1.2756|
|sm_89|T32_hotspot|123|C|Static|5|0.2570|0.5883|1.2549|
|sm_89|T32_hotspot|123|C|Tight|5|0.3081|0.5878|1.2559|
|sm_89|T32_hotspot|123|C|cuda_v2_persistent|5|0.2553|0.5885|1.2543|
|sm_89|T32_hotspot|123|C|cuda_v2_static|5|0.4477|0.5880|1.2553|
|sm_89|T32_hotspot|123|C|cuda_v2_tight|5|0.0689|0.5905|1.2502|
|sm_89|T32_hotspot|123|C|torch.bmm|5|0.7519|1.5296|0.4826|
|sm_89|T32_hotspot|123|C|torch.mm|5|15.5181|1.2379|0.5963|
|sm_89|T32_hotspot|123|C|torch_grouped_mm|5|1.4762|0.8234|0.8965|
|sm_89|T32_hotspot|123|C|triton_matched|5|0.2619|0.6834|1.0801|
|sm_89|T32_hotspot|123|C|triton_tuned|5|0.5218|0.4905|1.5049|
|sm_89|T32_hotspot|456|A|Persistent|5|0.0745|0.4169|1.7709|
|sm_89|T32_hotspot|456|A|Static|5|0.0638|0.4433|1.6651|
|sm_89|T32_hotspot|456|A|Tight|5|0.0495|0.4420|1.6701|
|sm_89|T32_hotspot|456|A|cuda_v2_persistent|5|0.0426|0.4372|1.6884|
|sm_89|T32_hotspot|456|A|cuda_v2_static|5|0.0618|0.4471|1.6509|
|sm_89|T32_hotspot|456|A|cuda_v2_tight|5|0.0622|0.4460|1.6550|
|sm_89|T32_hotspot|456|A|triton_matched|5|0.1355|0.4559|1.6191|
|sm_89|T32_hotspot|456|A|triton_tuned|5|0.0414|0.2424|3.0456|
|sm_89|T32_hotspot|456|B|Persistent|5|0.0743|0.4190|1.7620|
|sm_89|T32_hotspot|456|B|Static|5|0.0676|0.4457|1.6564|
|sm_89|T32_hotspot|456|B|Tight|5|0.0322|0.4444|1.6613|
|sm_89|T32_hotspot|456|B|cuda_v2_persistent|5|0.0465|0.4395|1.6796|
|sm_89|T32_hotspot|456|B|cuda_v2_static|5|0.0218|0.4501|1.6401|
|sm_89|T32_hotspot|456|B|cuda_v2_tight|5|0.0457|0.4487|1.6453|
|sm_89|T32_hotspot|456|B|torch_grouped_mm|5|36.1268|0.6068|1.2166|
|sm_89|T32_hotspot|456|B|triton_matched|5|0.0620|0.4582|1.6109|
|sm_89|T32_hotspot|456|B|triton_tuned|5|0.0259|0.2447|3.0170|
|sm_89|T32_hotspot|456|C|Persistent|5|0.8804|0.5954|1.2398|
|sm_89|T32_hotspot|456|C|Static|5|0.6234|0.6209|1.1889|
|sm_89|T32_hotspot|456|C|Tight|5|16.6362|0.6297|1.1722|
|sm_89|T32_hotspot|456|C|cuda_v2_persistent|5|0.2961|0.6153|1.1998|
|sm_89|T32_hotspot|456|C|cuda_v2_static|5|2.7634|0.6305|1.1708|
|sm_89|T32_hotspot|456|C|cuda_v2_tight|5|14.3736|0.6238|1.1835|
|sm_89|T32_hotspot|456|C|torch.bmm|5|1.3450|1.6001|0.4613|
|sm_89|T32_hotspot|456|C|torch.mm|5|1.0658|1.3153|0.5613|
|sm_89|T32_hotspot|456|C|torch_grouped_mm|5|3.5929|0.8396|0.8792|
|sm_89|T32_hotspot|456|C|triton_matched|5|0.9089|0.7162|1.0307|
|sm_89|T32_hotspot|456|C|triton_tuned|5|0.6765|0.5045|1.4633|
|sm_89|T32_hotspot|789|A|Persistent|5|0.0544|0.4155|1.7765|
|sm_89|T32_hotspot|789|A|Static|5|0.0884|0.4353|1.6958|
|sm_89|T32_hotspot|789|A|Tight|5|0.0566|0.4370|1.6892|
|sm_89|T32_hotspot|789|A|cuda_v2_persistent|5|0.0456|0.4318|1.7097|
|sm_89|T32_hotspot|789|A|cuda_v2_static|5|0.0534|0.4379|1.6858|
|sm_89|T32_hotspot|789|A|cuda_v2_tight|5|0.0740|0.4377|1.6865|
|sm_89|T32_hotspot|789|A|triton_matched|5|0.2012|0.4518|1.6337|
|sm_89|T32_hotspot|789|A|triton_tuned|5|0.5187|0.2416|3.0551|
|sm_89|T32_hotspot|789|B|Persistent|5|0.0793|0.4174|1.7684|
|sm_89|T32_hotspot|789|B|Static|5|0.0535|0.4376|1.6869|
|sm_89|T32_hotspot|789|B|Tight|5|0.0827|0.4401|1.6774|
|sm_89|T32_hotspot|789|B|cuda_v2_persistent|5|0.0360|0.4338|1.7017|
|sm_89|T32_hotspot|789|B|cuda_v2_static|5|0.0314|0.4403|1.6765|
|sm_89|T32_hotspot|789|B|cuda_v2_tight|5|0.1441|0.4395|1.6798|
|sm_89|T32_hotspot|789|B|torch_grouped_mm|5|1.0165|0.6014|1.2275|
|sm_89|T32_hotspot|789|B|triton_matched|5|0.1127|0.4535|1.6277|
|sm_89|T32_hotspot|789|B|triton_tuned|5|0.0453|0.2438|3.0280|
|sm_89|T32_hotspot|789|C|Persistent|5|0.6425|0.5920|1.2469|
|sm_89|T32_hotspot|789|C|Static|5|10.5964|0.6143|1.2017|
|sm_89|T32_hotspot|789|C|Tight|5|0.6728|0.6126|1.2051|
|sm_89|T32_hotspot|789|C|cuda_v2_persistent|5|0.7585|0.6143|1.2018|
|sm_89|T32_hotspot|789|C|cuda_v2_static|5|7.1085|0.6165|1.1975|
|sm_89|T32_hotspot|789|C|cuda_v2_tight|5|5.1767|0.6145|1.2013|
|sm_89|T32_hotspot|789|C|torch.bmm|5|0.3399|1.5937|0.4632|
|sm_89|T32_hotspot|789|C|torch.mm|5|0.9924|1.2794|0.5770|
|sm_89|T32_hotspot|789|C|torch_grouped_mm|5|1.7066|0.8267|0.8929|
|sm_89|T32_hotspot|789|C|triton_matched|5|0.3414|0.7097|1.0401|
|sm_89|T32_hotspot|789|C|triton_tuned|5|23.6160|0.5121|1.4415|
|sm_89|T512_balanced|123|A|Persistent|5|0.0789|0.7056|16.7395|
|sm_89|T512_balanced|123|A|Static|5|0.0720|0.7824|15.0953|
|sm_89|T512_balanced|123|A|Tight|5|0.0440|0.7823|15.0973|
|sm_89|T512_balanced|123|A|cuda_v2_persistent|5|0.0339|0.7362|16.0444|
|sm_89|T512_balanced|123|A|cuda_v2_static|5|0.0693|0.7805|15.1330|
|sm_89|T512_balanced|123|A|cuda_v2_tight|5|0.0948|0.7812|15.1201|
|sm_89|T512_balanced|123|A|triton_matched|5|0.1169|0.7730|15.2793|
|sm_89|T512_balanced|123|A|triton_tuned|5|0.0517|0.4051|29.1531|
|sm_89|T512_balanced|123|B|Persistent|5|0.0706|0.7093|16.6513|
|sm_89|T512_balanced|123|B|Static|5|0.0673|0.7853|15.0402|
|sm_89|T512_balanced|123|B|Tight|5|0.0686|0.7852|15.0422|
|sm_89|T512_balanced|123|B|cuda_v2_persistent|5|0.0395|0.7383|15.9988|
|sm_89|T512_balanced|123|B|cuda_v2_static|5|0.0842|0.7825|15.0933|
|sm_89|T512_balanced|123|B|cuda_v2_tight|5|0.1328|0.7843|15.0598|
|sm_89|T512_balanced|123|B|torch_grouped_mm|5|18.1824|1.0812|10.9237|
|sm_89|T512_balanced|123|B|triton_matched|5|0.1735|0.7758|15.2238|
|sm_89|T512_balanced|123|B|triton_tuned|5|0.0533|0.4076|28.9786|
|sm_89|T512_balanced|123|C|Persistent|5|7.9534|0.9060|13.0368|
|sm_89|T512_balanced|123|C|Static|5|0.2605|0.9795|12.0585|
|sm_89|T512_balanced|123|C|Tight|5|0.2144|0.9805|12.0461|
|sm_89|T512_balanced|123|C|cuda_v2_persistent|5|0.4490|0.9331|12.6577|
|sm_89|T512_balanced|123|C|cuda_v2_static|5|0.1571|0.9782|12.0750|
|sm_89|T512_balanced|123|C|cuda_v2_tight|5|0.3662|0.9787|12.0685|
|sm_89|T512_balanced|123|C|torch.bmm|5|1.7639|2.0561|5.7444|
|sm_89|T512_balanced|123|C|torch.mm|5|6.1174|2.1264|5.5545|
|sm_89|T512_balanced|123|C|torch_grouped_mm|5|0.5537|1.2899|9.1563|
|sm_89|T512_balanced|123|C|triton_matched|5|0.3032|1.0579|11.1642|
|sm_89|T512_balanced|123|C|triton_tuned|5|0.3981|0.6926|17.0526|
|sm_89|T512_balanced|456|A|Persistent|5|0.0720|0.7044|16.7673|
|sm_89|T512_balanced|456|A|Static|5|0.6462|0.7695|15.3494|
|sm_89|T512_balanced|456|A|Tight|5|0.0463|0.7678|15.3832|
|sm_89|T512_balanced|456|A|cuda_v2_persistent|5|0.0993|0.7322|16.1308|
|sm_89|T512_balanced|456|A|cuda_v2_static|5|0.0806|0.7737|15.2661|
|sm_89|T512_balanced|456|A|cuda_v2_tight|5|0.0593|0.7689|15.3617|
|sm_89|T512_balanced|456|A|triton_matched|5|0.3351|0.7673|15.3935|
|sm_89|T512_balanced|456|A|triton_tuned|5|0.0279|0.4054|29.1358|
|sm_89|T512_balanced|456|B|Persistent|5|0.0821|0.7059|16.7326|
|sm_89|T512_balanced|456|B|Static|5|0.0793|0.7718|15.3036|
|sm_89|T512_balanced|456|B|Tight|5|0.0910|0.7709|15.3219|
|sm_89|T512_balanced|456|B|cuda_v2_persistent|5|0.0618|0.7349|16.0724|
|sm_89|T512_balanced|456|B|cuda_v2_static|5|0.0782|0.7753|15.2339|
|sm_89|T512_balanced|456|B|cuda_v2_tight|5|0.0649|0.7714|15.3107|
|sm_89|T512_balanced|456|B|torch_grouped_mm|5|17.2646|1.0781|10.9559|
|sm_89|T512_balanced|456|B|triton_matched|5|0.1491|0.7684|15.3709|
|sm_89|T512_balanced|456|B|triton_tuned|5|0.0638|0.4082|28.9337|
|sm_89|T512_balanced|456|C|Persistent|5|0.1800|0.9009|13.1099|
|sm_89|T512_balanced|456|C|Static|5|0.1833|0.9653|12.2353|
|sm_89|T512_balanced|456|C|Tight|5|7.7854|0.9709|12.1658|
|sm_89|T512_balanced|456|C|cuda_v2_persistent|5|0.2062|0.9304|12.6943|
|sm_89|T512_balanced|456|C|cuda_v2_static|5|1.3860|0.9665|12.2208|
|sm_89|T512_balanced|456|C|cuda_v2_tight|5|7.4151|0.9606|12.2950|
|sm_89|T512_balanced|456|C|torch.bmm|5|0.4614|2.0376|5.7965|
|sm_89|T512_balanced|456|C|torch.mm|5|0.2772|2.1322|5.5393|
|sm_89|T512_balanced|456|C|torch_grouped_mm|5|0.2276|1.2911|9.1484|
|sm_89|T512_balanced|456|C|triton_matched|5|0.1411|1.0457|11.2950|
|sm_89|T512_balanced|456|C|triton_tuned|5|0.1772|0.6915|17.0794|
|sm_89|T512_balanced|789|A|Persistent|5|0.0638|0.7114|16.6021|
|sm_89|T512_balanced|789|A|Static|5|0.0397|0.7810|15.1230|
|sm_89|T512_balanced|789|A|Tight|5|0.0447|0.7827|15.0904|
|sm_89|T512_balanced|789|A|cuda_v2_persistent|5|0.0566|0.7362|16.0444|
|sm_89|T512_balanced|789|A|cuda_v2_static|5|0.1030|0.7857|15.0324|
|sm_89|T512_balanced|789|A|cuda_v2_tight|5|0.0342|0.7884|14.9806|
|sm_89|T512_balanced|789|A|triton_matched|5|0.0586|0.7902|14.9476|
|sm_89|T512_balanced|789|A|triton_tuned|5|0.4511|0.4044|29.2095|
|sm_89|T512_balanced|789|B|Persistent|5|0.0829|0.7135|16.5545|
|sm_89|T512_balanced|789|B|Static|5|0.0470|0.7839|15.0667|
|sm_89|T512_balanced|789|B|Tight|5|0.0334|0.7852|15.0432|
|sm_89|T512_balanced|789|B|cuda_v2_persistent|5|0.0488|0.7390|15.9822|
|sm_89|T512_balanced|789|B|cuda_v2_static|5|0.0421|0.7884|14.9806|
|sm_89|T512_balanced|789|B|cuda_v2_tight|5|0.1383|0.7918|14.9167|
|sm_89|T512_balanced|789|B|torch_grouped_mm|5|0.9621|1.0575|11.1691|
|sm_89|T512_balanced|789|B|triton_matched|5|0.1197|0.7928|14.8974|
|sm_89|T512_balanced|789|B|triton_tuned|5|0.0168|0.4069|29.0236|
|sm_89|T512_balanced|789|C|Persistent|5|0.5690|0.9076|13.0139|
|sm_89|T512_balanced|789|C|Static|5|7.5622|0.9848|11.9938|
|sm_89|T512_balanced|789|C|Tight|5|0.0946|0.9811|12.0382|
|sm_89|T512_balanced|789|C|cuda_v2_persistent|5|0.2954|0.9339|12.6473|
|sm_89|T512_balanced|789|C|cuda_v2_static|5|2.7654|0.9876|11.9599|
|sm_89|T512_balanced|789|C|cuda_v2_tight|5|1.8511|0.9876|11.9596|
|sm_89|T512_balanced|789|C|torch.bmm|5|0.3001|2.0382|5.7950|
|sm_89|T512_balanced|789|C|torch.mm|5|0.5329|2.1422|5.5136|
|sm_89|T512_balanced|789|C|torch_grouped_mm|5|0.6233|1.2878|9.1717|
|sm_89|T512_balanced|789|C|triton_matched|5|0.2079|1.0652|11.0878|
|sm_89|T512_balanced|789|C|triton_tuned|5|17.6346|0.6925|17.0563|
|sm_89|T512_concentrated|123|A|Persistent|5|0.0862|0.1802|65.5360|
|sm_89|T512_concentrated|123|A|Static|5|0.1457|0.1692|69.8175|
|sm_89|T512_concentrated|123|A|Tight|5|0.1384|0.1694|69.7360|
|sm_89|T512_concentrated|123|A|cuda_v2_persistent|5|0.1184|0.1392|84.8413|
|sm_89|T512_concentrated|123|A|cuda_v2_static|5|0.0668|0.1233|95.8029|
|sm_89|T512_concentrated|123|A|cuda_v2_tight|5|0.1321|0.1241|95.1814|
|sm_89|T512_concentrated|123|A|triton_matched|5|0.1527|0.1013|116.5911|
|sm_89|T512_concentrated|123|A|triton_tuned|5|0.0680|0.0982|120.3330|
|sm_89|T512_concentrated|123|B|Persistent|5|0.0820|0.1826|64.6938|
|sm_89|T512_concentrated|123|B|Static|5|0.1250|0.1719|68.7258|
|sm_89|T512_concentrated|123|B|Tight|5|0.0935|0.1717|68.7786|
|sm_89|T512_concentrated|123|B|cuda_v2_persistent|5|0.2371|0.1416|83.3847|
|sm_89|T512_concentrated|123|B|cuda_v2_static|5|0.1934|0.1258|93.8661|
|sm_89|T512_concentrated|123|B|cuda_v2_tight|5|0.1964|0.1264|93.4792|
|sm_89|T512_concentrated|123|B|torch_grouped_mm|5|54.6977|0.2458|48.0517|
|sm_89|T512_concentrated|123|B|triton_matched|5|0.1839|0.1034|114.2013|
|sm_89|T512_concentrated|123|B|triton_tuned|5|0.1011|0.1007|117.2876|
|sm_89|T512_concentrated|123|C|Persistent|5|27.4926|0.3638|32.4652|
|sm_89|T512_concentrated|123|C|Static|5|0.6685|0.3490|33.8417|
|sm_89|T512_concentrated|123|C|Tight|5|0.5254|0.3495|33.7953|
|sm_89|T512_concentrated|123|C|cuda_v2_persistent|5|0.7532|0.3147|37.5352|
|sm_89|T512_concentrated|123|C|cuda_v2_static|5|0.7730|0.3066|38.5195|
|sm_89|T512_concentrated|123|C|cuda_v2_tight|5|0.4342|0.3050|38.7243|
|sm_89|T512_concentrated|123|C|torch.bmm|5|4.7259|0.5738|20.5859|
|sm_89|T512_concentrated|123|C|torch.mm|5|8.6552|0.4615|25.5956|
|sm_89|T512_concentrated|123|C|torch_grouped_mm|5|1.4515|0.4739|24.9232|
|sm_89|T512_concentrated|123|C|triton_matched|5|0.5070|0.3636|32.4808|
|sm_89|T512_concentrated|123|C|triton_tuned|5|0.3923|0.3672|32.1611|
|sm_89|T512_concentrated|456|A|Persistent|5|0.1090|0.1846|63.9941|
|sm_89|T512_concentrated|456|A|Static|5|0.1937|0.1719|68.7001|
|sm_89|T512_concentrated|456|A|Tight|5|0.0970|0.1721|68.6373|
|sm_89|T512_concentrated|456|A|cuda_v2_persistent|5|0.1658|0.1388|85.0699|
|sm_89|T512_concentrated|456|A|cuda_v2_static|5|0.1024|0.1302|90.7250|
|sm_89|T512_concentrated|456|A|cuda_v2_tight|5|0.2169|0.1308|90.3173|
|sm_89|T512_concentrated|456|A|triton_matched|5|12.1142|0.1013|116.5394|
|sm_89|T512_concentrated|456|A|triton_tuned|5|0.0932|0.0979|120.6758|
|sm_89|T512_concentrated|456|B|Persistent|5|0.1374|0.1868|63.2176|
|sm_89|T512_concentrated|456|B|Static|5|0.1263|0.1743|67.7752|
|sm_89|T512_concentrated|456|B|Tight|5|0.0771|0.1745|67.6985|
|sm_89|T512_concentrated|456|B|cuda_v2_persistent|5|0.1616|0.1412|83.6250|
|sm_89|T512_concentrated|456|B|cuda_v2_static|5|0.1215|0.1326|89.0942|
|sm_89|T512_concentrated|456|B|cuda_v2_tight|5|0.0878|0.1332|88.6542|
|sm_89|T512_concentrated|456|B|torch_grouped_mm|5|57.4748|0.2474|47.7486|
|sm_89|T512_concentrated|456|B|triton_matched|5|0.2028|0.1036|114.0284|
|sm_89|T512_concentrated|456|B|triton_tuned|5|0.0687|0.1004|117.6544|
|sm_89|T512_concentrated|456|C|Persistent|5|0.6554|0.3607|32.7440|
|sm_89|T512_concentrated|456|C|Static|5|0.6972|0.3500|33.7492|
|sm_89|T512_concentrated|456|C|Tight|5|29.3058|0.3648|32.3801|
|sm_89|T512_concentrated|456|C|cuda_v2_persistent|5|0.3904|0.3166|37.3044|
|sm_89|T512_concentrated|456|C|cuda_v2_static|5|23.9001|0.3091|38.2125|
|sm_89|T512_concentrated|456|C|cuda_v2_tight|5|34.7553|0.3067|38.5095|
|sm_89|T512_concentrated|456|C|torch.bmm|5|17.5565|0.5691|20.7538|
|sm_89|T512_concentrated|456|C|torch.mm|5|0.8143|0.4518|26.1448|
|sm_89|T512_concentrated|456|C|torch_grouped_mm|5|0.7018|0.4680|25.2401|
|sm_89|T512_concentrated|456|C|triton_matched|5|0.5709|0.3629|32.5461|
|sm_89|T512_concentrated|456|C|triton_tuned|5|1.7809|0.3666|32.2187|
|sm_89|T512_concentrated|789|A|Persistent|5|0.0892|0.1853|63.7301|
|sm_89|T512_concentrated|789|A|Static|5|0.1302|0.1692|69.7884|
|sm_89|T512_concentrated|789|A|Tight|5|0.0986|0.1694|69.7282|
|sm_89|T512_concentrated|789|A|cuda_v2_persistent|5|0.0657|0.1393|84.7994|
|sm_89|T512_concentrated|789|A|cuda_v2_static|5|0.1897|0.1261|93.6282|
|sm_89|T512_concentrated|789|A|cuda_v2_tight|5|0.1969|0.1244|94.9747|
|sm_89|T512_concentrated|789|A|triton_matched|5|0.2518|0.0998|118.3962|
|sm_89|T512_concentrated|789|A|triton_tuned|5|18.0821|0.0992|119.0155|
|sm_89|T512_concentrated|789|B|Persistent|5|0.0411|0.1876|62.9443|
|sm_89|T512_concentrated|789|B|Static|5|0.1309|0.1716|68.8147|
|sm_89|T512_concentrated|789|B|Tight|5|0.1490|0.1720|68.6667|
|sm_89|T512_concentrated|789|B|cuda_v2_persistent|5|0.1109|0.1418|83.2893|
|sm_89|T512_concentrated|789|B|cuda_v2_static|5|0.4302|0.1286|91.8421|
|sm_89|T512_concentrated|789|B|cuda_v2_tight|5|0.1138|0.1265|93.3552|
|sm_89|T512_concentrated|789|B|torch_grouped_mm|5|0.9956|0.2448|48.2482|
|sm_89|T512_concentrated|789|B|triton_matched|5|0.0449|0.1022|115.5497|
|sm_89|T512_concentrated|789|B|triton_tuned|5|0.0694|0.1016|116.2735|
|sm_89|T512_concentrated|789|C|Persistent|5|1.1319|0.3611|32.7085|
|sm_89|T512_concentrated|789|C|Static|5|30.7339|0.3505|33.6995|
|sm_89|T512_concentrated|789|C|Tight|5|0.5709|0.3509|33.6577|
|sm_89|T512_concentrated|789|C|cuda_v2_persistent|5|1.8286|0.3192|36.9973|
|sm_89|T512_concentrated|789|C|cuda_v2_static|5|14.5366|0.3062|38.5771|
|sm_89|T512_concentrated|789|C|cuda_v2_tight|5|18.1904|0.3043|38.8141|
|sm_89|T512_concentrated|789|C|torch.bmm|5|1.2301|0.5737|20.5860|
|sm_89|T512_concentrated|789|C|torch.mm|5|1.1749|0.4518|26.1420|
|sm_89|T512_concentrated|789|C|torch_grouped_mm|5|0.6339|0.4668|25.3022|
|sm_89|T512_concentrated|789|C|triton_matched|5|3.9348|0.3637|32.4746|
|sm_89|T512_concentrated|789|C|triton_tuned|5|36.6640|0.3690|32.0125|
|sm_89|T512_hotspot|123|A|Persistent|5|0.0558|0.6784|17.4115|
|sm_89|T512_hotspot|123|A|Static|5|0.1040|0.7512|15.7240|
|sm_89|T512_hotspot|123|A|Tight|5|0.0467|0.7490|15.7702|
|sm_89|T512_hotspot|123|A|cuda_v2_persistent|5|0.0596|0.7292|16.1976|
|sm_89|T512_hotspot|123|A|cuda_v2_static|5|0.0747|0.7581|15.5806|
|sm_89|T512_hotspot|123|A|cuda_v2_tight|5|0.0962|0.7596|15.5491|
|sm_89|T512_hotspot|123|A|triton_matched|5|0.1009|0.7804|15.1349|
|sm_89|T512_hotspot|123|A|triton_tuned|5|0.0222|0.4073|29.0000|
|sm_89|T512_hotspot|123|B|Persistent|5|0.0854|0.6814|17.3325|
|sm_89|T512_hotspot|123|B|Static|5|0.1134|0.7532|15.6823|
|sm_89|T512_hotspot|123|B|Tight|5|0.0775|0.7523|15.7005|
|sm_89|T512_hotspot|123|B|cuda_v2_persistent|5|0.0481|0.7322|16.1319|
|sm_89|T512_hotspot|123|B|cuda_v2_static|5|0.7641|0.7611|15.5177|
|sm_89|T512_hotspot|123|B|cuda_v2_tight|5|0.1176|0.7630|15.4803|
|sm_89|T512_hotspot|123|B|torch_grouped_mm|5|18.2827|0.9661|12.2251|
|sm_89|T512_hotspot|123|B|triton_matched|5|0.0701|0.7827|15.0894|
|sm_89|T512_hotspot|123|B|triton_tuned|5|0.0474|0.4100|28.8096|
|sm_89|T512_hotspot|123|C|Persistent|5|10.0754|0.8790|13.4377|
|sm_89|T512_hotspot|123|C|Static|5|0.0801|0.9427|12.5294|
|sm_89|T512_hotspot|123|C|Tight|5|0.3332|0.9453|12.4943|
|sm_89|T512_hotspot|123|C|cuda_v2_persistent|5|0.3299|0.9189|12.8530|
|sm_89|T512_hotspot|123|C|cuda_v2_static|5|0.1589|0.9573|12.3380|
|sm_89|T512_hotspot|123|C|cuda_v2_tight|5|0.0568|0.9572|12.3392|
|sm_89|T512_hotspot|123|C|torch.bmm|5|0.4956|2.0360|5.8011|
|sm_89|T512_hotspot|123|C|torch.mm|5|5.8469|2.0147|5.8624|
|sm_89|T512_hotspot|123|C|torch_grouped_mm|5|2.2664|1.1901|9.9245|
|sm_89|T512_hotspot|123|C|triton_matched|5|0.2280|1.0606|11.1367|
|sm_89|T512_hotspot|123|C|triton_tuned|5|0.4121|0.6931|17.0414|
|sm_89|T512_hotspot|456|A|Persistent|5|0.0710|0.6873|17.1849|
|sm_89|T512_hotspot|456|A|Static|5|0.0424|0.7504|15.7401|
|sm_89|T512_hotspot|456|A|Tight|5|0.0693|0.7556|15.6313|
|sm_89|T512_hotspot|456|A|cuda_v2_persistent|5|0.0351|0.7343|16.0858|
|sm_89|T512_hotspot|456|A|cuda_v2_static|5|0.0736|0.7744|15.2520|
|sm_89|T512_hotspot|456|A|cuda_v2_tight|5|0.0711|0.7777|15.1877|
|sm_89|T512_hotspot|456|A|triton_matched|5|0.2686|0.7929|14.8955|
|sm_89|T512_hotspot|456|A|triton_tuned|5|0.0445|0.4113|28.7176|
|sm_89|T512_hotspot|456|B|Persistent|5|0.1041|0.6899|17.1193|
|sm_89|T512_hotspot|456|B|Static|5|0.0699|0.7527|15.6919|
|sm_89|T512_hotspot|456|B|Tight|5|0.0828|0.7592|15.5575|
|sm_89|T512_hotspot|456|B|cuda_v2_persistent|5|0.0697|0.7374|16.0177|
|sm_89|T512_hotspot|456|B|cuda_v2_static|5|0.0592|0.7778|15.1857|
|sm_89|T512_hotspot|456|B|cuda_v2_tight|5|0.0996|0.7796|15.1508|
|sm_89|T512_hotspot|456|B|torch_grouped_mm|5|19.3998|0.9435|12.5190|
|sm_89|T512_hotspot|456|B|triton_matched|5|0.1431|0.7959|14.8409|
|sm_89|T512_hotspot|456|B|triton_tuned|5|0.0451|0.4142|28.5140|
|sm_89|T512_hotspot|456|C|Persistent|5|0.2570|0.8857|13.3356|
|sm_89|T512_hotspot|456|C|Static|5|0.2299|0.9474|12.4674|
|sm_89|T512_hotspot|456|C|Tight|5|9.2324|0.9575|12.3360|
|sm_89|T512_hotspot|456|C|cuda_v2_persistent|5|0.0991|0.9218|12.8130|
|sm_89|T512_hotspot|456|C|cuda_v2_static|5|2.3798|0.9700|12.1760|
|sm_89|T512_hotspot|456|C|cuda_v2_tight|5|6.5145|0.9740|12.1258|
|sm_89|T512_hotspot|456|C|torch.bmm|5|0.8732|2.0437|5.7793|
|sm_89|T512_hotspot|456|C|torch.mm|5|0.8131|1.9898|5.9359|
|sm_89|T512_hotspot|456|C|torch_grouped_mm|5|0.2383|1.1697|10.0975|
|sm_89|T512_hotspot|456|C|triton_matched|5|0.1385|1.0771|10.9658|
|sm_89|T512_hotspot|456|C|triton_tuned|5|0.2575|0.6983|16.9131|
|sm_89|T512_hotspot|789|A|Persistent|5|0.1389|0.6936|17.0290|
|sm_89|T512_hotspot|789|A|Static|5|0.0685|0.7571|15.5996|
|sm_89|T512_hotspot|789|A|Tight|5|0.0380|0.7564|15.6144|
|sm_89|T512_hotspot|789|A|cuda_v2_persistent|5|0.0596|0.7375|16.0155|
|sm_89|T512_hotspot|789|A|cuda_v2_static|5|0.0390|0.7736|15.2672|
|sm_89|T512_hotspot|789|A|cuda_v2_tight|5|0.0699|0.7741|15.2571|
|sm_89|T512_hotspot|789|A|triton_matched|5|0.0487|0.7981|14.7999|
|sm_89|T512_hotspot|789|A|triton_tuned|5|0.4311|0.4137|28.5503|
|sm_89|T512_hotspot|789|B|Persistent|5|0.0671|0.6966|16.9563|
|sm_89|T512_hotspot|789|B|Static|5|0.0690|0.7598|15.5460|
|sm_89|T512_hotspot|789|B|Tight|5|0.0827|0.7589|15.5628|
|sm_89|T512_hotspot|789|B|cuda_v2_persistent|5|0.0439|0.7399|15.9623|
|sm_89|T512_hotspot|789|B|cuda_v2_static|5|0.1443|0.7768|15.2058|
|sm_89|T512_hotspot|789|B|cuda_v2_tight|5|0.1021|0.7762|15.2168|
|sm_89|T512_hotspot|789|B|torch_grouped_mm|5|0.6286|0.9315|12.6800|
|sm_89|T512_hotspot|789|B|triton_matched|5|0.0624|0.8010|14.7451|
|sm_89|T512_hotspot|789|B|triton_tuned|5|0.0462|0.4169|28.3293|
|sm_89|T512_hotspot|789|C|Persistent|5|0.2566|0.8943|13.2066|
|sm_89|T512_hotspot|789|C|Static|5|9.3617|0.9516|12.4122|
|sm_89|T512_hotspot|789|C|Tight|5|0.1397|0.9550|12.3676|
|sm_89|T512_hotspot|789|C|cuda_v2_persistent|5|0.3344|0.9321|12.6717|
|sm_89|T512_hotspot|789|C|cuda_v2_static|5|2.3213|0.9697|12.1799|
|sm_89|T512_hotspot|789|C|cuda_v2_tight|5|1.5022|0.9666|12.2191|
|sm_89|T512_hotspot|789|C|torch.bmm|5|0.7076|2.0258|5.8304|
|sm_89|T512_hotspot|789|C|torch.mm|5|0.6659|1.9861|5.9468|
|sm_89|T512_hotspot|789|C|torch_grouped_mm|5|1.5553|1.1774|10.0316|
|sm_89|T512_hotspot|789|C|triton_matched|5|0.1651|1.0807|10.9296|
|sm_89|T512_hotspot|789|C|triton_tuned|5|17.9714|0.7073|16.6988|
|sm_89|T4096_balanced|123|A|Persistent|5|0.2205|1.2962|72.8954|
|sm_89|T4096_balanced|123|A|Static|5|0.1200|2.5053|37.7155|
|sm_89|T4096_balanced|123|A|Tight|5|0.1876|2.5063|37.7008|
|sm_89|T4096_balanced|123|A|cuda_v2_persistent|5|0.1556|1.0238|92.2885|
|sm_89|T4096_balanced|123|A|cuda_v2_static|5|0.0600|2.2211|42.5415|
|sm_89|T4096_balanced|123|A|cuda_v2_tight|5|0.0364|2.2232|42.5014|
|sm_89|T4096_balanced|123|A|triton_matched|5|0.0714|1.9806|47.7081|
|sm_89|T4096_balanced|123|A|triton_tuned|5|0.2821|0.6422|147.1366|
|sm_89|T4096_balanced|123|B|Persistent|5|1.1344|1.3058|72.3638|
|sm_89|T4096_balanced|123|B|Static|5|0.2666|2.5124|37.6094|
|sm_89|T4096_balanced|123|B|Tight|5|0.1609|2.5058|37.7085|
|sm_89|T4096_balanced|123|B|cuda_v2_persistent|5|1.3172|1.0262|92.0813|
|sm_89|T4096_balanced|123|B|cuda_v2_static|5|0.0455|2.2256|42.4554|
|sm_89|T4096_balanced|123|B|cuda_v2_tight|5|0.0189|2.2263|42.4417|
|sm_89|T4096_balanced|123|B|torch_grouped_mm|5|21.1614|0.9437|100.1244|
|sm_89|T4096_balanced|123|B|triton_matched|5|0.0722|1.9827|47.6576|
|sm_89|T4096_balanced|123|B|triton_tuned|5|0.2279|0.6454|146.4044|
|sm_89|T4096_balanced|123|C|Persistent|5|2.8833|1.6820|56.1764|
|sm_89|T4096_balanced|123|C|Static|5|0.1127|2.8766|32.8478|
|sm_89|T4096_balanced|123|C|Tight|5|0.3832|2.8729|32.8897|
|sm_89|T4096_balanced|123|C|cuda_v2_persistent|5|0.1410|1.4199|66.5463|
|sm_89|T4096_balanced|123|C|cuda_v2_static|5|0.2311|2.5989|36.3580|
|sm_89|T4096_balanced|123|C|cuda_v2_tight|5|0.0619|2.6000|36.3421|
|sm_89|T4096_balanced|123|C|torch.bmm|5|1.1121|2.3666|39.9266|
|sm_89|T4096_balanced|123|C|torch.mm|5|6.8553|2.0208|46.7593|
|sm_89|T4096_balanced|123|C|torch_grouped_mm|5|0.2687|1.3362|70.7162|
|sm_89|T4096_balanced|123|C|triton_matched|5|0.2296|2.3747|39.7897|
|sm_89|T4096_balanced|123|C|triton_tuned|5|2.8203|1.0612|89.0414|
|sm_89|T4096_balanced|456|A|Persistent|5|0.5583|1.2897|73.2659|
|sm_89|T4096_balanced|456|A|Static|5|0.2910|2.5056|37.7116|
|sm_89|T4096_balanced|456|A|Tight|5|0.1033|2.4934|37.8951|
|sm_89|T4096_balanced|456|A|cuda_v2_persistent|5|1.7475|1.0007|94.4276|
|sm_89|T4096_balanced|456|A|cuda_v2_static|5|0.0476|2.2287|42.3969|
|sm_89|T4096_balanced|456|A|cuda_v2_tight|5|0.0370|2.2298|42.3764|
|sm_89|T4096_balanced|456|A|triton_matched|5|0.1685|1.9391|48.7285|
|sm_89|T4096_balanced|456|A|triton_tuned|5|0.1139|0.6415|147.2860|
|sm_89|T4096_balanced|456|B|Persistent|5|0.7481|1.2925|73.1033|
|sm_89|T4096_balanced|456|B|Static|5|0.2070|2.5078|37.6785|
|sm_89|T4096_balanced|456|B|Tight|5|0.1750|2.5020|37.7649|
|sm_89|T4096_balanced|456|B|cuda_v2_persistent|5|2.9545|1.0034|94.1675|
|sm_89|T4096_balanced|456|B|cuda_v2_static|5|0.0307|2.2319|42.3356|
|sm_89|T4096_balanced|456|B|cuda_v2_tight|5|0.0442|2.2337|42.3016|
|sm_89|T4096_balanced|456|B|torch_grouped_mm|5|19.4784|0.9399|100.5335|
|sm_89|T4096_balanced|456|B|triton_matched|5|0.0406|1.9426|48.6399|
|sm_89|T4096_balanced|456|B|triton_tuned|5|0.2317|0.6420|147.1899|
|sm_89|T4096_balanced|456|C|Persistent|5|0.2399|1.6747|56.4205|
|sm_89|T4096_balanced|456|C|Static|5|0.1807|2.9005|32.5767|
|sm_89|T4096_balanced|456|C|Tight|5|1.2121|2.8948|32.6410|
|sm_89|T4096_balanced|456|C|cuda_v2_persistent|5|1.5905|1.4082|67.1015|
|sm_89|T4096_balanced|456|C|cuda_v2_static|5|0.1214|2.6158|36.1230|
|sm_89|T4096_balanced|456|C|cuda_v2_tight|5|1.3569|2.6151|36.1326|
|sm_89|T4096_balanced|456|C|torch.bmm|5|0.2026|2.3845|39.6263|
|sm_89|T4096_balanced|456|C|torch.mm|5|0.5567|2.0270|46.6147|
|sm_89|T4096_balanced|456|C|torch_grouped_mm|5|1.7928|1.3352|70.7687|
|sm_89|T4096_balanced|456|C|triton_matched|5|0.1214|2.3485|40.2333|
|sm_89|T4096_balanced|456|C|triton_tuned|5|0.8563|1.0629|88.8947|
|sm_89|T4096_balanced|789|A|Persistent|5|3.4829|1.2986|72.7632|
|sm_89|T4096_balanced|789|A|Static|5|0.1835|2.5483|37.0797|
|sm_89|T4096_balanced|789|A|Tight|5|0.2654|2.5540|36.9964|
|sm_89|T4096_balanced|789|A|cuda_v2_persistent|5|0.0636|1.0400|90.8528|
|sm_89|T4096_balanced|789|A|cuda_v2_static|5|0.1107|2.2325|42.3249|
|sm_89|T4096_balanced|789|A|cuda_v2_tight|5|0.0659|2.2330|42.3143|
|sm_89|T4096_balanced|789|A|triton_matched|5|0.0594|1.9885|47.5190|
|sm_89|T4096_balanced|789|A|triton_tuned|5|0.3109|0.6447|146.5564|
|sm_89|T4096_balanced|789|B|Persistent|5|0.5014|1.3009|72.6315|
|sm_89|T4096_balanced|789|B|Static|5|0.1470|2.5585|36.9313|
|sm_89|T4096_balanced|789|B|Tight|5|0.0789|2.5600|36.9099|
|sm_89|T4096_balanced|789|B|cuda_v2_persistent|5|2.2349|1.0427|90.6209|
|sm_89|T4096_balanced|789|B|cuda_v2_static|5|0.0506|2.2359|42.2600|
|sm_89|T4096_balanced|789|B|cuda_v2_tight|5|0.0307|2.2364|42.2503|
|sm_89|T4096_balanced|789|B|torch_grouped_mm|5|2.3104|0.9436|100.1407|
|sm_89|T4096_balanced|789|B|triton_matched|5|0.0990|1.9919|47.4359|
|sm_89|T4096_balanced|789|B|triton_tuned|5|0.3091|0.6458|146.3129|
|sm_89|T4096_balanced|789|C|Persistent|5|0.0942|1.6670|56.6809|
|sm_89|T4096_balanced|789|C|Static|5|0.8360|2.9288|32.2626|
|sm_89|T4096_balanced|789|C|Tight|5|0.1539|2.9382|32.1591|
|sm_89|T4096_balanced|789|C|cuda_v2_persistent|5|1.6435|1.4291|66.1185|
|sm_89|T4096_balanced|789|C|cuda_v2_static|5|0.4722|2.6132|36.1585|
|sm_89|T4096_balanced|789|C|cuda_v2_tight|5|0.1348|2.6169|36.1080|
|sm_89|T4096_balanced|789|C|torch.bmm|5|0.2879|2.3748|39.7883|
|sm_89|T4096_balanced|789|C|torch.mm|5|0.6763|2.0293|46.5624|
|sm_89|T4096_balanced|789|C|torch_grouped_mm|5|0.1788|1.3377|70.6348|
|sm_89|T4096_balanced|789|C|triton_matched|5|0.1492|2.3889|39.5537|
|sm_89|T4096_balanced|789|C|triton_tuned|5|11.1688|1.0697|88.3286|
|sm_89|T4096_concentrated|123|A|Persistent|5|0.7984|1.2403|76.1814|
|sm_89|T4096_concentrated|123|A|Static|5|2.7291|1.2449|75.8994|
|sm_89|T4096_concentrated|123|A|Tight|5|0.5075|1.2518|75.4834|
|sm_89|T4096_concentrated|123|A|cuda_v2_persistent|5|0.1088|0.9085|104.0066|
|sm_89|T4096_concentrated|123|A|cuda_v2_static|5|3.0653|0.9311|101.4788|
|sm_89|T4096_concentrated|123|A|cuda_v2_tight|5|1.9483|0.9277|101.8541|
|sm_89|T4096_concentrated|123|A|triton_matched|5|0.2522|0.7250|130.3223|
|sm_89|T4096_concentrated|123|A|triton_tuned|5|1.7087|0.5534|170.7526|
|sm_89|T4096_concentrated|123|B|Persistent|5|0.8209|1.2585|75.0811|
|sm_89|T4096_concentrated|123|B|Static|5|1.5612|1.2619|74.8770|
|sm_89|T4096_concentrated|123|B|Tight|5|2.7741|1.2805|73.7932|
|sm_89|T4096_concentrated|123|B|cuda_v2_persistent|5|1.6601|0.9117|103.6387|
|sm_89|T4096_concentrated|123|B|cuda_v2_static|5|1.2074|0.9357|100.9791|
|sm_89|T4096_concentrated|123|B|cuda_v2_tight|5|2.5312|0.9309|101.5067|
|sm_89|T4096_concentrated|123|B|torch_grouped_mm|5|0.6828|0.7725|122.3153|
|sm_89|T4096_concentrated|123|B|triton_matched|5|0.3100|0.7250|130.3223|
|sm_89|T4096_concentrated|123|B|triton_tuned|5|0.1080|0.5557|170.0226|
|sm_89|T4096_concentrated|123|C|Persistent|5|1.8358|1.6670|56.6809|
|sm_89|T4096_concentrated|123|C|Static|5|1.8174|1.6195|58.3463|
|sm_89|T4096_concentrated|123|C|Tight|5|2.6269|1.6262|58.1032|
|sm_89|T4096_concentrated|123|C|cuda_v2_persistent|5|0.4150|1.2866|73.4412|
|sm_89|T4096_concentrated|123|C|cuda_v2_static|5|0.1694|1.3026|72.5365|
|sm_89|T4096_concentrated|123|C|cuda_v2_tight|5|2.7629|1.3007|72.6436|
|sm_89|T4096_concentrated|123|C|torch.bmm|5|0.2408|1.4575|64.8295|
|sm_89|T4096_concentrated|123|C|torch.mm|5|4.0398|1.2813|73.7428|
|sm_89|T4096_concentrated|123|C|torch_grouped_mm|5|0.3899|1.1897|79.4200|
|sm_89|T4096_concentrated|123|C|triton_matched|5|0.6269|1.1549|81.8187|
|sm_89|T4096_concentrated|123|C|triton_tuned|5|1.2260|0.9667|97.7418|
|sm_89|T4096_concentrated|456|A|Persistent|5|0.1884|1.2487|75.6691|
|sm_89|T4096_concentrated|456|A|Static|5|1.3418|1.2557|75.2464|
|sm_89|T4096_concentrated|456|A|Tight|5|3.5886|1.2669|74.5805|
|sm_89|T4096_concentrated|456|A|cuda_v2_persistent|5|3.1830|0.9307|101.5235|
|sm_89|T4096_concentrated|456|A|cuda_v2_static|5|1.2106|0.9496|99.5090|
|sm_89|T4096_concentrated|456|A|cuda_v2_tight|5|0.2215|0.9488|99.5842|
|sm_89|T4096_concentrated|456|A|triton_matched|5|0.3007|0.7382|128.0082|
|sm_89|T4096_concentrated|456|A|triton_tuned|5|1.7675|0.5553|170.1606|
|sm_89|T4096_concentrated|456|B|Persistent|5|2.2410|1.2662|74.6227|
|sm_89|T4096_concentrated|456|B|Static|5|0.8172|1.2559|75.2342|
|sm_89|T4096_concentrated|456|B|Tight|5|0.6731|1.2558|75.2403|
|sm_89|T4096_concentrated|456|B|cuda_v2_persistent|5|1.0349|0.9341|101.1562|
|sm_89|T4096_concentrated|456|B|cuda_v2_static|5|2.4598|0.9542|99.0284|
|sm_89|T4096_concentrated|456|B|cuda_v2_tight|5|0.8457|0.9541|99.0391|
|sm_89|T4096_concentrated|456|B|torch_grouped_mm|5|2.0080|0.7847|120.4159|
|sm_89|T4096_concentrated|456|B|triton_matched|5|0.4353|0.7404|127.6187|
|sm_89|T4096_concentrated|456|B|triton_tuned|5|1.6804|0.5566|169.7599|
|sm_89|T4096_concentrated|456|C|Persistent|5|0.7046|1.6187|58.3747|
|sm_89|T4096_concentrated|456|C|Static|5|4.2978|1.6230|58.2183|
|sm_89|T4096_concentrated|456|C|Tight|5|2.8195|1.6243|58.1734|
|sm_89|T4096_concentrated|456|C|cuda_v2_persistent|5|2.6238|1.2942|73.0094|
|sm_89|T4096_concentrated|456|C|cuda_v2_static|5|1.1502|1.3270|71.2041|
|sm_89|T4096_concentrated|456|C|cuda_v2_tight|5|2.3662|1.3136|71.9288|
|sm_89|T4096_concentrated|456|C|torch.bmm|5|0.4045|1.4568|64.8613|
|sm_89|T4096_concentrated|456|C|torch.mm|5|0.6042|1.2726|74.2502|
|sm_89|T4096_concentrated|456|C|torch_grouped_mm|5|0.5288|1.1956|79.0301|
|sm_89|T4096_concentrated|456|C|triton_matched|5|0.2916|1.1560|81.7370|
|sm_89|T4096_concentrated|456|C|triton_tuned|5|2.7198|0.9685|97.5609|
|sm_89|T4096_concentrated|789|A|Persistent|5|2.6440|1.2582|75.0994|
|sm_89|T4096_concentrated|789|A|Static|5|0.6374|1.2488|75.6660|
|sm_89|T4096_concentrated|789|A|Tight|5|3.5532|1.2663|74.6167|
|sm_89|T4096_concentrated|789|A|cuda_v2_persistent|5|3.4213|0.9204|102.6643|
|sm_89|T4096_concentrated|789|A|cuda_v2_static|5|3.0612|0.9739|97.0189|
|sm_89|T4096_concentrated|789|A|cuda_v2_tight|5|0.2341|0.9417|100.3367|
|sm_89|T4096_concentrated|789|A|triton_matched|5|0.1759|0.7308|129.2996|
|sm_89|T4096_concentrated|789|A|triton_tuned|5|1.2229|0.5561|169.9225|
|sm_89|T4096_concentrated|789|B|Persistent|5|1.6948|1.2586|75.0750|
|sm_89|T4096_concentrated|789|B|Static|5|0.4176|1.2574|75.1484|
|sm_89|T4096_concentrated|789|B|Tight|5|1.5957|1.2729|74.2325|
|sm_89|T4096_concentrated|789|B|cuda_v2_persistent|5|3.1335|0.9413|100.3804|
|sm_89|T4096_concentrated|789|B|cuda_v2_static|5|2.4119|0.9458|99.9076|
|sm_89|T4096_concentrated|789|B|cuda_v2_tight|5|1.7001|0.9453|99.9563|
|sm_89|T4096_concentrated|789|B|torch_grouped_mm|5|0.8457|0.7807|121.0239|
|sm_89|T4096_concentrated|789|B|triton_matched|5|1.0269|0.7345|128.6507|
|sm_89|T4096_concentrated|789|B|triton_tuned|5|1.5557|0.5577|169.4190|
|sm_89|T4096_concentrated|789|C|Persistent|5|0.8130|1.6436|57.4883|
|sm_89|T4096_concentrated|789|C|Static|5|3.2319|1.6125|58.5993|
|sm_89|T4096_concentrated|789|C|Tight|5|1.4407|1.6221|58.2502|
|sm_89|T4096_concentrated|789|C|cuda_v2_persistent|5|2.0990|1.2951|72.9607|
|sm_89|T4096_concentrated|789|C|cuda_v2_static|5|1.4235|1.3095|72.1553|
|sm_89|T4096_concentrated|789|C|cuda_v2_tight|5|0.1816|1.3059|72.3551|
|sm_89|T4096_concentrated|789|C|torch.bmm|5|0.3604|1.4584|64.7907|
|sm_89|T4096_concentrated|789|C|torch.mm|5|0.3700|1.2702|74.3870|
|sm_89|T4096_concentrated|789|C|torch_grouped_mm|5|1.0872|1.1934|79.1744|
|sm_89|T4096_concentrated|789|C|triton_matched|5|0.2089|1.1494|82.2109|
|sm_89|T4096_concentrated|789|C|triton_tuned|5|4.2617|0.9666|97.7549|
|sm_89|T4096_hotspot|123|A|Persistent|5|0.1425|1.4628|64.5932|
|sm_89|T4096_hotspot|123|A|Static|5|0.1720|2.3719|39.8362|
|sm_89|T4096_hotspot|123|A|Tight|5|0.1526|2.3822|39.6642|
|sm_89|T4096_hotspot|123|A|cuda_v2_persistent|5|0.1259|1.3390|70.5680|
|sm_89|T4096_hotspot|123|A|cuda_v2_static|5|0.0430|2.2189|42.5847|
|sm_89|T4096_hotspot|123|A|cuda_v2_tight|5|0.0115|2.2182|42.5965|
|sm_89|T4096_hotspot|123|A|triton_matched|5|0.0585|1.8836|50.1643|
|sm_89|T4096_hotspot|123|A|triton_tuned|5|0.0741|0.7403|127.6363|
|sm_89|T4096_hotspot|123|B|Persistent|5|0.0842|1.4660|64.4534|
|sm_89|T4096_hotspot|123|B|Static|5|0.1599|2.3681|39.9008|
|sm_89|T4096_hotspot|123|B|Tight|5|0.2630|2.3853|39.6139|
|sm_89|T4096_hotspot|123|B|cuda_v2_persistent|5|0.0839|1.3404|70.4952|
|sm_89|T4096_hotspot|123|B|cuda_v2_static|5|0.0311|2.2215|42.5347|
|sm_89|T4096_hotspot|123|B|cuda_v2_tight|5|0.0658|2.2213|42.5376|
|sm_89|T4096_hotspot|123|B|torch_grouped_mm|5|9.0540|1.3037|72.4775|
|sm_89|T4096_hotspot|123|B|triton_matched|5|0.0333|1.8882|50.0432|
|sm_89|T4096_hotspot|123|B|triton_tuned|5|0.0415|0.7431|127.1614|
|sm_89|T4096_hotspot|123|C|Persistent|5|2.3755|1.8106|52.1865|
|sm_89|T4096_hotspot|123|C|Static|5|0.0965|2.7408|34.4755|
|sm_89|T4096_hotspot|123|C|Tight|5|0.2737|2.7490|34.3728|
|sm_89|T4096_hotspot|123|C|cuda_v2_persistent|5|0.1171|1.6958|55.7210|
|sm_89|T4096_hotspot|123|C|cuda_v2_static|5|0.0797|2.5925|36.4471|
|sm_89|T4096_hotspot|123|C|cuda_v2_tight|5|0.0780|2.5939|36.4275|
|sm_89|T4096_hotspot|123|C|torch.bmm|5|0.1679|4.6619|20.2684|
|sm_89|T4096_hotspot|123|C|torch.mm|5|6.7123|2.1701|43.5422|
|sm_89|T4096_hotspot|123|C|torch_grouped_mm|5|0.1389|1.7139|55.1316|
|sm_89|T4096_hotspot|123|C|triton_matched|5|0.1201|2.2748|41.5370|
|sm_89|T4096_hotspot|123|C|triton_tuned|5|0.1723|1.1397|82.9050|
|sm_89|T4096_hotspot|456|A|Persistent|5|0.1753|1.4660|64.4556|
|sm_89|T4096_hotspot|456|A|Static|5|0.1299|2.3702|39.8664|
|sm_89|T4096_hotspot|456|A|Tight|5|0.1307|2.3738|39.8045|
|sm_89|T4096_hotspot|456|A|cuda_v2_persistent|5|0.0354|1.3270|71.2051|
|sm_89|T4096_hotspot|456|A|cuda_v2_static|5|0.0398|2.2081|42.7921|
|sm_89|T4096_hotspot|456|A|cuda_v2_tight|5|0.2449|2.2106|42.7445|
|sm_89|T4096_hotspot|456|A|triton_matched|5|0.1053|1.8979|49.7854|
|sm_89|T4096_hotspot|456|A|triton_tuned|5|0.1818|0.7369|128.2216|
|sm_89|T4096_hotspot|456|B|Persistent|5|0.1052|1.4712|64.2268|
|sm_89|T4096_hotspot|456|B|Static|5|0.2294|2.3762|39.7641|
|sm_89|T4096_hotspot|456|B|Tight|5|0.1357|2.3802|39.6983|
|sm_89|T4096_hotspot|456|B|cuda_v2_persistent|5|0.1965|1.3303|71.0297|
|sm_89|T4096_hotspot|456|B|cuda_v2_static|5|0.0322|2.2111|42.7336|
|sm_89|T4096_hotspot|456|B|cuda_v2_tight|5|0.0340|2.2128|42.7010|
|sm_89|T4096_hotspot|456|B|torch_grouped_mm|5|9.5309|1.3119|72.0249|
|sm_89|T4096_hotspot|456|B|triton_matched|5|0.0347|1.9000|49.7317|
|sm_89|T4096_hotspot|456|B|triton_tuned|5|0.0531|0.7395|127.7777|
|sm_89|T4096_hotspot|456|C|Persistent|5|0.0704|1.8120|52.1459|
|sm_89|T4096_hotspot|456|C|Static|5|0.2684|2.7497|34.3632|
|sm_89|T4096_hotspot|456|C|Tight|5|1.2610|2.7481|34.3829|
|sm_89|T4096_hotspot|456|C|cuda_v2_persistent|5|0.2483|1.6922|55.8376|
|sm_89|T4096_hotspot|456|C|cuda_v2_static|5|0.0472|2.6004|36.3367|
|sm_89|T4096_hotspot|456|C|cuda_v2_tight|5|1.2285|2.6010|36.3276|
|sm_89|T4096_hotspot|456|C|torch.bmm|5|0.2125|4.5297|20.8600|
|sm_89|T4096_hotspot|456|C|torch.mm|5|0.5737|2.1705|43.5338|
|sm_89|T4096_hotspot|456|C|torch_grouped_mm|5|0.0774|1.7240|54.8094|
|sm_89|T4096_hotspot|456|C|triton_matched|5|0.1856|2.2759|41.5169|
|sm_89|T4096_hotspot|456|C|triton_tuned|5|0.2522|1.1367|83.1226|
|sm_89|T4096_hotspot|789|A|Persistent|5|0.0876|1.4482|65.2441|
|sm_89|T4096_hotspot|789|A|Static|5|0.2389|2.3482|40.2384|
|sm_89|T4096_hotspot|789|A|Tight|5|0.1842|2.3512|40.1876|
|sm_89|T4096_hotspot|789|A|cuda_v2_persistent|5|0.1040|1.3323|70.9232|
|sm_89|T4096_hotspot|789|A|cuda_v2_static|5|0.0693|2.2118|42.7208|
|sm_89|T4096_hotspot|789|A|cuda_v2_tight|5|0.0317|2.2144|42.6704|
|sm_89|T4096_hotspot|789|A|triton_matched|5|0.0397|1.8806|50.2449|
|sm_89|T4096_hotspot|789|A|triton_tuned|5|0.2240|0.7376|128.1059|
|sm_89|T4096_hotspot|789|B|Persistent|5|0.1316|1.4526|65.0463|
|sm_89|T4096_hotspot|789|B|Static|5|0.2148|2.3519|40.1753|
|sm_89|T4096_hotspot|789|B|Tight|5|0.1630|2.3523|40.1683|
|sm_89|T4096_hotspot|789|B|cuda_v2_persistent|5|0.1978|1.3384|70.5977|
|sm_89|T4096_hotspot|789|B|cuda_v2_static|5|0.0577|2.2153|42.6526|
|sm_89|T4096_hotspot|789|B|cuda_v2_tight|5|0.0687|2.2183|42.5945|
|sm_89|T4096_hotspot|789|B|torch_grouped_mm|5|0.3177|1.3075|72.2646|
|sm_89|T4096_hotspot|789|B|triton_matched|5|0.0265|1.8844|50.1425|
|sm_89|T4096_hotspot|789|B|triton_tuned|5|0.3877|0.7394|127.7866|
|sm_89|T4096_hotspot|789|C|Persistent|5|0.1503|1.8148|52.0650|
|sm_89|T4096_hotspot|789|C|Static|5|1.1814|2.7102|34.8645|
|sm_89|T4096_hotspot|789|C|Tight|5|0.1846|2.7095|34.8735|
|sm_89|T4096_hotspot|789|C|cuda_v2_persistent|5|0.1590|1.6964|55.7000|
|sm_89|T4096_hotspot|789|C|cuda_v2_static|5|0.3976|2.5776|36.6582|
|sm_89|T4096_hotspot|789|C|cuda_v2_tight|5|0.1638|2.5808|36.6125|
|sm_89|T4096_hotspot|789|C|torch.bmm|5|0.1760|4.6375|20.3749|
|sm_89|T4096_hotspot|789|C|torch.mm|5|0.9134|2.1745|43.4534|
|sm_89|T4096_hotspot|789|C|torch_grouped_mm|5|0.0666|1.7185|54.9847|
|sm_89|T4096_hotspot|789|C|triton_matched|5|0.2571|2.2491|42.0118|
|sm_89|T4096_hotspot|789|C|triton_tuned|5|9.1858|1.1371|83.0965|
