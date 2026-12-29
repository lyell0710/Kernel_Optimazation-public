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

## NVIDIA H100 NVL (sm_90) · 911f777f1d4dacd0fd03e3ae5017999991c7bb46

### B primary gate

|Cell|Seed|Static ms|Persistent ms|Speedup ×|Result|
|---|---:|---:|---:|---:|---|
|T512_hotspot|123|0.2200|0.3255|0.6759|NEGATIVE_RESULT|
|T512_hotspot|456|0.2181|0.3140|0.6945|NEGATIVE_RESULT|
|T512_hotspot|789|0.2355|0.2912|0.8084|NEGATIVE_RESULT|
|T4096_hotspot|123|0.9660|1.1934|0.8095|NEGATIVE_RESULT|
|T4096_hotspot|456|0.9719|1.2004|0.8096|NEGATIVE_RESULT|
|T4096_hotspot|789|0.9737|1.1711|0.8314|NEGATIVE_RESULT|

### B attribution

|Cell|Seed|Static/Tight ×|Tight/Persistent ×|Static/Persistent ×|Idle CTA %|Tail padding %|
|---|---:|---:|---:|---:|---:|---:|
|T32_balanced|123|1.0122|0.7158|0.7246|9.8361|96.3636|
|T32_balanced|456|1.0130|0.7417|0.7513|16.3934|96.0784|
|T32_balanced|789|1.0244|0.7583|0.7768|9.8361|96.3636|
|T32_hotspot|123|1.0359|0.9281|0.9615|42.6230|94.2857|
|T32_hotspot|456|0.9978|0.7597|0.7580|39.3443|94.5946|
|T32_hotspot|789|1.0031|0.7601|0.7625|39.3443|94.5946|
|T32_concentrated|123|1.5606|0.8290|1.2937|91.8033|60.0000|
|T32_concentrated|456|1.5010|0.8323|1.2492|91.8033|60.0000|
|T32_concentrated|789|1.5176|0.8284|1.2572|91.8033|60.0000|
|T512_balanced|123|0.9988|0.7798|0.7788|34.0659|46.6667|
|T512_balanced|456|0.9968|0.8020|0.7995|34.0659|46.6667|
|T512_balanced|789|1.0081|0.8656|0.8726|34.0659|46.6667|
|T512_hotspot|123|1.0110|0.6685|0.6759|16.4835|57.8947|
|T512_hotspot|456|0.9960|0.6973|0.6945|15.3846|58.4416|
|T512_hotspot|789|1.0211|0.7917|0.8084|14.2857|58.9744|
|T512_concentrated|123|1.0228|0.9813|1.0037|61.5385|8.5714|
|T512_concentrated|456|1.0249|1.0036|1.0286|61.5385|8.5714|
|T512_concentrated|789|1.0182|1.0043|1.0226|61.5385|8.5714|
|T4096_balanced|123|1.0027|0.8089|0.8111|6.9841|12.6280|
|T4096_balanced|456|0.9955|0.7847|0.7812|7.9365|11.7241|
|T4096_balanced|789|1.0060|0.7938|0.7986|7.3016|12.3288|
|T4096_hotspot|123|0.9829|0.8236|0.8095|11.1111|8.5714|
|T4096_hotspot|456|0.9767|0.8289|0.8096|11.7460|7.9137|
|T4096_hotspot|789|0.9975|0.8335|0.8314|11.7460|7.9137|
|T4096_concentrated|123|0.9975|0.7943|0.7923|17.7778|1.1583|
|T4096_concentrated|456|0.9941|0.7824|0.7778|17.7778|1.1583|
|T4096_concentrated|789|1.0111|0.7957|0.8045|17.7778|1.1583|

### v1 -> v2 Evolution Ladder & `torch._grouped_mm` / `triton_tuned` Comparison

Values are latency (ms): median across 5 rounds per seed, then median across 3 evaluation seeds.

|Regime|Cell|v1 Static|cuda_v2_static|v1 Tight|cuda_v2_tight|v1 Persistent|cuda_v2_persistent|torch_grouped_mm|triton_tuned|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B|T32_balanced|0.1502|0.1711|0.1470|0.1687|0.1938|0.1465|0.4501|0.1087|
|B|T32_hotspot|0.1165|0.1000|0.1158|0.0976|0.1521|0.1064|0.3400|0.0911|
|B|T32_concentrated|0.0487|0.0558|0.0321|0.0372|0.0387|0.0357|0.1342|0.0267|
|B|T512_balanced|0.1866|0.1962|0.1865|0.1953|0.2334|0.1970|0.5418|0.1274|
|B|T512_hotspot|0.2200|0.2031|0.2190|0.2041|0.3140|0.2304|0.4965|0.1449|
|B|T512_concentrated|0.1261|0.1048|0.1238|0.0821|0.1233|0.1176|0.1347|0.0486|
|B|T4096_balanced|0.9940|0.7668|0.9913|0.7673|1.2284|0.9312|0.6769|0.3983|
|B|T4096_hotspot|0.9719|0.7502|0.9828|0.7477|1.1934|0.9021|0.7525|0.3766|
|B|T4096_concentrated|0.8689|0.6674|0.8711|0.6774|1.0967|0.8062|0.2310|0.3027|
|C|T32_balanced|0.2551|0.2656|0.2548|0.2663|0.3012|0.2550|0.5937|0.2575|
|C|T32_hotspot|0.2213|0.2055|0.2223|0.2070|0.2558|0.2188|0.4811|0.2365|
|C|T32_concentrated|0.1443|0.1508|0.1273|0.1333|0.1356|0.1320|0.2753|0.1648|
|C|T512_balanced|0.3070|0.3035|0.2995|0.3101|0.3522|0.3210|0.6746|0.2848|
|C|T512_hotspot|0.3516|0.3185|0.3428|0.3245|0.4216|0.3460|0.6542|0.3071|
|C|T512_concentrated|0.2373|0.2231|0.2389|0.2041|0.2437|0.2385|0.2740|0.1968|
|C|T4096_balanced|1.2718|1.0518|1.2759|1.0527|1.4407|1.1511|0.9470|0.6936|
|C|T4096_hotspot|1.2574|1.0343|1.2613|1.0355|1.4166|1.0602|0.9954|0.6729|
|C|T4096_concentrated|1.1461|0.9480|1.1617|0.9588|1.3258|1.0471|0.5549|0.5990|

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
- results.csv:2 ('sm_90', (32, 'balanced'), 123, 'A', 'Tight') round 1 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:5 ('sm_90', (32, 'balanced'), 123, 'B', 'Persistent') round 1 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:12 ('sm_90', (32, 'balanced'), 123, 'B', 'Tight') round 1 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:28 ('sm_90', (32, 'balanced'), 123, 'A', 'Persistent') round 1 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:47 ('sm_90', (32, 'balanced'), 123, 'A', 'Persistent') round 2 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:52 ('sm_90', (32, 'balanced'), 123, 'B', 'Persistent') round 2 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:55 ('sm_90', (32, 'balanced'), 123, 'B', 'Tight') round 2 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:56 ('sm_90', (32, 'balanced'), 123, 'A', 'Tight') round 2 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:72 ('sm_90', (32, 'balanced'), 123, 'B', 'Persistent') round 3 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:76 ('sm_90', (32, 'balanced'), 123, 'B', 'Tight') round 3 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:79 ('sm_90', (32, 'balanced'), 123, 'A', 'Tight') round 3 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:80 ('sm_90', (32, 'balanced'), 123, 'A', 'Persistent') round 3 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:89 ('sm_90', (32, 'balanced'), 123, 'A', 'Persistent') round 4 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:97 ('sm_90', (32, 'balanced'), 123, 'A', 'Tight') round 4 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:99 ('sm_90', (32, 'balanced'), 123, 'B', 'Persistent') round 4 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:112 ('sm_90', (32, 'balanced'), 123, 'B', 'Tight') round 4 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:117 ('sm_90', (32, 'balanced'), 123, 'A', 'Persistent') round 5 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:125 ('sm_90', (32, 'balanced'), 123, 'B', 'Tight') round 5 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:129 ('sm_90', (32, 'balanced'), 123, 'B', 'Persistent') round 5 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:131 ('sm_90', (32, 'balanced'), 123, 'A', 'Tight') round 5 pass_gate=False rel=0.000207179895369336 row=0.00021943675528746098
- results.csv:154 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:155 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:157 ('sm_90', (32, 'balanced'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:161 ('sm_90', (32, 'balanced'), 456, 'C', 'Static') round 1 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:167 ('sm_90', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:170 ('sm_90', (32, 'balanced'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:175 ('sm_90', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:176 ('sm_90', (32, 'balanced'), 456, 'C', 'Static') round 2 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:178 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:190 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:198 ('sm_90', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:200 ('sm_90', (32, 'balanced'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:201 ('sm_90', (32, 'balanced'), 456, 'C', 'Static') round 3 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:206 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:219 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:237 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:238 ('sm_90', (32, 'balanced'), 456, 'C', 'Static') round 4 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:240 ('sm_90', (32, 'balanced'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:242 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:246 ('sm_90', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:256 ('sm_90', (32, 'balanced'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:263 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:265 ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:266 ('sm_90', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020749280520249158 row=0.00021835968072991818
- results.csv:275 ('sm_90', (32, 'balanced'), 456, 'C', 'Static') round 5 pass_gate=False rel=0.00020749279065057635 row=0.00021835968072991818
- results.csv:293 ('sm_90', (32, 'balanced'), 789, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:300 ('sm_90', (32, 'balanced'), 789, 'C', 'Static') round 1 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:301 ('sm_90', (32, 'balanced'), 789, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:306 ('sm_90', (32, 'balanced'), 789, 'B', 'Static') round 1 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:327 ('sm_90', (32, 'balanced'), 789, 'B', 'Static') round 2 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:328 ('sm_90', (32, 'balanced'), 789, 'C', 'Static') round 2 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:335 ('sm_90', (32, 'balanced'), 789, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:337 ('sm_90', (32, 'balanced'), 789, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:338 ('sm_90', (32, 'balanced'), 789, 'C', 'Static') round 3 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:348 ('sm_90', (32, 'balanced'), 789, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:353 ('sm_90', (32, 'balanced'), 789, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:356 ('sm_90', (32, 'balanced'), 789, 'B', 'Static') round 3 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:371 ('sm_90', (32, 'balanced'), 789, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:384 ('sm_90', (32, 'balanced'), 789, 'C', 'Static') round 4 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:389 ('sm_90', (32, 'balanced'), 789, 'B', 'Static') round 4 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:393 ('sm_90', (32, 'balanced'), 789, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:401 ('sm_90', (32, 'balanced'), 789, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:404 ('sm_90', (32, 'balanced'), 789, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:409 ('sm_90', (32, 'balanced'), 789, 'B', 'Static') round 5 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:411 ('sm_90', (32, 'balanced'), 789, 'C', 'Static') round 5 pass_gate=False rel=0.00020747787493746728 row=0.00021823319548275322
- results.csv:425 ('sm_90', (32, 'hotspot'), 123, 'B', 'Persistent') round 1 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:438 ('sm_90', (32, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:448 ('sm_90', (32, 'hotspot'), 123, 'A', 'Persistent') round 1 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:464 ('sm_90', (32, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:467 ('sm_90', (32, 'hotspot'), 123, 'A', 'Persistent') round 2 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:472 ('sm_90', (32, 'hotspot'), 123, 'B', 'Persistent') round 2 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:479 ('sm_90', (32, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:492 ('sm_90', (32, 'hotspot'), 123, 'B', 'Persistent') round 3 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:500 ('sm_90', (32, 'hotspot'), 123, 'A', 'Persistent') round 3 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:509 ('sm_90', (32, 'hotspot'), 123, 'A', 'Persistent') round 4 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:510 ('sm_90', (32, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:519 ('sm_90', (32, 'hotspot'), 123, 'B', 'Persistent') round 4 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:537 ('sm_90', (32, 'hotspot'), 123, 'A', 'Persistent') round 5 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:549 ('sm_90', (32, 'hotspot'), 123, 'B', 'Persistent') round 5 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:556 ('sm_90', (32, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002065986191155389 row=0.0002180223527830094
- results.csv:574 ('sm_90', (32, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:579 ('sm_90', (32, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:598 ('sm_90', (32, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:616 ('sm_90', (32, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:626 ('sm_90', (32, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:641 ('sm_90', (32, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:651 ('sm_90', (32, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:662 ('sm_90', (32, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:683 ('sm_90', (32, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:688 ('sm_90', (32, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020765277440659702 row=0.00022189924493432045
- results.csv:1264 ('sm_90', (512, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1265 ('sm_90', (512, 'balanced'), 123, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1268 ('sm_90', (512, 'balanced'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1269 ('sm_90', (512, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1278 ('sm_90', (512, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1284 ('sm_90', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1288 ('sm_90', (512, 'balanced'), 123, 'A', 'Persistent') round 1 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1290 ('sm_90', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1291 ('sm_90', (512, 'balanced'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1303 ('sm_90', (512, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1304 ('sm_90', (512, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1307 ('sm_90', (512, 'balanced'), 123, 'A', 'Persistent') round 2 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1312 ('sm_90', (512, 'balanced'), 123, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1317 ('sm_90', (512, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1319 ('sm_90', (512, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1320 ('sm_90', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1332 ('sm_90', (512, 'balanced'), 123, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1333 ('sm_90', (512, 'balanced'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1335 ('sm_90', (512, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1340 ('sm_90', (512, 'balanced'), 123, 'A', 'Persistent') round 3 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1342 ('sm_90', (512, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1346 ('sm_90', (512, 'balanced'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1349 ('sm_90', (512, 'balanced'), 123, 'A', 'Persistent') round 4 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1350 ('sm_90', (512, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1358 ('sm_90', (512, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1359 ('sm_90', (512, 'balanced'), 123, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1366 ('sm_90', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1371 ('sm_90', (512, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1377 ('sm_90', (512, 'balanced'), 123, 'A', 'Persistent') round 5 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1387 ('sm_90', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1389 ('sm_90', (512, 'balanced'), 123, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1395 ('sm_90', (512, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1396 ('sm_90', (512, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1397 ('sm_90', (512, 'balanced'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.0002069728507194668 row=0.0002212513645645231
- results.csv:1401 ('sm_90', (512, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020697283616755158 row=0.0002212513645645231
- results.csv:1402 ('sm_90', (512, 'balanced'), 456, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1403 ('sm_90', (512, 'balanced'), 456, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1414 ('sm_90', (512, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1417 ('sm_90', (512, 'balanced'), 456, 'C', 'Tight') round 1 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1419 ('sm_90', (512, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1421 ('sm_90', (512, 'balanced'), 456, 'C', 'Static') round 1 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1427 ('sm_90', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1430 ('sm_90', (512, 'balanced'), 456, 'C', 'Tight') round 2 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1435 ('sm_90', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1436 ('sm_90', (512, 'balanced'), 456, 'C', 'Static') round 2 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1438 ('sm_90', (512, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1439 ('sm_90', (512, 'balanced'), 456, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1455 ('sm_90', (512, 'balanced'), 456, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1456 ('sm_90', (512, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1458 ('sm_90', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1460 ('sm_90', (512, 'balanced'), 456, 'C', 'Tight') round 3 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1461 ('sm_90', (512, 'balanced'), 456, 'C', 'Static') round 3 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1466 ('sm_90', (512, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1467 ('sm_90', (512, 'balanced'), 456, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1469 ('sm_90', (512, 'balanced'), 456, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1481 ('sm_90', (512, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1491 ('sm_90', (512, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1496 ('sm_90', (512, 'balanced'), 456, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1498 ('sm_90', (512, 'balanced'), 456, 'C', 'Static') round 4 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1500 ('sm_90', (512, 'balanced'), 456, 'C', 'Tight') round 4 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1502 ('sm_90', (512, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1506 ('sm_90', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1511 ('sm_90', (512, 'balanced'), 456, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1515 ('sm_90', (512, 'balanced'), 456, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1516 ('sm_90', (512, 'balanced'), 456, 'C', 'Tight') round 5 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1523 ('sm_90', (512, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1526 ('sm_90', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1528 ('sm_90', (512, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020705876522697508 row=0.00022306210303213447
- results.csv:1534 ('sm_90', (512, 'balanced'), 456, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1535 ('sm_90', (512, 'balanced'), 456, 'C', 'Static') round 5 pass_gate=False rel=0.00020705875067505985 row=0.00022306210303213447
- results.csv:1543 ('sm_90', (512, 'balanced'), 789, 'A', 'Persistent') round 1 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1549 ('sm_90', (512, 'balanced'), 789, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1551 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1553 ('sm_90', (512, 'balanced'), 789, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1558 ('sm_90', (512, 'balanced'), 789, 'C', 'Tight') round 1 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1559 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1561 ('sm_90', (512, 'balanced'), 789, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1565 ('sm_90', (512, 'balanced'), 789, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1567 ('sm_90', (512, 'balanced'), 789, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1573 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1578 ('sm_90', (512, 'balanced'), 789, 'A', 'Persistent') round 2 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1580 ('sm_90', (512, 'balanced'), 789, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1581 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1583 ('sm_90', (512, 'balanced'), 789, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1593 ('sm_90', (512, 'balanced'), 789, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1594 ('sm_90', (512, 'balanced'), 789, 'C', 'Tight') round 2 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1595 ('sm_90', (512, 'balanced'), 789, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1597 ('sm_90', (512, 'balanced'), 789, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1605 ('sm_90', (512, 'balanced'), 789, 'C', 'Tight') round 3 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1607 ('sm_90', (512, 'balanced'), 789, 'A', 'Persistent') round 3 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1608 ('sm_90', (512, 'balanced'), 789, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1610 ('sm_90', (512, 'balanced'), 789, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1612 ('sm_90', (512, 'balanced'), 789, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1613 ('sm_90', (512, 'balanced'), 789, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1617 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1618 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1624 ('sm_90', (512, 'balanced'), 789, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1628 ('sm_90', (512, 'balanced'), 789, 'A', 'Persistent') round 4 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1629 ('sm_90', (512, 'balanced'), 789, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1631 ('sm_90', (512, 'balanced'), 789, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1634 ('sm_90', (512, 'balanced'), 789, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1636 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1640 ('sm_90', (512, 'balanced'), 789, 'C', 'Tight') round 4 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1642 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1646 ('sm_90', (512, 'balanced'), 789, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1653 ('sm_90', (512, 'balanced'), 789, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1655 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1656 ('sm_90', (512, 'balanced'), 789, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1657 ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1659 ('sm_90', (512, 'balanced'), 789, 'A', 'Persistent') round 5 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1661 ('sm_90', (512, 'balanced'), 789, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1664 ('sm_90', (512, 'balanced'), 789, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020726049842778593 row=0.00022631522733718157
- results.csv:1675 ('sm_90', (512, 'balanced'), 789, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1676 ('sm_90', (512, 'balanced'), 789, 'C', 'Tight') round 5 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1677 ('sm_90', (512, 'balanced'), 789, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020726051297970116 row=0.00022631522733718157
- results.csv:1684 ('sm_90', (512, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1685 ('sm_90', (512, 'hotspot'), 123, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1688 ('sm_90', (512, 'hotspot'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1689 ('sm_90', (512, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1697 ('sm_90', (512, 'hotspot'), 123, 'C', 'Static') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1698 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1704 ('sm_90', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1707 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1708 ('sm_90', (512, 'hotspot'), 123, 'A', 'Persistent') round 1 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1710 ('sm_90', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1711 ('sm_90', (512, 'hotspot'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1712 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1721 ('sm_90', (512, 'hotspot'), 123, 'C', 'Static') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1723 ('sm_90', (512, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1724 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1727 ('sm_90', (512, 'hotspot'), 123, 'A', 'Persistent') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1732 ('sm_90', (512, 'hotspot'), 123, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1737 ('sm_90', (512, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1739 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1740 ('sm_90', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1749 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1752 ('sm_90', (512, 'hotspot'), 123, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1753 ('sm_90', (512, 'hotspot'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1754 ('sm_90', (512, 'hotspot'), 123, 'C', 'Static') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1755 ('sm_90', (512, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1760 ('sm_90', (512, 'hotspot'), 123, 'A', 'Persistent') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1762 ('sm_90', (512, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1766 ('sm_90', (512, 'hotspot'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1769 ('sm_90', (512, 'hotspot'), 123, 'A', 'Persistent') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1770 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1774 ('sm_90', (512, 'hotspot'), 123, 'C', 'Static') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1778 ('sm_90', (512, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1779 ('sm_90', (512, 'hotspot'), 123, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1785 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1786 ('sm_90', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1791 ('sm_90', (512, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1797 ('sm_90', (512, 'hotspot'), 123, 'A', 'Persistent') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1806 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1807 ('sm_90', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1809 ('sm_90', (512, 'hotspot'), 123, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1812 ('sm_90', (512, 'hotspot'), 123, 'C', 'Static') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1815 ('sm_90', (512, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1816 ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1817 ('sm_90', (512, 'hotspot'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1821 ('sm_90', (512, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020706647774204612 row=0.0002234366984339431
- results.csv:1823 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1825 ('sm_90', (512, 'hotspot'), 456, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1829 ('sm_90', (512, 'hotspot'), 456, 'A', 'Persistent') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1834 ('sm_90', (512, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1836 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1839 ('sm_90', (512, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1843 ('sm_90', (512, 'hotspot'), 456, 'B', 'Static') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1847 ('sm_90', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1848 ('sm_90', (512, 'hotspot'), 456, 'A', 'triton_tuned') round 1 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1853 ('sm_90', (512, 'hotspot'), 456, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1855 ('sm_90', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1857 ('sm_90', (512, 'hotspot'), 456, 'A', 'triton_tuned') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1858 ('sm_90', (512, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1862 ('sm_90', (512, 'hotspot'), 456, 'B', 'Static') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1865 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1866 ('sm_90', (512, 'hotspot'), 456, 'A', 'Persistent') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1875 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1876 ('sm_90', (512, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1878 ('sm_90', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1886 ('sm_90', (512, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1889 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1891 ('sm_90', (512, 'hotspot'), 456, 'B', 'Static') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1892 ('sm_90', (512, 'hotspot'), 456, 'A', 'Persistent') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1894 ('sm_90', (512, 'hotspot'), 456, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1896 ('sm_90', (512, 'hotspot'), 456, 'A', 'triton_tuned') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1901 ('sm_90', (512, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1905 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1909 ('sm_90', (512, 'hotspot'), 456, 'B', 'Static') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1911 ('sm_90', (512, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1916 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1922 ('sm_90', (512, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1926 ('sm_90', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1929 ('sm_90', (512, 'hotspot'), 456, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1930 ('sm_90', (512, 'hotspot'), 456, 'A', 'Persistent') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1932 ('sm_90', (512, 'hotspot'), 456, 'A', 'triton_tuned') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1933 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1935 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1940 ('sm_90', (512, 'hotspot'), 456, 'B', 'Static') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1942 ('sm_90', (512, 'hotspot'), 456, 'A', 'triton_tuned') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1943 ('sm_90', (512, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1946 ('sm_90', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1948 ('sm_90', (512, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1952 ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1957 ('sm_90', (512, 'hotspot'), 456, 'A', 'Persistent') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1960 ('sm_90', (512, 'hotspot'), 456, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020704879716504365 row=0.0002233171253465116
- results.csv:1963 ('sm_90', (512, 'hotspot'), 789, 'A', 'Persistent') round 1 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1973 ('sm_90', (512, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1974 ('sm_90', (512, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1978 ('sm_90', (512, 'hotspot'), 789, 'C', 'Tight') round 1 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1981 ('sm_90', (512, 'hotspot'), 789, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1985 ('sm_90', (512, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1987 ('sm_90', (512, 'hotspot'), 789, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1996 ('sm_90', (512, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:1998 ('sm_90', (512, 'hotspot'), 789, 'A', 'Persistent') round 2 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2000 ('sm_90', (512, 'hotspot'), 789, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2013 ('sm_90', (512, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2014 ('sm_90', (512, 'hotspot'), 789, 'C', 'Tight') round 2 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2015 ('sm_90', (512, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2017 ('sm_90', (512, 'hotspot'), 789, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2025 ('sm_90', (512, 'hotspot'), 789, 'C', 'Tight') round 3 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2027 ('sm_90', (512, 'hotspot'), 789, 'A', 'Persistent') round 3 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2028 ('sm_90', (512, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2030 ('sm_90', (512, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2033 ('sm_90', (512, 'hotspot'), 789, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2034 ('sm_90', (512, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2044 ('sm_90', (512, 'hotspot'), 789, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2048 ('sm_90', (512, 'hotspot'), 789, 'A', 'Persistent') round 4 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2049 ('sm_90', (512, 'hotspot'), 789, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2051 ('sm_90', (512, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2060 ('sm_90', (512, 'hotspot'), 789, 'C', 'Tight') round 4 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2066 ('sm_90', (512, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2070 ('sm_90', (512, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2073 ('sm_90', (512, 'hotspot'), 789, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2079 ('sm_90', (512, 'hotspot'), 789, 'A', 'Persistent') round 5 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2081 ('sm_90', (512, 'hotspot'), 789, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2084 ('sm_90', (512, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2095 ('sm_90', (512, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2096 ('sm_90', (512, 'hotspot'), 789, 'C', 'Tight') round 5 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2097 ('sm_90', (512, 'hotspot'), 789, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2099 ('sm_90', (512, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020699997548945248 row=0.00022965046809986234
- results.csv:2103 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_tight') round 1 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2105 ('sm_90', (512, 'concentrated'), 123, 'B', 'Persistent') round 1 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2121 ('sm_90', (512, 'concentrated'), 123, 'A', 'triton_matched') round 1 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2125 ('sm_90', (512, 'concentrated'), 123, 'B', 'triton_matched') round 1 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2127 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_static') round 1 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2132 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_static') round 2 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2148 ('sm_90', (512, 'concentrated'), 123, 'A', 'triton_matched') round 2 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2151 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_tight') round 2 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2152 ('sm_90', (512, 'concentrated'), 123, 'B', 'Persistent') round 2 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2154 ('sm_90', (512, 'concentrated'), 123, 'B', 'triton_matched') round 2 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2165 ('sm_90', (512, 'concentrated'), 123, 'A', 'triton_matched') round 3 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2169 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_static') round 3 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2172 ('sm_90', (512, 'concentrated'), 123, 'B', 'Persistent') round 3 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2181 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_tight') round 3 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2185 ('sm_90', (512, 'concentrated'), 123, 'B', 'triton_matched') round 3 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2199 ('sm_90', (512, 'concentrated'), 123, 'B', 'Persistent') round 4 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2201 ('sm_90', (512, 'concentrated'), 123, 'B', 'triton_matched') round 4 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2202 ('sm_90', (512, 'concentrated'), 123, 'A', 'triton_matched') round 4 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2204 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_tight') round 4 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2205 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_static') round 4 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2218 ('sm_90', (512, 'concentrated'), 123, 'B', 'triton_matched') round 5 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2222 ('sm_90', (512, 'concentrated'), 123, 'A', 'triton_matched') round 5 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2226 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_static') round 5 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2229 ('sm_90', (512, 'concentrated'), 123, 'B', 'Persistent') round 5 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2230 ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_tight') round 5 pass_gate=False rel=0.0002069201582344249 row=0.0002234366984339431
- results.csv:2248 ('sm_90', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 1 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2250 ('sm_90', (512, 'concentrated'), 456, 'A', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2255 ('sm_90', (512, 'concentrated'), 456, 'B', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2271 ('sm_90', (512, 'concentrated'), 456, 'A', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2289 ('sm_90', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 2 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2290 ('sm_90', (512, 'concentrated'), 456, 'B', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2315 ('sm_90', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 3 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2318 ('sm_90', (512, 'concentrated'), 456, 'A', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2319 ('sm_90', (512, 'concentrated'), 456, 'B', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2327 ('sm_90', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 4 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2337 ('sm_90', (512, 'concentrated'), 456, 'B', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2348 ('sm_90', (512, 'concentrated'), 456, 'A', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2359 ('sm_90', (512, 'concentrated'), 456, 'A', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2365 ('sm_90', (512, 'concentrated'), 456, 'B', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2381 ('sm_90', (512, 'concentrated'), 456, 'C', 'torch.bmm') round 5 pass_gate=False rel=0.00020696544379461557 row=0.00022170570446178317
- results.csv:2386 ('sm_90', (512, 'concentrated'), 789, 'A', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2392 ('sm_90', (512, 'concentrated'), 789, 'B', 'triton_matched') round 1 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2393 ('sm_90', (512, 'concentrated'), 789, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2415 ('sm_90', (512, 'concentrated'), 789, 'A', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2419 ('sm_90', (512, 'concentrated'), 789, 'B', 'triton_matched') round 2 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2435 ('sm_90', (512, 'concentrated'), 789, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2448 ('sm_90', (512, 'concentrated'), 789, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2449 ('sm_90', (512, 'concentrated'), 789, 'A', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2460 ('sm_90', (512, 'concentrated'), 789, 'B', 'triton_matched') round 3 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2471 ('sm_90', (512, 'concentrated'), 789, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2473 ('sm_90', (512, 'concentrated'), 789, 'A', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2491 ('sm_90', (512, 'concentrated'), 789, 'B', 'triton_matched') round 4 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2504 ('sm_90', (512, 'concentrated'), 789, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2505 ('sm_90', (512, 'concentrated'), 789, 'A', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2514 ('sm_90', (512, 'concentrated'), 789, 'B', 'triton_matched') round 5 pass_gate=False rel=0.00020699482411146164 row=0.00022965046809986234
- results.csv:2524 ('sm_90', (4096, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2525 ('sm_90', (4096, 'balanced'), 123, 'B', 'Persistent') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2528 ('sm_90', (4096, 'balanced'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2529 ('sm_90', (4096, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2538 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2542 ('sm_90', (4096, 'balanced'), 123, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2544 ('sm_90', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2547 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_static') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2548 ('sm_90', (4096, 'balanced'), 123, 'A', 'Persistent') round 1 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2550 ('sm_90', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2551 ('sm_90', (4096, 'balanced'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2552 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_static') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2553 ('sm_90', (4096, 'balanced'), 123, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2563 ('sm_90', (4096, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2564 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2567 ('sm_90', (4096, 'balanced'), 123, 'A', 'Persistent') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2572 ('sm_90', (4096, 'balanced'), 123, 'B', 'Persistent') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2577 ('sm_90', (4096, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2579 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2580 ('sm_90', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2581 ('sm_90', (4096, 'balanced'), 123, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2589 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_static') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2592 ('sm_90', (4096, 'balanced'), 123, 'B', 'Persistent') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2593 ('sm_90', (4096, 'balanced'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2595 ('sm_90', (4096, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2600 ('sm_90', (4096, 'balanced'), 123, 'A', 'Persistent') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2602 ('sm_90', (4096, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2606 ('sm_90', (4096, 'balanced'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2609 ('sm_90', (4096, 'balanced'), 123, 'A', 'Persistent') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2610 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2613 ('sm_90', (4096, 'balanced'), 123, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2618 ('sm_90', (4096, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2619 ('sm_90', (4096, 'balanced'), 123, 'B', 'Persistent') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2625 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_static') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2626 ('sm_90', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2631 ('sm_90', (4096, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2637 ('sm_90', (4096, 'balanced'), 123, 'A', 'Persistent') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2640 ('sm_90', (4096, 'balanced'), 123, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2646 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_static') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2647 ('sm_90', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2649 ('sm_90', (4096, 'balanced'), 123, 'B', 'Persistent') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2655 ('sm_90', (4096, 'balanced'), 123, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2656 ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2657 ('sm_90', (4096, 'balanced'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2661 ('sm_90', (4096, 'balanced'), 123, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002070307091344148 row=0.00022977810294833034
- results.csv:2662 ('sm_90', (4096, 'balanced'), 456, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2663 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2669 ('sm_90', (4096, 'balanced'), 456, 'A', 'Persistent') round 1 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2674 ('sm_90', (4096, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2676 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2679 ('sm_90', (4096, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2684 ('sm_90', (4096, 'balanced'), 456, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2698 ('sm_90', (4096, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2699 ('sm_90', (4096, 'balanced'), 456, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2705 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2706 ('sm_90', (4096, 'balanced'), 456, 'A', 'Persistent') round 2 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2713 ('sm_90', (4096, 'balanced'), 456, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2715 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2716 ('sm_90', (4096, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2726 ('sm_90', (4096, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2727 ('sm_90', (4096, 'balanced'), 456, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2729 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2732 ('sm_90', (4096, 'balanced'), 456, 'A', 'Persistent') round 3 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2741 ('sm_90', (4096, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2744 ('sm_90', (4096, 'balanced'), 456, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2745 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2751 ('sm_90', (4096, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2756 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2762 ('sm_90', (4096, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2763 ('sm_90', (4096, 'balanced'), 456, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2770 ('sm_90', (4096, 'balanced'), 456, 'A', 'Persistent') round 4 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2771 ('sm_90', (4096, 'balanced'), 456, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2773 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2775 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2783 ('sm_90', (4096, 'balanced'), 456, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2788 ('sm_90', (4096, 'balanced'), 456, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2791 ('sm_90', (4096, 'balanced'), 456, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2792 ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2794 ('sm_90', (4096, 'balanced'), 456, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2797 ('sm_90', (4096, 'balanced'), 456, 'A', 'Persistent') round 5 pass_gate=False rel=0.00020703300833702087 row=0.00022765269386582077
- results.csv:2813 ('sm_90', (4096, 'balanced'), 789, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2814 ('sm_90', (4096, 'balanced'), 789, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2821 ('sm_90', (4096, 'balanced'), 789, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2825 ('sm_90', (4096, 'balanced'), 789, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002069786423817277 row=0.00022611729218624532
- results.csv:2836 ('sm_90', (4096, 'balanced'), 789, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2853 ('sm_90', (4096, 'balanced'), 789, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002069786423817277 row=0.00022611729218624532
- results.csv:2855 ('sm_90', (4096, 'balanced'), 789, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2857 ('sm_90', (4096, 'balanced'), 789, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2868 ('sm_90', (4096, 'balanced'), 789, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2870 ('sm_90', (4096, 'balanced'), 789, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002069786423817277 row=0.00022611729218624532
- results.csv:2873 ('sm_90', (4096, 'balanced'), 789, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2874 ('sm_90', (4096, 'balanced'), 789, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2891 ('sm_90', (4096, 'balanced'), 789, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2906 ('sm_90', (4096, 'balanced'), 789, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002069786423817277 row=0.00022611729218624532
- results.csv:2910 ('sm_90', (4096, 'balanced'), 789, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2913 ('sm_90', (4096, 'balanced'), 789, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2921 ('sm_90', (4096, 'balanced'), 789, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2924 ('sm_90', (4096, 'balanced'), 789, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2935 ('sm_90', (4096, 'balanced'), 789, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002069786423817277 row=0.00022611729218624532
- results.csv:2939 ('sm_90', (4096, 'balanced'), 789, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020697862782981247 row=0.00022611729218624532
- results.csv:2943 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_tight') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2944 ('sm_90', (4096, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2948 ('sm_90', (4096, 'hotspot'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2949 ('sm_90', (4096, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2958 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2961 ('sm_90', (4096, 'hotspot'), 123, 'A', 'triton_matched') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2962 ('sm_90', (4096, 'hotspot'), 123, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2964 ('sm_90', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2965 ('sm_90', (4096, 'hotspot'), 123, 'B', 'triton_matched') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2967 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_static') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2968 ('sm_90', (4096, 'hotspot'), 123, 'A', 'Persistent') round 1 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2970 ('sm_90', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2971 ('sm_90', (4096, 'hotspot'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2972 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_static') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2973 ('sm_90', (4096, 'hotspot'), 123, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2983 ('sm_90', (4096, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2984 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2987 ('sm_90', (4096, 'hotspot'), 123, 'A', 'Persistent') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2988 ('sm_90', (4096, 'hotspot'), 123, 'A', 'triton_matched') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2991 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_tight') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2994 ('sm_90', (4096, 'hotspot'), 123, 'B', 'triton_matched') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2997 ('sm_90', (4096, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:2999 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3000 ('sm_90', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3001 ('sm_90', (4096, 'hotspot'), 123, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3005 ('sm_90', (4096, 'hotspot'), 123, 'A', 'triton_matched') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3009 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_static') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3013 ('sm_90', (4096, 'hotspot'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3015 ('sm_90', (4096, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3020 ('sm_90', (4096, 'hotspot'), 123, 'A', 'Persistent') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3021 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_tight') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3022 ('sm_90', (4096, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3025 ('sm_90', (4096, 'hotspot'), 123, 'B', 'triton_matched') round 3 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3026 ('sm_90', (4096, 'hotspot'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3029 ('sm_90', (4096, 'hotspot'), 123, 'A', 'Persistent') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3030 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3033 ('sm_90', (4096, 'hotspot'), 123, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3038 ('sm_90', (4096, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3041 ('sm_90', (4096, 'hotspot'), 123, 'B', 'triton_matched') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3042 ('sm_90', (4096, 'hotspot'), 123, 'A', 'triton_matched') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3044 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_tight') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3045 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_static') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3046 ('sm_90', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3051 ('sm_90', (4096, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3057 ('sm_90', (4096, 'hotspot'), 123, 'A', 'Persistent') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3058 ('sm_90', (4096, 'hotspot'), 123, 'B', 'triton_matched') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3060 ('sm_90', (4096, 'hotspot'), 123, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3062 ('sm_90', (4096, 'hotspot'), 123, 'A', 'triton_matched') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3066 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_static') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3067 ('sm_90', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3070 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_tight') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3075 ('sm_90', (4096, 'hotspot'), 123, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3076 ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3077 ('sm_90', (4096, 'hotspot'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3081 ('sm_90', (4096, 'hotspot'), 123, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002070216869469732 row=0.00022529374109581113
- results.csv:3082 ('sm_90', (4096, 'hotspot'), 456, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3083 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3089 ('sm_90', (4096, 'hotspot'), 456, 'A', 'Persistent') round 1 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3094 ('sm_90', (4096, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3096 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3099 ('sm_90', (4096, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3102 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3105 ('sm_90', (4096, 'hotspot'), 456, 'A', 'triton_matched') round 1 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3106 ('sm_90', (4096, 'hotspot'), 456, 'B', 'triton_matched') round 1 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3107 ('sm_90', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3112 ('sm_90', (4096, 'hotspot'), 456, 'A', 'triton_matched') round 2 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3115 ('sm_90', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3118 ('sm_90', (4096, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3119 ('sm_90', (4096, 'hotspot'), 456, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3125 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3126 ('sm_90', (4096, 'hotspot'), 456, 'A', 'Persistent') round 2 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3128 ('sm_90', (4096, 'hotspot'), 456, 'B', 'triton_matched') round 2 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3131 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3135 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3136 ('sm_90', (4096, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3138 ('sm_90', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3142 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3145 ('sm_90', (4096, 'hotspot'), 456, 'A', 'triton_matched') round 3 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3146 ('sm_90', (4096, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3147 ('sm_90', (4096, 'hotspot'), 456, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3149 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3152 ('sm_90', (4096, 'hotspot'), 456, 'A', 'Persistent') round 3 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3161 ('sm_90', (4096, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3162 ('sm_90', (4096, 'hotspot'), 456, 'B', 'triton_matched') round 3 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3165 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3166 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3170 ('sm_90', (4096, 'hotspot'), 456, 'B', 'triton_matched') round 4 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3171 ('sm_90', (4096, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3173 ('sm_90', (4096, 'hotspot'), 456, 'A', 'triton_matched') round 4 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3176 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3182 ('sm_90', (4096, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3186 ('sm_90', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3190 ('sm_90', (4096, 'hotspot'), 456, 'A', 'Persistent') round 4 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3191 ('sm_90', (4096, 'hotspot'), 456, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3193 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3194 ('sm_90', (4096, 'hotspot'), 456, 'A', 'triton_matched') round 5 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3195 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3201 ('sm_90', (4096, 'hotspot'), 456, 'B', 'triton_matched') round 5 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3203 ('sm_90', (4096, 'hotspot'), 456, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3206 ('sm_90', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3208 ('sm_90', (4096, 'hotspot'), 456, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3212 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3213 ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3214 ('sm_90', (4096, 'hotspot'), 456, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.0002070770424325019 row=0.0002253124985145405
- results.csv:3217 ('sm_90', (4096, 'hotspot'), 456, 'A', 'Persistent') round 5 pass_gate=False rel=0.00020707702788058668 row=0.0002253124985145405
- results.csv:3229 ('sm_90', (4096, 'hotspot'), 789, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3232 ('sm_90', (4096, 'hotspot'), 789, 'B', 'triton_matched') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3233 ('sm_90', (4096, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3234 ('sm_90', (4096, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3236 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch.bmm') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3239 ('sm_90', (4096, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3241 ('sm_90', (4096, 'hotspot'), 789, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3243 ('sm_90', (4096, 'hotspot'), 789, 'A', 'triton_matched') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3245 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3256 ('sm_90', (4096, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3259 ('sm_90', (4096, 'hotspot'), 789, 'B', 'triton_matched') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3261 ('sm_90', (4096, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3263 ('sm_90', (4096, 'hotspot'), 789, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3266 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch.bmm') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3271 ('sm_90', (4096, 'hotspot'), 789, 'A', 'triton_matched') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3273 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3275 ('sm_90', (4096, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3277 ('sm_90', (4096, 'hotspot'), 789, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3283 ('sm_90', (4096, 'hotspot'), 789, 'A', 'triton_matched') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3288 ('sm_90', (4096, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3290 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3292 ('sm_90', (4096, 'hotspot'), 789, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3293 ('sm_90', (4096, 'hotspot'), 789, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3294 ('sm_90', (4096, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3297 ('sm_90', (4096, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3300 ('sm_90', (4096, 'hotspot'), 789, 'B', 'triton_matched') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3302 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch.bmm') round 3 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3307 ('sm_90', (4096, 'hotspot'), 789, 'A', 'triton_matched') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3311 ('sm_90', (4096, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3314 ('sm_90', (4096, 'hotspot'), 789, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3322 ('sm_90', (4096, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3323 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch.bmm') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3326 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3330 ('sm_90', (4096, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3331 ('sm_90', (4096, 'hotspot'), 789, 'B', 'triton_matched') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3333 ('sm_90', (4096, 'hotspot'), 789, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3335 ('sm_90', (4096, 'hotspot'), 789, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3336 ('sm_90', (4096, 'hotspot'), 789, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3341 ('sm_90', (4096, 'hotspot'), 789, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3342 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch.bmm') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3344 ('sm_90', (4096, 'hotspot'), 789, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3352 ('sm_90', (4096, 'hotspot'), 789, 'A', 'triton_matched') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3354 ('sm_90', (4096, 'hotspot'), 789, 'B', 'triton_matched') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3355 ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3359 ('sm_90', (4096, 'hotspot'), 789, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020695655257441103 row=0.00022548109700437635
- results.csv:3364 ('sm_90', (4096, 'concentrated'), 123, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3368 ('sm_90', (4096, 'concentrated'), 123, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3369 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3373 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_tight') round 1 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3378 ('sm_90', (4096, 'concentrated'), 123, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3384 ('sm_90', (4096, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3386 ('sm_90', (4096, 'concentrated'), 123, 'C', 'torch.mm') round 1 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3390 ('sm_90', (4096, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3391 ('sm_90', (4096, 'concentrated'), 123, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3395 ('sm_90', (4096, 'concentrated'), 123, 'C', 'torch.mm') round 2 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3397 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_tight') round 2 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3403 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3404 ('sm_90', (4096, 'concentrated'), 123, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3417 ('sm_90', (4096, 'concentrated'), 123, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3418 ('sm_90', (4096, 'concentrated'), 123, 'C', 'torch.mm') round 3 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3419 ('sm_90', (4096, 'concentrated'), 123, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3420 ('sm_90', (4096, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3427 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_tight') round 3 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3433 ('sm_90', (4096, 'concentrated'), 123, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3435 ('sm_90', (4096, 'concentrated'), 123, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3442 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3446 ('sm_90', (4096, 'concentrated'), 123, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3450 ('sm_90', (4096, 'concentrated'), 123, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3452 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_tight') round 4 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3458 ('sm_90', (4096, 'concentrated'), 123, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3466 ('sm_90', (4096, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3469 ('sm_90', (4096, 'concentrated'), 123, 'C', 'torch.mm') round 4 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3471 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3487 ('sm_90', (4096, 'concentrated'), 123, 'B', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3493 ('sm_90', (4096, 'concentrated'), 123, 'C', 'torch.mm') round 5 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3494 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_tight') round 5 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3495 ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3496 ('sm_90', (4096, 'concentrated'), 123, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3497 ('sm_90', (4096, 'concentrated'), 123, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3501 ('sm_90', (4096, 'concentrated'), 123, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020705757196992636 row=0.000228224802413024
- results.csv:3503 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_static') round 1 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3516 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3519 ('sm_90', (4096, 'concentrated'), 456, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3524 ('sm_90', (4096, 'concentrated'), 456, 'C', 'Persistent') round 1 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3529 ('sm_90', (4096, 'concentrated'), 456, 'C', 'triton_tuned') round 1 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3540 ('sm_90', (4096, 'concentrated'), 456, 'C', 'triton_tuned') round 2 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3545 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3553 ('sm_90', (4096, 'concentrated'), 456, 'C', 'Persistent') round 2 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3555 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_static') round 2 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3556 ('sm_90', (4096, 'concentrated'), 456, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3564 ('sm_90', (4096, 'concentrated'), 456, 'C', 'triton_tuned') round 3 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3569 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_static') round 3 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3581 ('sm_90', (4096, 'concentrated'), 456, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3584 ('sm_90', (4096, 'concentrated'), 456, 'C', 'Persistent') round 3 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3585 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3588 ('sm_90', (4096, 'concentrated'), 456, 'C', 'triton_tuned') round 4 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3591 ('sm_90', (4096, 'concentrated'), 456, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3596 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_static') round 4 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3603 ('sm_90', (4096, 'concentrated'), 456, 'C', 'Persistent') round 4 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3613 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3615 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_static') round 5 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3628 ('sm_90', (4096, 'concentrated'), 456, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3631 ('sm_90', (4096, 'concentrated'), 456, 'C', 'Persistent') round 5 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3632 ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3639 ('sm_90', (4096, 'concentrated'), 456, 'C', 'triton_tuned') round 5 pass_gate=False rel=0.00020702503388747573 row=0.00022782037558499724
- results.csv:3649 ('sm_90', (4096, 'concentrated'), 789, 'A', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3654 ('sm_90', (4096, 'concentrated'), 789, 'B', 'cuda_v2_persistent') round 1 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3661 ('sm_90', (4096, 'concentrated'), 789, 'B', 'Persistent') round 1 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3665 ('sm_90', (4096, 'concentrated'), 789, 'C', 'torch_grouped_mm') round 1 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3676 ('sm_90', (4096, 'concentrated'), 789, 'B', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3683 ('sm_90', (4096, 'concentrated'), 789, 'A', 'cuda_v2_persistent') round 2 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3693 ('sm_90', (4096, 'concentrated'), 789, 'C', 'torch_grouped_mm') round 2 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3697 ('sm_90', (4096, 'concentrated'), 789, 'B', 'Persistent') round 2 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3710 ('sm_90', (4096, 'concentrated'), 789, 'C', 'torch_grouped_mm') round 3 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3712 ('sm_90', (4096, 'concentrated'), 789, 'A', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3713 ('sm_90', (4096, 'concentrated'), 789, 'B', 'Persistent') round 3 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3714 ('sm_90', (4096, 'concentrated'), 789, 'B', 'cuda_v2_persistent') round 3 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3734 ('sm_90', (4096, 'concentrated'), 789, 'A', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3746 ('sm_90', (4096, 'concentrated'), 789, 'C', 'torch_grouped_mm') round 4 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3750 ('sm_90', (4096, 'concentrated'), 789, 'B', 'cuda_v2_persistent') round 4 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3753 ('sm_90', (4096, 'concentrated'), 789, 'B', 'Persistent') round 4 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3756 ('sm_90', (4096, 'concentrated'), 789, 'A', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3761 ('sm_90', (4096, 'concentrated'), 789, 'B', 'Persistent') round 5 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3775 ('sm_90', (4096, 'concentrated'), 789, 'C', 'torch_grouped_mm') round 5 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078
- results.csv:3779 ('sm_90', (4096, 'concentrated'), 789, 'B', 'cuda_v2_persistent') round 5 pass_gate=False rel=0.00020701592438854277 row=0.00022671885380987078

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
- ('sm_90', (32, 'balanced'), 123, 'A', 'Persistent') CV 6.61939548%
- ('sm_90', (32, 'balanced'), 123, 'A', 'Tight') CV 6.9827792%
- ('sm_90', (32, 'balanced'), 123, 'B', 'Persistent') CV 5.26665149%
- ('sm_90', (32, 'balanced'), 123, 'B', 'Tight') CV 5.62983384%
- ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_persistent') CV 5.26518634%
- ('sm_90', (32, 'balanced'), 456, 'B', 'cuda_v2_tight') CV 7.53376924%
- ('sm_90', (32, 'balanced'), 456, 'B', 'torch_grouped_mm') CV 22.5733898%
- ('sm_90', (32, 'balanced'), 456, 'C', 'Static') CV 18.6152057%
- ('sm_90', (32, 'balanced'), 456, 'C', 'Tight') CV 9.52979856%
- ('sm_90', (32, 'balanced'), 789, 'B', 'Persistent') CV 5.91177616%
- ('sm_90', (32, 'balanced'), 789, 'B', 'Static') CV 6.1203431%
- ('sm_90', (32, 'balanced'), 789, 'B', 'torch_grouped_mm') CV 5.19536631%
- ('sm_90', (32, 'balanced'), 789, 'C', 'Static') CV 7.52088759%
- ('sm_90', (32, 'hotspot'), 123, 'A', 'Persistent') CV 5.4280714%
- ('sm_90', (32, 'hotspot'), 123, 'A', 'cuda_v2_persistent') CV 5.56359996%
- ('sm_90', (32, 'hotspot'), 123, 'B', 'Persistent') CV 5.75547739%
- ('sm_90', (32, 'hotspot'), 456, 'A', 'cuda_v2_persistent') CV 6.94037595%
- ('sm_90', (32, 'hotspot'), 456, 'B', 'cuda_v2_persistent') CV 5.32102178%
- ('sm_90', (512, 'balanced'), 123, 'A', 'Persistent') CV 8.5663163%
- ('sm_90', (512, 'balanced'), 123, 'A', 'cuda_v2_persistent') CV 5.48911923%
- ('sm_90', (512, 'balanced'), 123, 'B', 'Persistent') CV 6.02718198%
- ('sm_90', (512, 'balanced'), 123, 'B', 'cuda_v2_persistent') CV 6.81808056%
- ('sm_90', (512, 'balanced'), 123, 'B', 'torch_grouped_mm') CV 11.1583351%
- ('sm_90', (512, 'balanced'), 123, 'C', 'Persistent') CV 5.36837205%
- ('sm_90', (512, 'balanced'), 123, 'C', 'cuda_v2_persistent') CV 8.11880019%
- ('sm_90', (512, 'balanced'), 456, 'A', 'cuda_v2_persistent') CV 5.61151326%
- ('sm_90', (512, 'balanced'), 456, 'B', 'cuda_v2_persistent') CV 5.51604787%
- ('sm_90', (512, 'balanced'), 456, 'B', 'torch_grouped_mm') CV 5.1617557%
- ('sm_90', (512, 'balanced'), 456, 'C', 'Static') CV 6.54858363%
- ('sm_90', (512, 'balanced'), 456, 'C', 'Tight') CV 5.51489122%
- ('sm_90', (512, 'balanced'), 456, 'C', 'cuda_v2_static') CV 5.1205326%
- ('sm_90', (512, 'balanced'), 456, 'C', 'torch_grouped_mm') CV 6.4025084%
- ('sm_90', (512, 'balanced'), 789, 'A', 'Persistent') CV 6.54919683%
- ('sm_90', (512, 'balanced'), 789, 'A', 'cuda_v2_persistent') CV 5.1580957%
- ('sm_90', (512, 'balanced'), 789, 'B', 'Persistent') CV 7.62217855%
- ('sm_90', (512, 'balanced'), 789, 'B', 'torch_grouped_mm') CV 6.60030285%
- ('sm_90', (512, 'balanced'), 789, 'C', 'Persistent') CV 6.20080057%
- ('sm_90', (512, 'balanced'), 789, 'C', 'Tight') CV 6.0156363%
- ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_persistent') CV 5.18791644%
- ('sm_90', (512, 'balanced'), 789, 'C', 'cuda_v2_tight') CV 10.9682554%
- ('sm_90', (512, 'balanced'), 789, 'C', 'torch_grouped_mm') CV 5.73699045%
- ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_static') CV 11.8252207%
- ('sm_90', (512, 'concentrated'), 123, 'A', 'cuda_v2_tight') CV 5.73766911%
- ('sm_90', (512, 'concentrated'), 123, 'A', 'triton_matched') CV 9.01729152%
- ('sm_90', (512, 'concentrated'), 123, 'B', 'Persistent') CV 8.28864422%
- ('sm_90', (512, 'concentrated'), 123, 'B', 'triton_matched') CV 5.93168671%
- ('sm_90', (512, 'concentrated'), 456, 'A', 'cuda_v2_static') CV 8.81823622%
- ('sm_90', (512, 'concentrated'), 456, 'B', 'cuda_v2_tight') CV 6.85330369%
- ('sm_90', (512, 'concentrated'), 456, 'C', 'torch.bmm') CV 6.29867113%
- ('sm_90', (512, 'concentrated'), 789, 'A', 'cuda_v2_static') CV 5.8528097%
- ('sm_90', (512, 'concentrated'), 789, 'B', 'torch_grouped_mm') CV 6.70076889%
- ('sm_90', (512, 'concentrated'), 789, 'B', 'triton_matched') CV 5.28596884%
- ('sm_90', (512, 'hotspot'), 123, 'A', 'Persistent') CV 7.8935933%
- ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_persistent') CV 5.44698408%
- ('sm_90', (512, 'hotspot'), 123, 'A', 'cuda_v2_static') CV 5.4751883%
- ('sm_90', (512, 'hotspot'), 123, 'B', 'Persistent') CV 6.84899701%
- ('sm_90', (512, 'hotspot'), 123, 'B', 'cuda_v2_persistent') CV 6.64714386%
- ('sm_90', (512, 'hotspot'), 123, 'B', 'torch_grouped_mm') CV 11.201552%
- ('sm_90', (512, 'hotspot'), 123, 'C', 'Persistent') CV 5.76347067%
- ('sm_90', (512, 'hotspot'), 123, 'C', 'Static') CV 5.02870976%
- ('sm_90', (512, 'hotspot'), 123, 'C', 'cuda_v2_persistent') CV 6.3206975%
- ('sm_90', (512, 'hotspot'), 456, 'A', 'Persistent') CV 9.44643438%
- ('sm_90', (512, 'hotspot'), 456, 'A', 'cuda_v2_persistent') CV 8.60979359%
- ('sm_90', (512, 'hotspot'), 456, 'A', 'triton_tuned') CV 5.2347433%
- ('sm_90', (512, 'hotspot'), 456, 'B', 'Persistent') CV 7.53669953%
- ('sm_90', (512, 'hotspot'), 456, 'B', 'Static') CV 5.0126362%
- ('sm_90', (512, 'hotspot'), 456, 'B', 'cuda_v2_persistent') CV 5.52428112%
- ('sm_90', (512, 'hotspot'), 456, 'B', 'torch_grouped_mm') CV 5.25912848%
- ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_persistent') CV 6.63330068%
- ('sm_90', (512, 'hotspot'), 456, 'C', 'cuda_v2_static') CV 5.84615361%
- ('sm_90', (512, 'hotspot'), 789, 'A', 'Persistent') CV 9.51473916%
- ('sm_90', (512, 'hotspot'), 789, 'B', 'Persistent') CV 9.17996044%
- ('sm_90', (512, 'hotspot'), 789, 'B', 'cuda_v2_persistent') CV 7.04569932%
- ('sm_90', (512, 'hotspot'), 789, 'B', 'torch_grouped_mm') CV 6.18205542%
- ('sm_90', (512, 'hotspot'), 789, 'C', 'Persistent') CV 6.06791971%
- ('sm_90', (512, 'hotspot'), 789, 'C', 'Tight') CV 7.62593567%
- ('sm_90', (512, 'hotspot'), 789, 'C', 'torch_grouped_mm') CV 6.17782161%
- ('sm_90', (4096, 'balanced'), 123, 'A', 'Persistent') CV 8.74924017%
- ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_persistent') CV 7.16532906%
- ('sm_90', (4096, 'balanced'), 123, 'A', 'cuda_v2_static') CV 6.75861253%
- ('sm_90', (4096, 'balanced'), 123, 'B', 'Persistent') CV 5.14476347%
- ('sm_90', (4096, 'balanced'), 123, 'B', 'cuda_v2_persistent') CV 6.55790009%
- ('sm_90', (4096, 'balanced'), 123, 'B', 'torch_grouped_mm') CV 12.996578%
- ('sm_90', (4096, 'balanced'), 123, 'C', 'Persistent') CV 11.9998155%
- ('sm_90', (4096, 'balanced'), 123, 'C', 'cuda_v2_persistent') CV 7.40398549%
- ('sm_90', (4096, 'balanced'), 123, 'C', 'torch_grouped_mm') CV 6.97076137%
- ('sm_90', (4096, 'balanced'), 456, 'A', 'Persistent') CV 8.19802601%
- ('sm_90', (4096, 'balanced'), 456, 'A', 'cuda_v2_persistent') CV 10.6725682%
- ('sm_90', (4096, 'balanced'), 456, 'B', 'cuda_v2_persistent') CV 7.16503759%
- ('sm_90', (4096, 'balanced'), 456, 'C', 'Persistent') CV 7.09861984%
- ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_persistent') CV 9.69220412%
- ('sm_90', (4096, 'balanced'), 456, 'C', 'cuda_v2_static') CV 6.75629141%
- ('sm_90', (4096, 'balanced'), 456, 'C', 'torch_grouped_mm') CV 8.26041015%
- ('sm_90', (4096, 'balanced'), 789, 'B', 'Persistent') CV 6.9811662%
- ('sm_90', (4096, 'balanced'), 789, 'B', 'cuda_v2_persistent') CV 9.5467504%
- ('sm_90', (4096, 'balanced'), 789, 'B', 'torch_grouped_mm') CV 6.73367185%
- ('sm_90', (4096, 'balanced'), 789, 'C', 'torch_grouped_mm') CV 9.80362244%
- ('sm_90', (4096, 'concentrated'), 123, 'A', 'cuda_v2_persistent') CV 6.86097946%
- ('sm_90', (4096, 'concentrated'), 123, 'B', 'cuda_v2_persistent') CV 5.66620324%
- ('sm_90', (4096, 'concentrated'), 123, 'B', 'torch_grouped_mm') CV 6.03487302%
- ('sm_90', (4096, 'concentrated'), 123, 'C', 'Persistent') CV 5.95153699%
- ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_persistent') CV 5.50408119%
- ('sm_90', (4096, 'concentrated'), 123, 'C', 'cuda_v2_tight') CV 5.58021153%
- ('sm_90', (4096, 'concentrated'), 123, 'C', 'torch.mm') CV 5.74806851%
- ('sm_90', (4096, 'concentrated'), 456, 'A', 'cuda_v2_persistent') CV 8.88348549%
- ('sm_90', (4096, 'concentrated'), 456, 'C', 'Persistent') CV 5.00960184%
- ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_persistent') CV 8.06156752%
- ('sm_90', (4096, 'concentrated'), 456, 'C', 'cuda_v2_static') CV 5.56010749%
- ('sm_90', (4096, 'concentrated'), 456, 'C', 'triton_tuned') CV 6.18668694%
- ('sm_90', (4096, 'concentrated'), 789, 'A', 'cuda_v2_persistent') CV 7.21634317%
- ('sm_90', (4096, 'concentrated'), 789, 'B', 'Persistent') CV 6.06605966%
- ('sm_90', (4096, 'concentrated'), 789, 'B', 'cuda_v2_persistent') CV 8.58613434%
- ('sm_90', (4096, 'concentrated'), 789, 'C', 'torch_grouped_mm') CV 5.98793562%
- ('sm_90', (4096, 'hotspot'), 123, 'A', 'Persistent') CV 12.6685828%
- ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_persistent') CV 7.27176423%
- ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_static') CV 7.75377133%
- ('sm_90', (4096, 'hotspot'), 123, 'A', 'cuda_v2_tight') CV 8.78585836%
- ('sm_90', (4096, 'hotspot'), 123, 'A', 'triton_matched') CV 6.36732626%
- ('sm_90', (4096, 'hotspot'), 123, 'B', 'cuda_v2_persistent') CV 6.11474978%
- ('sm_90', (4096, 'hotspot'), 123, 'B', 'torch_grouped_mm') CV 11.8632062%
- ('sm_90', (4096, 'hotspot'), 123, 'B', 'triton_matched') CV 6.19411104%
- ('sm_90', (4096, 'hotspot'), 123, 'C', 'Persistent') CV 8.1355487%
- ('sm_90', (4096, 'hotspot'), 123, 'C', 'cuda_v2_persistent') CV 6.93704484%
- ('sm_90', (4096, 'hotspot'), 123, 'C', 'torch_grouped_mm') CV 6.98069484%
- ('sm_90', (4096, 'hotspot'), 456, 'A', 'Persistent') CV 7.87808218%
- ('sm_90', (4096, 'hotspot'), 456, 'A', 'cuda_v2_persistent') CV 11.240418%
- ('sm_90', (4096, 'hotspot'), 456, 'A', 'triton_matched') CV 6.50918597%
- ('sm_90', (4096, 'hotspot'), 456, 'B', 'cuda_v2_persistent') CV 9.30400914%
- ('sm_90', (4096, 'hotspot'), 456, 'B', 'torch_grouped_mm') CV 8.68024306%
- ('sm_90', (4096, 'hotspot'), 456, 'B', 'triton_matched') CV 5.52114282%
- ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_persistent') CV 10.2697187%
- ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_static') CV 5.18356278%
- ('sm_90', (4096, 'hotspot'), 456, 'C', 'cuda_v2_tight') CV 5.62093197%
- ('sm_90', (4096, 'hotspot'), 456, 'C', 'torch_grouped_mm') CV 7.18550973%
- ('sm_90', (4096, 'hotspot'), 789, 'A', 'cuda_v2_persistent') CV 8.18816473%
- ('sm_90', (4096, 'hotspot'), 789, 'A', 'triton_matched') CV 8.00589122%
- ('sm_90', (4096, 'hotspot'), 789, 'B', 'Persistent') CV 5.83224833%
- ('sm_90', (4096, 'hotspot'), 789, 'B', 'cuda_v2_persistent') CV 10.7190523%
- ('sm_90', (4096, 'hotspot'), 789, 'B', 'torch_grouped_mm') CV 7.93322971%
- ('sm_90', (4096, 'hotspot'), 789, 'B', 'triton_matched') CV 6.07548857%
- ('sm_90', (4096, 'hotspot'), 789, 'C', 'cuda_v2_tight') CV 6.06127528%
- ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch.bmm') CV 5.04611808%
- ('sm_90', (4096, 'hotspot'), 789, 'C', 'torch_grouped_mm') CV 8.2202857%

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
|sm_90|T32_balanced|123|A|Persistent|5|6.6194|0.1981|3.7267|
|sm_90|T32_balanced|123|A|Static|5|3.2705|0.1484|4.9755|
|sm_90|T32_balanced|123|A|Tight|5|6.9828|0.1458|5.0624|
|sm_90|T32_balanced|123|A|cuda_v2_persistent|5|2.1528|0.1409|5.2405|
|sm_90|T32_balanced|123|A|cuda_v2_static|5|0.4556|0.1686|4.3793|
|sm_90|T32_balanced|123|A|cuda_v2_tight|5|1.8395|0.1673|4.4129|
|sm_90|T32_balanced|123|A|triton_matched|5|1.3300|0.1518|4.8630|
|sm_90|T32_balanced|123|A|triton_tuned|5|1.0991|0.1066|6.9267|
|sm_90|T32_balanced|123|B|Persistent|5|5.2667|0.2073|3.5617|
|sm_90|T32_balanced|123|B|Static|5|4.5785|0.1502|4.9157|
|sm_90|T32_balanced|123|B|Tight|5|5.6298|0.1484|4.9755|
|sm_90|T32_balanced|123|B|cuda_v2_persistent|5|4.8393|0.1491|4.9521|
|sm_90|T32_balanced|123|B|cuda_v2_static|5|1.1426|0.1712|4.3121|
|sm_90|T32_balanced|123|B|cuda_v2_tight|5|1.5189|0.1706|4.3277|
|sm_90|T32_balanced|123|B|torch_grouped_mm|5|4.2226|0.4527|1.6305|
|sm_90|T32_balanced|123|B|triton_matched|5|1.1554|0.1566|4.7151|
|sm_90|T32_balanced|123|B|triton_tuned|5|2.8750|0.1100|6.7123|
|sm_90|T32_balanced|123|C|Persistent|5|2.2775|0.3060|2.4125|
|sm_90|T32_balanced|123|C|Static|5|2.4148|0.2551|2.8937|
|sm_90|T32_balanced|123|C|Tight|5|0.8816|0.2548|2.8976|
|sm_90|T32_balanced|123|C|cuda_v2_persistent|5|2.9109|0.2535|2.9125|
|sm_90|T32_balanced|123|C|cuda_v2_static|5|0.4473|0.2665|2.7704|
|sm_90|T32_balanced|123|C|cuda_v2_tight|5|0.6073|0.2665|2.7697|
|sm_90|T32_balanced|123|C|torch.bmm|5|0.5080|0.9689|0.7619|
|sm_90|T32_balanced|123|C|torch.mm|5|0.2385|0.8969|0.8230|
|sm_90|T32_balanced|123|C|torch_grouped_mm|5|0.2612|0.5937|1.2434|
|sm_90|T32_balanced|123|C|triton_matched|5|1.1469|0.3002|2.4586|
|sm_90|T32_balanced|123|C|triton_tuned|5|1.6078|0.2581|2.8598|
|sm_90|T32_balanced|456|A|Persistent|5|4.4407|0.1937|3.8108|
|sm_90|T32_balanced|456|A|Static|5|2.0157|0.1402|5.2666|
|sm_90|T32_balanced|456|A|Tight|5|1.0352|0.1390|5.3099|
|sm_90|T32_balanced|456|A|cuda_v2_persistent|5|4.4846|0.1400|5.2719|
|sm_90|T32_balanced|456|A|cuda_v2_static|5|4.7675|0.1446|5.1051|
|sm_90|T32_balanced|456|A|cuda_v2_tight|5|0.3640|0.1420|5.1992|
|sm_90|T32_balanced|456|A|triton_matched|5|0.6979|0.1500|4.9202|
|sm_90|T32_balanced|456|A|triton_tuned|5|3.4555|0.1019|7.2444|
|sm_90|T32_balanced|456|B|Persistent|5|2.4484|0.1923|3.8392|
|sm_90|T32_balanced|456|B|Static|5|3.0517|0.1445|5.1098|
|sm_90|T32_balanced|456|B|Tight|5|2.1432|0.1426|5.1762|
|sm_90|T32_balanced|456|B|cuda_v2_persistent|5|5.2652|0.1465|5.0389|
|sm_90|T32_balanced|456|B|cuda_v2_static|5|3.7923|0.1474|5.0081|
|sm_90|T32_balanced|456|B|cuda_v2_tight|5|7.5338|0.1608|4.5907|
|sm_90|T32_balanced|456|B|torch_grouped_mm|5|22.5734|0.4297|1.7178|
|sm_90|T32_balanced|456|B|triton_matched|5|2.2227|0.1531|4.8207|
|sm_90|T32_balanced|456|B|triton_tuned|5|0.3496|0.1051|7.0217|
|sm_90|T32_balanced|456|C|Persistent|5|2.1890|0.3012|2.4509|
|sm_90|T32_balanced|456|C|Static|5|18.6152|0.2509|2.9416|
|sm_90|T32_balanced|456|C|Tight|5|9.5298|0.2462|2.9983|
|sm_90|T32_balanced|456|C|cuda_v2_persistent|5|3.2142|0.2550|2.8944|
|sm_90|T32_balanced|456|C|cuda_v2_static|5|3.2388|0.2511|2.9401|
|sm_90|T32_balanced|456|C|cuda_v2_tight|5|1.5969|0.2498|2.9549|
|sm_90|T32_balanced|456|C|torch.bmm|5|0.1644|0.9265|0.7968|
|sm_90|T32_balanced|456|C|torch.mm|5|0.8139|0.8466|0.8720|
|sm_90|T32_balanced|456|C|torch_grouped_mm|5|0.4011|0.5688|1.2979|
|sm_90|T32_balanced|456|C|triton_matched|5|0.9112|0.2982|2.4754|
|sm_90|T32_balanced|456|C|triton_tuned|5|4.8514|0.2573|2.8688|
|sm_90|T32_balanced|789|A|Persistent|5|3.8047|0.1979|3.7308|
|sm_90|T32_balanced|789|A|Static|5|4.2609|0.1476|5.0022|
|sm_90|T32_balanced|789|A|Tight|5|3.9207|0.1520|4.8580|
|sm_90|T32_balanced|789|A|cuda_v2_persistent|5|1.1419|0.1405|5.2540|
|sm_90|T32_balanced|789|A|cuda_v2_static|5|0.6328|0.1682|4.3899|
|sm_90|T32_balanced|789|A|cuda_v2_tight|5|0.7843|0.1680|4.3940|
|sm_90|T32_balanced|789|A|triton_matched|5|1.7585|0.1529|4.8286|
|sm_90|T32_balanced|789|A|triton_tuned|5|1.0608|0.1074|6.8723|
|sm_90|T32_balanced|789|B|Persistent|5|5.9118|0.1938|3.8094|
|sm_90|T32_balanced|789|B|Static|5|6.1203|0.1505|4.9038|
|sm_90|T32_balanced|789|B|Tight|5|3.0747|0.1470|5.0233|
|sm_90|T32_balanced|789|B|cuda_v2_persistent|5|2.5103|0.1443|5.1157|
|sm_90|T32_balanced|789|B|cuda_v2_static|5|2.1586|0.1711|4.3154|
|sm_90|T32_balanced|789|B|cuda_v2_tight|5|0.6512|0.1687|4.3754|
|sm_90|T32_balanced|789|B|torch_grouped_mm|5|5.1954|0.4501|1.6402|
|sm_90|T32_balanced|789|B|triton_matched|5|1.6701|0.1570|4.7030|
|sm_90|T32_balanced|789|B|triton_tuned|5|0.4373|0.1087|6.7900|
|sm_90|T32_balanced|789|C|Persistent|5|3.1919|0.2998|2.4620|
|sm_90|T32_balanced|789|C|Static|5|7.5209|0.2556|2.8876|
|sm_90|T32_balanced|789|C|Tight|5|2.6564|0.2612|2.8257|
|sm_90|T32_balanced|789|C|cuda_v2_persistent|5|2.2587|0.2631|2.8055|
|sm_90|T32_balanced|789|C|cuda_v2_static|5|0.6431|0.2656|2.7789|
|sm_90|T32_balanced|789|C|cuda_v2_tight|5|2.6299|0.2663|2.7717|
|sm_90|T32_balanced|789|C|torch.bmm|5|0.1194|0.9743|0.7576|
|sm_90|T32_balanced|789|C|torch.mm|5|0.3680|0.8978|0.8223|
|sm_90|T32_balanced|789|C|torch_grouped_mm|5|0.9773|0.5959|1.2389|
|sm_90|T32_balanced|789|C|triton_matched|5|0.5868|0.2991|2.4680|
|sm_90|T32_balanced|789|C|triton_tuned|5|1.2563|0.2575|2.8662|
|sm_90|T32_concentrated|123|A|Persistent|5|0.1705|0.0361|20.4449|
|sm_90|T32_concentrated|123|A|Static|5|0.4199|0.0464|15.9131|
|sm_90|T32_concentrated|123|A|Tight|5|0.7614|0.0295|25.0035|
|sm_90|T32_concentrated|123|A|cuda_v2_persistent|5|0.4906|0.0332|22.2486|
|sm_90|T32_concentrated|123|A|cuda_v2_static|5|0.5955|0.0531|13.8913|
|sm_90|T32_concentrated|123|A|cuda_v2_tight|5|0.7439|0.0347|21.2849|
|sm_90|T32_concentrated|123|A|triton_matched|5|0.3979|0.0365|20.2309|
|sm_90|T32_concentrated|123|A|triton_tuned|5|0.4565|0.0194|37.9948|
|sm_90|T32_concentrated|123|B|Persistent|5|0.5640|0.0387|19.0521|
|sm_90|T32_concentrated|123|B|Static|5|0.5695|0.0501|14.7264|
|sm_90|T32_concentrated|123|B|Tight|5|0.5823|0.0321|22.9818|
|sm_90|T32_concentrated|123|B|cuda_v2_persistent|5|0.9628|0.0358|20.6326|
|sm_90|T32_concentrated|123|B|cuda_v2_static|5|1.1285|0.0560|13.1870|
|sm_90|T32_concentrated|123|B|cuda_v2_tight|5|0.5163|0.0372|19.8175|
|sm_90|T32_concentrated|123|B|torch_grouped_mm|5|0.4630|0.1342|5.5024|
|sm_90|T32_concentrated|123|B|triton_matched|5|0.3675|0.0391|18.8954|
|sm_90|T32_concentrated|123|B|triton_tuned|5|0.3963|0.0267|27.6909|
|sm_90|T32_concentrated|123|C|Persistent|5|0.4963|0.1359|5.4334|
|sm_90|T32_concentrated|123|C|Static|5|0.9776|0.1452|5.0841|
|sm_90|T32_concentrated|123|C|Tight|5|0.5987|0.1282|5.7576|
|sm_90|T32_concentrated|123|C|cuda_v2_persistent|5|0.3552|0.1322|5.5834|
|sm_90|T32_concentrated|123|C|cuda_v2_static|5|0.3745|0.1513|4.8800|
|sm_90|T32_concentrated|123|C|cuda_v2_tight|5|0.4681|0.1337|5.5233|
|sm_90|T32_concentrated|123|C|torch.bmm|5|0.3060|0.3351|2.2032|
|sm_90|T32_concentrated|123|C|torch.mm|5|4.7679|0.2626|2.8107|
|sm_90|T32_concentrated|123|C|torch_grouped_mm|5|0.3328|0.2753|2.6816|
|sm_90|T32_concentrated|123|C|triton_matched|5|0.6337|0.1830|4.0335|
|sm_90|T32_concentrated|123|C|triton_tuned|5|0.4186|0.1650|4.4750|
|sm_90|T32_concentrated|456|A|Persistent|5|0.3175|0.0361|20.4402|
|sm_90|T32_concentrated|456|A|Static|5|0.7849|0.0456|16.1939|
|sm_90|T32_concentrated|456|A|Tight|5|0.1763|0.0295|25.0204|
|sm_90|T32_concentrated|456|A|cuda_v2_persistent|5|0.3249|0.0332|22.2615|
|sm_90|T32_concentrated|456|A|cuda_v2_static|5|0.6930|0.0515|14.3281|
|sm_90|T32_concentrated|456|A|cuda_v2_tight|5|0.1489|0.0347|21.2679|
|sm_90|T32_concentrated|456|A|triton_matched|5|0.5804|0.0408|18.0902|
|sm_90|T32_concentrated|456|A|triton_tuned|5|0.7393|0.0218|33.8736|
|sm_90|T32_concentrated|456|B|Persistent|5|0.1812|0.0386|19.1120|
|sm_90|T32_concentrated|456|B|Static|5|0.4880|0.0483|15.2988|
|sm_90|T32_concentrated|456|B|Tight|5|0.1859|0.0321|22.9638|
|sm_90|T32_concentrated|456|B|cuda_v2_persistent|5|0.7850|0.0357|20.7014|
|sm_90|T32_concentrated|456|B|cuda_v2_static|5|0.8751|0.0549|13.4560|
|sm_90|T32_concentrated|456|B|cuda_v2_tight|5|0.0876|0.0372|19.8619|
|sm_90|T32_concentrated|456|B|torch_grouped_mm|5|0.5850|0.1356|5.4458|
|sm_90|T32_concentrated|456|B|triton_matched|5|0.6494|0.0433|17.0430|
|sm_90|T32_concentrated|456|B|triton_tuned|5|0.9448|0.0267|27.6635|
|sm_90|T32_concentrated|456|C|Persistent|5|0.2126|0.1356|5.4421|
|sm_90|T32_concentrated|456|C|Static|5|0.4652|0.1443|5.1173|
|sm_90|T32_concentrated|456|C|Tight|5|0.3932|0.1273|5.7992|
|sm_90|T32_concentrated|456|C|cuda_v2_persistent|5|0.3378|0.1320|5.5918|
|sm_90|T32_concentrated|456|C|cuda_v2_static|5|0.4278|0.1508|4.8964|
|sm_90|T32_concentrated|456|C|cuda_v2_tight|5|0.4526|0.1333|5.5399|
|sm_90|T32_concentrated|456|C|torch.bmm|5|0.5317|0.3358|2.1983|
|sm_90|T32_concentrated|456|C|torch.mm|5|0.3380|0.2638|2.7984|
|sm_90|T32_concentrated|456|C|torch_grouped_mm|5|0.3576|0.2765|2.6699|
|sm_90|T32_concentrated|456|C|triton_matched|5|0.0929|0.1824|4.0469|
|sm_90|T32_concentrated|456|C|triton_tuned|5|0.7371|0.1648|4.4784|
|sm_90|T32_concentrated|789|A|Persistent|5|0.1885|0.0362|20.3842|
|sm_90|T32_concentrated|789|A|Static|5|0.3141|0.0462|15.9899|
|sm_90|T32_concentrated|789|A|Tight|5|0.1420|0.0295|24.9977|
|sm_90|T32_concentrated|789|A|cuda_v2_persistent|5|0.5418|0.0330|22.3633|
|sm_90|T32_concentrated|789|A|cuda_v2_static|5|0.5774|0.0524|14.0848|
|sm_90|T32_concentrated|789|A|cuda_v2_tight|5|0.1575|0.0346|21.3088|
|sm_90|T32_concentrated|789|A|triton_matched|5|0.3663|0.0399|18.5155|
|sm_90|T32_concentrated|789|A|triton_tuned|5|0.3233|0.0215|34.4066|
|sm_90|T32_concentrated|789|B|Persistent|5|0.1881|0.0387|19.0571|
|sm_90|T32_concentrated|789|B|Static|5|0.6698|0.0487|15.1582|
|sm_90|T32_concentrated|789|B|Tight|5|0.0829|0.0321|23.0035|
|sm_90|T32_concentrated|789|B|cuda_v2_persistent|5|0.6851|0.0355|20.7929|
|sm_90|T32_concentrated|789|B|cuda_v2_static|5|1.5238|0.0558|13.2370|
|sm_90|T32_concentrated|789|B|cuda_v2_tight|5|0.1921|0.0372|19.8682|
|sm_90|T32_concentrated|789|B|torch_grouped_mm|5|0.1628|0.1342|5.4996|
|sm_90|T32_concentrated|789|B|triton_matched|5|0.4888|0.0426|17.3178|
|sm_90|T32_concentrated|789|B|triton_tuned|5|0.1526|0.0268|27.5097|
|sm_90|T32_concentrated|789|C|Persistent|5|0.3133|0.1343|5.4978|
|sm_90|T32_concentrated|789|C|Static|5|0.3371|0.1441|5.1212|
|sm_90|T32_concentrated|789|C|Tight|5|4.4272|0.1266|5.8331|
|sm_90|T32_concentrated|789|C|cuda_v2_persistent|5|0.3136|0.1311|5.6296|
|sm_90|T32_concentrated|789|C|cuda_v2_static|5|0.4527|0.1505|4.9044|
|sm_90|T32_concentrated|789|C|cuda_v2_tight|5|0.1530|0.1329|5.5559|
|sm_90|T32_concentrated|789|C|torch.bmm|5|0.6239|0.3342|2.2089|
|sm_90|T32_concentrated|789|C|torch.mm|5|0.2616|0.2619|2.8191|
|sm_90|T32_concentrated|789|C|torch_grouped_mm|5|0.2746|0.2751|2.6837|
|sm_90|T32_concentrated|789|C|triton_matched|5|0.4192|0.1806|4.0873|
|sm_90|T32_concentrated|789|C|triton_tuned|5|0.9724|0.1644|4.4909|
|sm_90|T32_hotspot|123|A|Persistent|5|5.4281|0.1181|6.2500|
|sm_90|T32_hotspot|123|A|Static|5|1.3426|0.1114|6.6253|
|sm_90|T32_hotspot|123|A|Tight|5|2.7854|0.1147|6.4348|
|sm_90|T32_hotspot|123|A|cuda_v2_persistent|5|5.5636|0.1044|7.0697|
|sm_90|T32_hotspot|123|A|cuda_v2_static|5|1.0521|0.0951|7.7619|
|sm_90|T32_hotspot|123|A|cuda_v2_tight|5|1.4455|0.0855|8.6385|
|sm_90|T32_hotspot|123|A|triton_matched|5|0.2820|0.0913|8.0844|
|sm_90|T32_hotspot|123|A|triton_tuned|5|0.8598|0.0682|10.8257|
|sm_90|T32_hotspot|123|B|Persistent|5|5.7555|0.1248|5.9150|
|sm_90|T32_hotspot|123|B|Static|5|4.0842|0.1200|6.1521|
|sm_90|T32_hotspot|123|B|Tight|5|1.3475|0.1158|6.3731|
|sm_90|T32_hotspot|123|B|cuda_v2_persistent|5|4.9128|0.1101|6.7077|
|sm_90|T32_hotspot|123|B|cuda_v2_static|5|0.0663|0.0982|7.5188|
|sm_90|T32_hotspot|123|B|cuda_v2_tight|5|0.7347|0.0875|8.4326|
|sm_90|T32_hotspot|123|B|torch_grouped_mm|5|0.4608|0.3276|2.2534|
|sm_90|T32_hotspot|123|B|triton_matched|5|0.8974|0.0950|7.7717|
|sm_90|T32_hotspot|123|B|triton_tuned|5|0.2792|0.0710|10.4005|
|sm_90|T32_hotspot|123|C|Persistent|5|3.5210|0.2287|3.2272|
|sm_90|T32_hotspot|123|C|Static|5|2.6902|0.2183|3.3812|
|sm_90|T32_hotspot|123|C|Tight|5|0.3183|0.2182|3.3838|
|sm_90|T32_hotspot|123|C|cuda_v2_persistent|5|3.0039|0.2165|3.4102|
|sm_90|T32_hotspot|123|C|cuda_v2_static|5|1.8199|0.2022|3.6512|
|sm_90|T32_hotspot|123|C|cuda_v2_tight|5|0.2849|0.1897|3.8908|
|sm_90|T32_hotspot|123|C|torch.bmm|5|0.2608|0.7245|1.0190|
|sm_90|T32_hotspot|123|C|torch.mm|5|0.3231|0.6460|1.1426|
|sm_90|T32_hotspot|123|C|torch_grouped_mm|5|0.3460|0.4692|1.5733|
|sm_90|T32_hotspot|123|C|triton_matched|5|1.2331|0.2377|3.1050|
|sm_90|T32_hotspot|123|C|triton_tuned|5|0.7212|0.2149|3.4358|
|sm_90|T32_hotspot|456|A|Persistent|5|2.9105|0.1519|4.8590|
|sm_90|T32_hotspot|456|A|Static|5|1.2005|0.1141|6.4670|
|sm_90|T32_hotspot|456|A|Tight|5|0.4207|0.1117|6.6096|
|sm_90|T32_hotspot|456|A|cuda_v2_persistent|5|6.9404|0.1027|7.1853|
|sm_90|T32_hotspot|456|A|cuda_v2_static|5|0.5058|0.0969|7.6198|
|sm_90|T32_hotspot|456|A|cuda_v2_tight|5|0.5498|0.0944|7.8234|
|sm_90|T32_hotspot|456|A|triton_matched|5|0.1768|0.0928|7.9546|
|sm_90|T32_hotspot|456|A|triton_tuned|5|1.8260|0.0880|8.3870|
|sm_90|T32_hotspot|456|B|Persistent|5|3.0612|0.1521|4.8545|
|sm_90|T32_hotspot|456|B|Static|5|1.4724|0.1153|6.4044|
|sm_90|T32_hotspot|456|B|Tight|5|2.9044|0.1155|6.3901|
|sm_90|T32_hotspot|456|B|cuda_v2_persistent|5|5.3210|0.1064|6.9377|
|sm_90|T32_hotspot|456|B|cuda_v2_static|5|0.1921|0.1000|7.3796|
|sm_90|T32_hotspot|456|B|cuda_v2_tight|5|2.6020|0.0976|7.5638|
|sm_90|T32_hotspot|456|B|torch_grouped_mm|5|0.3458|0.3406|2.1676|
|sm_90|T32_hotspot|456|B|triton_matched|5|1.3997|0.0963|7.6629|
|sm_90|T32_hotspot|456|B|triton_tuned|5|0.6703|0.0913|8.0843|
|sm_90|T32_hotspot|456|C|Persistent|5|2.7211|0.2582|2.8588|
|sm_90|T32_hotspot|456|C|Static|5|0.4637|0.2213|3.3353|
|sm_90|T32_hotspot|456|C|Tight|5|0.4014|0.2223|3.3205|
|sm_90|T32_hotspot|456|C|cuda_v2_persistent|5|1.8499|0.2188|3.3744|
|sm_90|T32_hotspot|456|C|cuda_v2_static|5|0.6165|0.2065|3.5751|
|sm_90|T32_hotspot|456|C|cuda_v2_tight|5|0.7333|0.2070|3.5667|
|sm_90|T32_hotspot|456|C|torch.bmm|5|0.2859|0.7453|0.9905|
|sm_90|T32_hotspot|456|C|torch.mm|5|0.2842|0.6749|1.0938|
|sm_90|T32_hotspot|456|C|torch_grouped_mm|5|0.3408|0.4849|1.5223|
|sm_90|T32_hotspot|456|C|triton_matched|5|0.9709|0.2392|3.0866|
|sm_90|T32_hotspot|456|C|triton_tuned|5|4.4720|0.2365|3.1217|
|sm_90|T32_hotspot|789|A|Persistent|5|4.1555|0.1491|4.9506|
|sm_90|T32_hotspot|789|A|Static|5|1.7115|0.1129|6.5362|
|sm_90|T32_hotspot|789|A|Tight|5|2.0451|0.1124|6.5688|
|sm_90|T32_hotspot|789|A|cuda_v2_persistent|5|1.0261|0.1026|7.1972|
|sm_90|T32_hotspot|789|A|cuda_v2_static|5|0.7004|0.0958|7.7091|
|sm_90|T32_hotspot|789|A|cuda_v2_tight|5|0.1402|0.0958|7.7083|
|sm_90|T32_hotspot|789|A|triton_matched|5|0.1842|0.0946|7.8048|
|sm_90|T32_hotspot|789|A|triton_tuned|5|0.5786|0.0881|8.3798|
|sm_90|T32_hotspot|789|B|Persistent|5|2.4430|0.1527|4.8330|
|sm_90|T32_hotspot|789|B|Static|5|1.9520|0.1165|6.3385|
|sm_90|T32_hotspot|789|B|Tight|5|1.6799|0.1161|6.3583|
|sm_90|T32_hotspot|789|B|cuda_v2_persistent|5|1.5922|0.1043|7.0799|
|sm_90|T32_hotspot|789|B|cuda_v2_static|5|1.0501|0.1008|7.3256|
|sm_90|T32_hotspot|789|B|cuda_v2_tight|5|1.6485|0.0988|7.4747|
|sm_90|T32_hotspot|789|B|torch_grouped_mm|5|0.3836|0.3400|2.1714|
|sm_90|T32_hotspot|789|B|triton_matched|5|0.7640|0.0978|7.5503|
|sm_90|T32_hotspot|789|B|triton_tuned|5|0.1737|0.0911|8.1045|
|sm_90|T32_hotspot|789|C|Persistent|5|2.0348|0.2558|2.8862|
|sm_90|T32_hotspot|789|C|Static|5|2.1408|0.2230|3.3106|
|sm_90|T32_hotspot|789|C|Tight|5|0.9246|0.2226|3.3157|
|sm_90|T32_hotspot|789|C|cuda_v2_persistent|5|3.3499|0.2234|3.3049|
|sm_90|T32_hotspot|789|C|cuda_v2_static|5|0.5912|0.2055|3.5928|
|sm_90|T32_hotspot|789|C|cuda_v2_tight|5|2.1596|0.2098|3.5193|
|sm_90|T32_hotspot|789|C|torch.bmm|5|2.1950|0.7459|0.9897|
|sm_90|T32_hotspot|789|C|torch.mm|5|0.2949|0.6710|1.1002|
|sm_90|T32_hotspot|789|C|torch_grouped_mm|5|0.1644|0.4811|1.5344|
|sm_90|T32_hotspot|789|C|triton_matched|5|0.1974|0.2383|3.0979|
|sm_90|T32_hotspot|789|C|triton_tuned|5|0.7511|0.2368|3.1177|
|sm_90|T512_balanced|123|A|Persistent|5|8.5663|0.2276|51.8976|
|sm_90|T512_balanced|123|A|Static|5|0.3906|0.1857|63.6124|
|sm_90|T512_balanced|123|A|Tight|5|3.2375|0.1839|64.2197|
|sm_90|T512_balanced|123|A|cuda_v2_persistent|5|5.4891|0.1763|66.9966|
|sm_90|T512_balanced|123|A|cuda_v2_static|5|4.1225|0.1891|62.4664|
|sm_90|T512_balanced|123|A|cuda_v2_tight|5|3.7259|0.1963|60.1734|
|sm_90|T512_balanced|123|A|triton_matched|5|1.5886|0.1705|69.2557|
|sm_90|T512_balanced|123|A|triton_tuned|5|1.9194|0.1268|93.1707|
|sm_90|T512_balanced|123|B|Persistent|5|6.0272|0.2374|49.7477|
|sm_90|T512_balanced|123|B|Static|5|2.4582|0.1849|63.8734|
|sm_90|T512_balanced|123|B|Tight|5|1.2508|0.1851|63.7992|
|sm_90|T512_balanced|123|B|cuda_v2_persistent|5|6.8181|0.2018|58.5400|
|sm_90|T512_balanced|123|B|cuda_v2_static|5|0.8945|0.1887|62.5915|
|sm_90|T512_balanced|123|B|cuda_v2_tight|5|2.9195|0.1953|60.4910|
|sm_90|T512_balanced|123|B|torch_grouped_mm|5|11.1583|0.5670|20.8299|
|sm_90|T512_balanced|123|B|triton_matched|5|2.1079|0.1767|66.8615|
|sm_90|T512_balanced|123|B|triton_tuned|5|0.5322|0.1262|93.5941|
|sm_90|T512_balanced|123|C|Persistent|5|5.3684|0.3518|33.5693|
|sm_90|T512_balanced|123|C|Static|5|4.6698|0.3070|38.4787|
|sm_90|T512_balanced|123|C|Tight|5|2.4204|0.2967|39.8118|
|sm_90|T512_balanced|123|C|cuda_v2_persistent|5|8.1188|0.3066|38.5198|
|sm_90|T512_balanced|123|C|cuda_v2_static|5|4.4344|0.3079|38.3573|
|sm_90|T512_balanced|123|C|cuda_v2_tight|5|3.3988|0.3101|38.0877|
|sm_90|T512_balanced|123|C|torch.bmm|5|3.7951|0.9913|11.9146|
|sm_90|T512_balanced|123|C|torch.mm|5|0.9120|0.9649|12.2414|
|sm_90|T512_balanced|123|C|torch_grouped_mm|5|2.1357|0.6364|18.5597|
|sm_90|T512_balanced|123|C|triton_matched|5|1.9474|0.3413|34.6060|
|sm_90|T512_balanced|123|C|triton_tuned|5|3.8296|0.2839|41.6062|
|sm_90|T512_balanced|456|A|Persistent|5|4.5589|0.2336|50.5595|
|sm_90|T512_balanced|456|A|Static|5|0.6061|0.1849|63.8662|
|sm_90|T512_balanced|456|A|Tight|5|0.7274|0.1849|63.8955|
|sm_90|T512_balanced|456|A|cuda_v2_persistent|5|5.6115|0.1942|60.8318|
|sm_90|T512_balanced|456|A|cuda_v2_static|5|1.5145|0.1928|61.2710|
|sm_90|T512_balanced|456|A|cuda_v2_tight|5|1.0293|0.1882|62.7564|
|sm_90|T512_balanced|456|A|triton_matched|5|0.7808|0.1686|70.0686|
|sm_90|T512_balanced|456|A|triton_tuned|5|2.0267|0.1263|93.5014|
|sm_90|T512_balanced|456|B|Persistent|5|3.1601|0.2334|50.6106|
|sm_90|T512_balanced|456|B|Static|5|0.9345|0.1866|63.3028|
|sm_90|T512_balanced|456|B|Tight|5|1.0861|0.1872|63.1030|
|sm_90|T512_balanced|456|B|cuda_v2_persistent|5|5.5160|0.1949|60.5946|
|sm_90|T512_balanced|456|B|cuda_v2_static|5|1.7703|0.1966|60.0689|
|sm_90|T512_balanced|456|B|cuda_v2_tight|5|3.1582|0.1997|59.1564|
|sm_90|T512_balanced|456|B|torch_grouped_mm|5|5.1618|0.5418|21.7980|
|sm_90|T512_balanced|456|B|triton_matched|5|4.4631|0.1736|68.0292|
|sm_90|T512_balanced|456|B|triton_tuned|5|0.6911|0.1274|92.7226|
|sm_90|T512_balanced|456|C|Persistent|5|4.2270|0.3522|33.5401|
|sm_90|T512_balanced|456|C|Static|5|6.5486|0.3262|36.2120|
|sm_90|T512_balanced|456|C|Tight|5|5.5149|0.2995|39.4416|
|sm_90|T512_balanced|456|C|cuda_v2_persistent|5|3.8075|0.3210|36.7957|
|sm_90|T512_balanced|456|C|cuda_v2_static|5|5.1205|0.3035|38.9129|
|sm_90|T512_balanced|456|C|cuda_v2_tight|5|3.9226|0.3022|39.0783|
|sm_90|T512_balanced|456|C|torch.bmm|5|0.6733|0.9968|11.8490|
|sm_90|T512_balanced|456|C|torch.mm|5|0.8072|0.9752|12.1113|
|sm_90|T512_balanced|456|C|torch_grouped_mm|5|6.4025|0.6746|17.5084|
|sm_90|T512_balanced|456|C|triton_matched|5|1.0092|0.3383|34.9102|
|sm_90|T512_balanced|456|C|triton_tuned|5|3.0557|0.2848|41.4714|
|sm_90|T512_balanced|789|A|Persistent|5|6.5492|0.2212|53.3972|
|sm_90|T512_balanced|789|A|Static|5|0.6953|0.1857|63.5965|
|sm_90|T512_balanced|789|A|Tight|5|0.5029|0.1848|63.9256|
|sm_90|T512_balanced|789|A|cuda_v2_persistent|5|5.1581|0.1851|63.8054|
|sm_90|T512_balanced|789|A|cuda_v2_static|5|1.4084|0.1904|62.0290|
|sm_90|T512_balanced|789|A|cuda_v2_tight|5|2.4790|0.1880|62.8140|
|sm_90|T512_balanced|789|A|triton_matched|5|2.9251|0.1679|70.3574|
|sm_90|T512_balanced|789|A|triton_tuned|5|1.5945|0.1262|93.5962|
|sm_90|T512_balanced|789|B|Persistent|5|7.6222|0.2154|54.8327|
|sm_90|T512_balanced|789|B|Static|5|1.2379|0.1880|62.8372|
|sm_90|T512_balanced|789|B|Tight|5|0.6394|0.1865|63.3472|
|sm_90|T512_balanced|789|B|cuda_v2_persistent|5|4.3432|0.1970|59.9541|
|sm_90|T512_balanced|789|B|cuda_v2_static|5|2.2455|0.1962|60.2131|
|sm_90|T512_balanced|789|B|cuda_v2_tight|5|1.5512|0.1901|62.1264|
|sm_90|T512_balanced|789|B|torch_grouped_mm|5|6.6003|0.5162|22.8817|
|sm_90|T512_balanced|789|B|triton_matched|5|3.3282|0.1783|66.2478|
|sm_90|T512_balanced|789|B|triton_tuned|5|0.6272|0.1275|92.6122|
|sm_90|T512_balanced|789|C|Persistent|5|6.2008|0.3569|33.0973|
|sm_90|T512_balanced|789|C|Static|5|2.6402|0.3017|39.1457|
|sm_90|T512_balanced|789|C|Tight|5|6.0156|0.3333|35.4332|
|sm_90|T512_balanced|789|C|cuda_v2_persistent|5|5.1879|0.3399|34.7536|
|sm_90|T512_balanced|789|C|cuda_v2_static|5|3.3760|0.2995|39.4413|
|sm_90|T512_balanced|789|C|cuda_v2_tight|5|10.9683|0.3411|34.6305|
|sm_90|T512_balanced|789|C|torch.bmm|5|0.6523|0.9878|11.9575|
|sm_90|T512_balanced|789|C|torch.mm|5|0.3793|0.9808|12.0425|
|sm_90|T512_balanced|789|C|torch_grouped_mm|5|5.7370|0.6765|17.4604|
|sm_90|T512_balanced|789|C|triton_matched|5|1.5201|0.3331|35.4621|
|sm_90|T512_balanced|789|C|triton_tuned|5|3.3200|0.2925|40.3851|
|sm_90|T512_concentrated|123|A|Persistent|5|4.5345|0.1189|99.2961|
|sm_90|T512_concentrated|123|A|Static|5|0.9622|0.1213|97.3681|
|sm_90|T512_concentrated|123|A|Tight|5|1.3896|0.1174|100.6215|
|sm_90|T512_concentrated|123|A|cuda_v2_persistent|5|3.3612|0.1138|103.7697|
|sm_90|T512_concentrated|123|A|cuda_v2_static|5|11.8252|0.1025|115.2017|
|sm_90|T512_concentrated|123|A|cuda_v2_tight|5|5.7377|0.0852|138.6075|
|sm_90|T512_concentrated|123|A|triton_matched|5|9.0173|0.0634|186.4327|
|sm_90|T512_concentrated|123|A|triton_tuned|5|0.1385|0.0482|245.1496|
|sm_90|T512_concentrated|123|B|Persistent|5|8.2886|0.1227|96.2994|
|sm_90|T512_concentrated|123|B|Static|5|1.0794|0.1231|95.9479|
|sm_90|T512_concentrated|123|B|Tight|5|1.0878|0.1204|98.1318|
|sm_90|T512_concentrated|123|B|cuda_v2_persistent|5|2.2384|0.1169|100.9964|
|sm_90|T512_concentrated|123|B|cuda_v2_static|5|1.0878|0.1033|114.2987|
|sm_90|T512_concentrated|123|B|cuda_v2_tight|5|0.9808|0.0821|143.8183|
|sm_90|T512_concentrated|123|B|torch_grouped_mm|5|0.3056|0.1345|87.8297|
|sm_90|T512_concentrated|123|B|triton_matched|5|5.9317|0.0665|177.7002|
|sm_90|T512_concentrated|123|B|triton_tuned|5|0.1506|0.0486|243.0636|
|sm_90|T512_concentrated|123|C|Persistent|5|1.8178|0.2437|48.4697|
|sm_90|T512_concentrated|123|C|Static|5|2.1226|0.2365|49.9368|
|sm_90|T512_concentrated|123|C|Tight|5|1.6273|0.2357|50.1069|
|sm_90|T512_concentrated|123|C|cuda_v2_persistent|5|3.5146|0.2362|49.9950|
|sm_90|T512_concentrated|123|C|cuda_v2_static|5|1.6305|0.2231|52.9313|
|sm_90|T512_concentrated|123|C|cuda_v2_tight|5|1.6970|0.2066|57.1807|
|sm_90|T512_concentrated|123|C|torch.bmm|5|1.1449|0.3583|32.9657|
|sm_90|T512_concentrated|123|C|torch.mm|5|1.3371|0.2663|44.3533|
|sm_90|T512_concentrated|123|C|torch_grouped_mm|5|0.4813|0.2740|43.1085|
|sm_90|T512_concentrated|123|C|triton_matched|5|2.1667|0.2275|51.9087|
|sm_90|T512_concentrated|123|C|triton_tuned|5|0.7418|0.1968|60.0149|
|sm_90|T512_concentrated|456|A|Persistent|5|2.0433|0.1197|98.7033|
|sm_90|T512_concentrated|456|A|Static|5|0.6464|0.1243|95.0080|
|sm_90|T512_concentrated|456|A|Tight|5|0.7452|0.1210|97.6163|
|sm_90|T512_concentrated|456|A|cuda_v2_persistent|5|4.7256|0.1173|100.7108|
|sm_90|T512_concentrated|456|A|cuda_v2_static|5|8.8182|0.1005|117.5251|
|sm_90|T512_concentrated|456|A|cuda_v2_tight|5|1.0026|0.0801|147.4609|
|sm_90|T512_concentrated|456|A|triton_matched|5|0.1338|0.0635|186.0647|
|sm_90|T512_concentrated|456|A|triton_tuned|5|0.2047|0.0481|245.5603|
|sm_90|T512_concentrated|456|B|Persistent|5|1.9764|0.1237|95.4617|
|sm_90|T512_concentrated|456|B|Static|5|0.4078|0.1273|92.8096|
|sm_90|T512_concentrated|456|B|Tight|5|1.1137|0.1242|95.1185|
|sm_90|T512_concentrated|456|B|cuda_v2_persistent|5|4.3233|0.1176|100.4162|
|sm_90|T512_concentrated|456|B|cuda_v2_static|5|3.3821|0.1048|112.6697|
|sm_90|T512_concentrated|456|B|cuda_v2_tight|5|6.8533|0.0921|128.2350|
|sm_90|T512_concentrated|456|B|torch_grouped_mm|5|0.3072|0.1347|87.6910|
|sm_90|T512_concentrated|456|B|triton_matched|5|3.5616|0.0673|175.4627|
|sm_90|T512_concentrated|456|B|triton_tuned|5|0.1672|0.0488|242.0859|
|sm_90|T512_concentrated|456|C|Persistent|5|2.1805|0.2423|48.7554|
|sm_90|T512_concentrated|456|C|Static|5|2.3360|0.2427|48.6737|
|sm_90|T512_concentrated|456|C|Tight|5|0.9649|0.2389|49.4339|
|sm_90|T512_concentrated|456|C|cuda_v2_persistent|5|1.2349|0.2391|49.4040|
|sm_90|T512_concentrated|456|C|cuda_v2_static|5|4.2257|0.2230|52.9749|
|sm_90|T512_concentrated|456|C|cuda_v2_tight|5|1.7251|0.2019|58.4877|
|sm_90|T512_concentrated|456|C|torch.bmm|5|6.2987|0.3552|33.2476|
|sm_90|T512_concentrated|456|C|torch.mm|5|1.2376|0.2647|44.6196|
|sm_90|T512_concentrated|456|C|torch_grouped_mm|5|0.9551|0.2737|43.1501|
|sm_90|T512_concentrated|456|C|triton_matched|5|3.5301|0.2220|53.1928|
|sm_90|T512_concentrated|456|C|triton_tuned|5|0.4012|0.1968|60.0212|
|sm_90|T512_concentrated|789|A|Persistent|5|2.2946|0.1196|98.7676|
|sm_90|T512_concentrated|789|A|Static|5|0.4654|0.1221|96.7587|
|sm_90|T512_concentrated|789|A|Tight|5|0.6557|0.1201|98.3375|
|sm_90|T512_concentrated|789|A|cuda_v2_persistent|5|3.0256|0.1142|103.4349|
|sm_90|T512_concentrated|789|A|cuda_v2_static|5|5.8528|0.1019|115.8999|
|sm_90|T512_concentrated|789|A|cuda_v2_tight|5|0.3510|0.0798|147.9814|
|sm_90|T512_concentrated|789|A|triton_matched|5|0.1816|0.0633|186.6599|
|sm_90|T512_concentrated|789|A|triton_tuned|5|0.7043|0.0479|246.7100|
|sm_90|T512_concentrated|789|B|Persistent|5|3.2639|0.1233|95.8162|
|sm_90|T512_concentrated|789|B|Static|5|0.7684|0.1261|93.6993|
|sm_90|T512_concentrated|789|B|Tight|5|0.3452|0.1238|95.4042|
|sm_90|T512_concentrated|789|B|cuda_v2_persistent|5|2.3499|0.1195|98.8059|
|sm_90|T512_concentrated|789|B|cuda_v2_static|5|3.4071|0.1060|111.4364|
|sm_90|T512_concentrated|789|B|cuda_v2_tight|5|1.0599|0.0814|145.1143|
|sm_90|T512_concentrated|789|B|torch_grouped_mm|5|6.7008|0.1350|87.4594|
|sm_90|T512_concentrated|789|B|triton_matched|5|5.2860|0.0688|171.7316|
|sm_90|T512_concentrated|789|B|triton_tuned|5|0.1198|0.0485|243.7545|
|sm_90|T512_concentrated|789|C|Persistent|5|1.6285|0.2468|47.8526|
|sm_90|T512_concentrated|789|C|Static|5|2.0127|0.2373|49.7697|
|sm_90|T512_concentrated|789|C|Tight|5|1.5995|0.2441|48.3806|
|sm_90|T512_concentrated|789|C|cuda_v2_persistent|5|1.8332|0.2385|49.5173|
|sm_90|T512_concentrated|789|C|cuda_v2_static|5|3.4346|0.2238|52.7810|
|sm_90|T512_concentrated|789|C|cuda_v2_tight|5|1.1307|0.2041|57.8564|
|sm_90|T512_concentrated|789|C|torch.bmm|5|1.7822|0.3558|33.1915|
|sm_90|T512_concentrated|789|C|torch.mm|5|0.4070|0.2659|44.4178|
|sm_90|T512_concentrated|789|C|torch_grouped_mm|5|0.4987|0.2771|42.6294|
|sm_90|T512_concentrated|789|C|triton_matched|5|0.9766|0.2212|53.3918|
|sm_90|T512_concentrated|789|C|triton_tuned|5|0.6611|0.1970|59.9545|
|sm_90|T512_hotspot|123|A|Persistent|5|7.8936|0.2934|40.2612|
|sm_90|T512_hotspot|123|A|Static|5|2.4279|0.2180|54.1760|
|sm_90|T512_hotspot|123|A|Tight|5|4.5066|0.2218|53.2458|
|sm_90|T512_hotspot|123|A|cuda_v2_persistent|5|5.4470|0.2068|57.1180|
|sm_90|T512_hotspot|123|A|cuda_v2_static|5|5.4752|0.1945|60.7201|
|sm_90|T512_hotspot|123|A|cuda_v2_tight|5|4.0450|0.2062|57.2666|
|sm_90|T512_hotspot|123|A|triton_matched|5|1.4369|0.1691|69.8552|
|sm_90|T512_hotspot|123|A|triton_tuned|5|2.9354|0.1444|81.7846|
|sm_90|T512_hotspot|123|B|Persistent|5|6.8490|0.3255|36.2903|
|sm_90|T512_hotspot|123|B|Static|5|3.5148|0.2200|53.6933|
|sm_90|T512_hotspot|123|B|Tight|5|4.0088|0.2176|54.2864|
|sm_90|T512_hotspot|123|B|cuda_v2_persistent|5|6.6471|0.2360|50.0421|
|sm_90|T512_hotspot|123|B|cuda_v2_static|5|1.5369|0.1935|61.0240|
|sm_90|T512_hotspot|123|B|cuda_v2_tight|5|3.7208|0.2041|57.8785|
|sm_90|T512_hotspot|123|B|torch_grouped_mm|5|11.2016|0.4965|23.7868|
|sm_90|T512_hotspot|123|B|triton_matched|5|2.0439|0.1750|67.5046|
|sm_90|T512_hotspot|123|B|triton_tuned|5|3.7242|0.1449|81.4963|
|sm_90|T512_hotspot|123|C|Persistent|5|5.7635|0.4104|28.7801|
|sm_90|T512_hotspot|123|C|Static|5|5.0287|0.3373|35.0117|
|sm_90|T512_hotspot|123|C|Tight|5|2.0996|0.3428|34.4523|
|sm_90|T512_hotspot|123|C|cuda_v2_persistent|5|6.3207|0.3361|35.1435|
|sm_90|T512_hotspot|123|C|cuda_v2_static|5|3.7416|0.3246|36.3895|
|sm_90|T512_hotspot|123|C|cuda_v2_tight|5|4.4975|0.3245|36.4032|
|sm_90|T512_hotspot|123|C|torch.bmm|5|0.2753|0.9930|11.8939|
|sm_90|T512_hotspot|123|C|torch.mm|5|0.9073|0.9788|12.0673|
|sm_90|T512_hotspot|123|C|torch_grouped_mm|5|3.5774|0.6530|18.0885|
|sm_90|T512_hotspot|123|C|triton_matched|5|2.3065|0.3342|35.3429|
|sm_90|T512_hotspot|123|C|triton_tuned|5|2.6706|0.3071|38.4637|
|sm_90|T512_hotspot|456|A|Persistent|5|9.4464|0.2836|41.6536|
|sm_90|T512_hotspot|456|A|Static|5|3.5057|0.2258|52.3059|
|sm_90|T512_hotspot|456|A|Tight|5|0.6074|0.2175|54.3028|
|sm_90|T512_hotspot|456|A|cuda_v2_persistent|5|8.6098|0.2174|54.3312|
|sm_90|T512_hotspot|456|A|cuda_v2_static|5|3.2263|0.1970|59.9697|
|sm_90|T512_hotspot|456|A|cuda_v2_tight|5|0.6328|0.1926|61.3153|
|sm_90|T512_hotspot|456|A|triton_matched|5|1.1859|0.1696|69.6258|
|sm_90|T512_hotspot|456|A|triton_tuned|5|5.2347|0.1440|82.0318|
|sm_90|T512_hotspot|456|B|Persistent|5|7.5367|0.3140|37.6095|
|sm_90|T512_hotspot|456|B|Static|5|5.0126|0.2181|54.1508|
|sm_90|T512_hotspot|456|B|Tight|5|4.9828|0.2190|53.9363|
|sm_90|T512_hotspot|456|B|cuda_v2_persistent|5|5.5243|0.2304|51.2599|
|sm_90|T512_hotspot|456|B|cuda_v2_static|5|2.5206|0.2074|56.9480|
|sm_90|T512_hotspot|456|B|cuda_v2_tight|5|4.6105|0.2115|55.8461|
|sm_90|T512_hotspot|456|B|torch_grouped_mm|5|5.2591|0.5399|21.8758|
|sm_90|T512_hotspot|456|B|triton_matched|5|3.4808|0.1746|67.6472|
|sm_90|T512_hotspot|456|B|triton_tuned|5|3.6315|0.1448|81.5586|
|sm_90|T512_hotspot|456|C|Persistent|5|3.2074|0.4216|28.0135|
|sm_90|T512_hotspot|456|C|Static|5|4.7188|0.3586|32.9369|
|sm_90|T512_hotspot|456|C|Tight|5|3.9463|0.3398|34.7603|
|sm_90|T512_hotspot|456|C|cuda_v2_persistent|5|6.6333|0.3460|34.1369|
|sm_90|T512_hotspot|456|C|cuda_v2_static|5|5.8462|0.3185|37.0809|
|sm_90|T512_hotspot|456|C|cuda_v2_tight|5|4.7869|0.3207|36.8261|
|sm_90|T512_hotspot|456|C|torch.bmm|5|0.2914|0.9904|11.9257|
|sm_90|T512_hotspot|456|C|torch.mm|5|0.9893|0.9787|12.0683|
|sm_90|T512_hotspot|456|C|torch_grouped_mm|5|4.6072|0.6772|17.4409|
|sm_90|T512_hotspot|456|C|triton_matched|5|2.1711|0.3379|34.9589|
|sm_90|T512_hotspot|456|C|triton_tuned|5|2.3155|0.3063|38.5572|
|sm_90|T512_hotspot|789|A|Persistent|5|9.5147|0.3091|38.2154|
|sm_90|T512_hotspot|789|A|Static|5|2.6432|0.2212|53.4040|
|sm_90|T512_hotspot|789|A|Tight|5|4.3105|0.2202|53.6452|
|sm_90|T512_hotspot|789|A|cuda_v2_persistent|5|3.7400|0.2162|54.6216|
|sm_90|T512_hotspot|789|A|cuda_v2_static|5|1.4257|0.1973|59.8538|
|sm_90|T512_hotspot|789|A|cuda_v2_tight|5|2.3540|0.1958|60.3378|
|sm_90|T512_hotspot|789|A|triton_matched|5|1.7149|0.1680|70.3225|
|sm_90|T512_hotspot|789|A|triton_tuned|5|2.9376|0.1461|80.8427|
|sm_90|T512_hotspot|789|B|Persistent|5|9.1800|0.2912|40.5534|
|sm_90|T512_hotspot|789|B|Static|5|2.9306|0.2355|50.1622|
|sm_90|T512_hotspot|789|B|Tight|5|2.9401|0.2306|51.2218|
|sm_90|T512_hotspot|789|B|cuda_v2_persistent|5|7.0457|0.2254|52.4103|
|sm_90|T512_hotspot|789|B|cuda_v2_static|5|3.0258|0.2031|58.1643|
|sm_90|T512_hotspot|789|B|cuda_v2_tight|5|3.1490|0.1964|60.1448|
|sm_90|T512_hotspot|789|B|torch_grouped_mm|5|6.1821|0.4925|23.9838|
|sm_90|T512_hotspot|789|B|triton_matched|5|2.0475|0.1748|67.5756|
|sm_90|T512_hotspot|789|B|triton_tuned|5|2.8109|0.1471|80.2892|
|sm_90|T512_hotspot|789|C|Persistent|5|6.0679|0.4227|27.9421|
|sm_90|T512_hotspot|789|C|Static|5|2.7976|0.3516|33.5937|
|sm_90|T512_hotspot|789|C|Tight|5|7.6259|0.3566|33.1176|
|sm_90|T512_hotspot|789|C|cuda_v2_persistent|5|4.3359|0.3681|32.0880|
|sm_90|T512_hotspot|789|C|cuda_v2_static|5|1.9470|0.3168|37.2788|
|sm_90|T512_hotspot|789|C|cuda_v2_tight|5|2.3378|0.3362|35.1283|
|sm_90|T512_hotspot|789|C|torch.bmm|5|0.5234|0.9903|11.9274|
|sm_90|T512_hotspot|789|C|torch.mm|5|0.7803|0.9858|11.9808|
|sm_90|T512_hotspot|789|C|torch_grouped_mm|5|6.1778|0.6542|18.0553|
|sm_90|T512_hotspot|789|C|triton_matched|5|1.3618|0.3309|35.6926|
|sm_90|T512_hotspot|789|C|triton_tuned|5|1.5921|0.3136|37.6690|
|sm_90|T4096_balanced|123|A|Persistent|5|8.7492|1.2310|76.7579|
|sm_90|T4096_balanced|123|A|Static|5|1.4090|1.0117|93.4006|
|sm_90|T4096_balanced|123|A|Tight|5|2.5507|0.9992|94.5625|
|sm_90|T4096_balanced|123|A|cuda_v2_persistent|5|7.1653|0.8001|118.0958|
|sm_90|T4096_balanced|123|A|cuda_v2_static|5|6.7586|0.7591|124.4724|
|sm_90|T4096_balanced|123|A|cuda_v2_tight|5|4.9516|0.8015|117.8947|
|sm_90|T4096_balanced|123|A|triton_matched|5|2.2773|0.6124|154.3016|
|sm_90|T4096_balanced|123|A|triton_tuned|5|2.8572|0.3995|236.5438|
|sm_90|T4096_balanced|123|B|Persistent|5|5.1448|1.2255|77.1035|
|sm_90|T4096_balanced|123|B|Static|5|2.0259|0.9940|95.0613|
|sm_90|T4096_balanced|123|B|Tight|5|3.6891|0.9913|95.3168|
|sm_90|T4096_balanced|123|B|cuda_v2_persistent|5|6.5579|0.9537|99.0803|
|sm_90|T4096_balanced|123|B|cuda_v2_static|5|1.5503|0.7660|123.3475|
|sm_90|T4096_balanced|123|B|cuda_v2_tight|5|3.8776|0.7785|121.3796|
|sm_90|T4096_balanced|123|B|torch_grouped_mm|5|12.9966|0.7298|129.4666|
|sm_90|T4096_balanced|123|B|triton_matched|5|2.8090|0.6200|152.4099|
|sm_90|T4096_balanced|123|B|triton_tuned|5|2.0262|0.3983|237.2350|
|sm_90|T4096_balanced|123|C|Persistent|5|11.9998|1.3674|69.0998|
|sm_90|T4096_balanced|123|C|Static|5|1.5094|1.2868|73.4290|
|sm_90|T4096_balanced|123|C|Tight|5|0.5081|1.2696|74.4224|
|sm_90|T4096_balanced|123|C|cuda_v2_persistent|5|7.4040|1.0938|86.3878|
|sm_90|T4096_balanced|123|C|cuda_v2_static|5|2.0943|1.0559|89.4855|
|sm_90|T4096_balanced|123|C|cuda_v2_tight|5|3.5418|1.0527|89.7555|
|sm_90|T4096_balanced|123|C|torch.bmm|5|1.8741|1.3136|71.9336|
|sm_90|T4096_balanced|123|C|torch.mm|5|1.5237|1.1326|83.4245|
|sm_90|T4096_balanced|123|C|torch_grouped_mm|5|6.9708|0.9585|98.5780|
|sm_90|T4096_balanced|123|C|triton_matched|5|2.1301|0.9079|104.0771|
|sm_90|T4096_balanced|123|C|triton_tuned|5|2.2319|0.6922|136.4986|
|sm_90|T4096_balanced|456|A|Persistent|5|8.1980|1.2066|78.3075|
|sm_90|T4096_balanced|456|A|Static|5|2.8924|0.9947|94.9922|
|sm_90|T4096_balanced|456|A|Tight|5|1.4647|0.9732|97.0918|
|sm_90|T4096_balanced|456|A|cuda_v2_persistent|5|10.6726|0.9569|98.7433|
|sm_90|T4096_balanced|456|A|cuda_v2_static|5|4.8309|0.7878|119.9419|
|sm_90|T4096_balanced|456|A|cuda_v2_tight|5|0.2037|0.7564|124.9247|
|sm_90|T4096_balanced|456|A|triton_matched|5|4.3221|0.6008|157.2670|
|sm_90|T4096_balanced|456|A|triton_tuned|5|3.1595|0.3996|236.4475|
|sm_90|T4096_balanced|456|B|Persistent|5|3.8322|1.2880|73.3587|
|sm_90|T4096_balanced|456|B|Static|5|3.3554|1.0062|93.9074|
|sm_90|T4096_balanced|456|B|Tight|5|2.8128|1.0108|93.4812|
|sm_90|T4096_balanced|456|B|cuda_v2_persistent|5|7.1650|0.9312|101.4736|
|sm_90|T4096_balanced|456|B|cuda_v2_static|5|1.0846|0.7668|123.2332|
|sm_90|T4096_balanced|456|B|cuda_v2_tight|5|3.9602|0.7673|123.1430|
|sm_90|T4096_balanced|456|B|torch_grouped_mm|5|4.6912|0.6769|139.5874|
|sm_90|T4096_balanced|456|B|triton_matched|5|3.8241|0.6212|152.1013|
|sm_90|T4096_balanced|456|B|triton_tuned|5|1.8692|0.3883|243.3361|
|sm_90|T4096_balanced|456|C|Persistent|5|7.0986|1.4945|63.2264|
|sm_90|T4096_balanced|456|C|Static|5|1.5462|1.2693|74.4446|
|sm_90|T4096_balanced|456|C|Tight|5|0.6839|1.2759|74.0595|
|sm_90|T4096_balanced|456|C|cuda_v2_persistent|5|9.6922|1.1511|82.0847|
|sm_90|T4096_balanced|456|C|cuda_v2_static|5|6.7563|1.0518|89.8348|
|sm_90|T4096_balanced|456|C|cuda_v2_tight|5|2.6577|1.0451|90.4114|
|sm_90|T4096_balanced|456|C|torch.bmm|5|1.8626|1.2661|74.6274|
|sm_90|T4096_balanced|456|C|torch.mm|5|1.7195|1.1478|82.3204|
|sm_90|T4096_balanced|456|C|torch_grouped_mm|5|8.2604|0.9250|102.1461|
|sm_90|T4096_balanced|456|C|triton_matched|5|1.2899|0.9045|104.4704|
|sm_90|T4096_balanced|456|C|triton_tuned|5|2.8019|0.6940|136.1558|
|sm_90|T4096_balanced|789|A|Persistent|5|3.5113|1.2548|75.3050|
|sm_90|T4096_balanced|789|A|Static|5|2.2511|0.9977|94.7028|
|sm_90|T4096_balanced|789|A|Tight|5|1.1014|0.9691|97.5062|
|sm_90|T4096_balanced|789|A|cuda_v2_persistent|5|4.2438|0.8328|113.4595|
|sm_90|T4096_balanced|789|A|cuda_v2_static|5|0.6516|0.7616|124.0613|
|sm_90|T4096_balanced|789|A|cuda_v2_tight|5|0.6329|0.7596|124.4011|
|sm_90|T4096_balanced|789|A|triton_matched|5|1.8704|0.6132|154.0993|
|sm_90|T4096_balanced|789|A|triton_tuned|5|2.5243|0.3907|241.8541|
|sm_90|T4096_balanced|789|B|Persistent|5|6.9812|1.2284|76.9208|
|sm_90|T4096_balanced|789|B|Static|5|2.5966|0.9810|96.3203|
|sm_90|T4096_balanced|789|B|Tight|5|1.6527|0.9751|96.9027|
|sm_90|T4096_balanced|789|B|cuda_v2_persistent|5|9.5468|0.8618|109.6438|
|sm_90|T4096_balanced|789|B|cuda_v2_static|5|4.2783|0.7760|121.7723|
|sm_90|T4096_balanced|789|B|cuda_v2_tight|5|1.5698|0.7647|123.5681|
|sm_90|T4096_balanced|789|B|torch_grouped_mm|5|6.7337|0.6393|147.8091|
|sm_90|T4096_balanced|789|B|triton_matched|5|2.7188|0.6094|155.0403|
|sm_90|T4096_balanced|789|B|triton_tuned|5|1.5508|0.4022|234.9424|
|sm_90|T4096_balanced|789|C|Persistent|5|3.5785|1.4407|65.5839|
|sm_90|T4096_balanced|789|C|Static|5|1.3859|1.2718|74.2955|
|sm_90|T4096_balanced|789|C|Tight|5|2.5997|1.2806|73.7838|
|sm_90|T4096_balanced|789|C|cuda_v2_persistent|5|4.4308|1.2356|76.4755|
|sm_90|T4096_balanced|789|C|cuda_v2_static|5|1.4468|1.0458|90.3498|
|sm_90|T4096_balanced|789|C|cuda_v2_tight|5|4.4192|1.0530|89.7299|
|sm_90|T4096_balanced|789|C|torch.bmm|5|1.8688|1.2815|73.7323|
|sm_90|T4096_balanced|789|C|torch.mm|5|1.7982|1.1705|80.7263|
|sm_90|T4096_balanced|789|C|torch_grouped_mm|5|9.8036|0.9470|99.7819|
|sm_90|T4096_balanced|789|C|triton_matched|5|0.7847|0.9120|103.6101|
|sm_90|T4096_balanced|789|C|triton_tuned|5|4.0802|0.6936|136.2277|
|sm_90|T4096_concentrated|123|A|Persistent|5|2.4638|1.1072|85.3445|
|sm_90|T4096_concentrated|123|A|Static|5|4.5467|0.8724|108.3034|
|sm_90|T4096_concentrated|123|A|Tight|5|3.1387|0.8694|108.6863|
|sm_90|T4096_concentrated|123|A|cuda_v2_persistent|5|6.8610|0.6899|136.9607|
|sm_90|T4096_concentrated|123|A|cuda_v2_static|5|4.9412|0.6954|135.8851|
|sm_90|T4096_concentrated|123|A|cuda_v2_tight|5|4.8160|0.6937|136.2099|
|sm_90|T4096_concentrated|123|A|triton_matched|5|3.5789|0.4635|203.8438|
|sm_90|T4096_concentrated|123|A|triton_tuned|5|1.0645|0.3040|310.7728|
|sm_90|T4096_concentrated|123|B|Persistent|5|3.7367|1.0967|86.1581|
|sm_90|T4096_concentrated|123|B|Static|5|1.5275|0.8689|108.7424|
|sm_90|T4096_concentrated|123|B|Tight|5|3.8293|0.8711|108.4689|
|sm_90|T4096_concentrated|123|B|cuda_v2_persistent|5|5.6662|0.8062|117.2005|
|sm_90|T4096_concentrated|123|B|cuda_v2_static|5|0.7589|0.6650|142.0992|
|sm_90|T4096_concentrated|123|B|cuda_v2_tight|5|2.7968|0.6682|141.4039|
|sm_90|T4096_concentrated|123|B|torch_grouped_mm|5|6.0349|0.2310|409.0649|
|sm_90|T4096_concentrated|123|B|triton_matched|5|4.1603|0.4654|203.0092|
|sm_90|T4096_concentrated|123|B|triton_tuned|5|1.4843|0.3053|309.5130|
|sm_90|T4096_concentrated|123|C|Persistent|5|5.9515|1.2514|75.5068|
|sm_90|T4096_concentrated|123|C|Static|5|3.8565|1.1466|82.4047|
|sm_90|T4096_concentrated|123|C|Tight|5|0.8821|1.1617|81.3352|
|sm_90|T4096_concentrated|123|C|cuda_v2_persistent|5|5.5041|0.9940|95.0609|
|sm_90|T4096_concentrated|123|C|cuda_v2_static|5|1.0942|0.9681|97.6008|
|sm_90|T4096_concentrated|123|C|cuda_v2_tight|5|5.5802|0.9588|98.5482|
|sm_90|T4096_concentrated|123|C|torch.bmm|5|1.5958|0.8117|116.4141|
|sm_90|T4096_concentrated|123|C|torch.mm|5|5.7481|0.5783|163.3934|
|sm_90|T4096_concentrated|123|C|torch_grouped_mm|5|3.5630|0.5270|179.3053|
|sm_90|T4096_concentrated|123|C|triton_matched|5|2.3867|0.7699|122.7213|
|sm_90|T4096_concentrated|123|C|triton_tuned|5|2.7775|0.6010|157.2167|
|sm_90|T4096_concentrated|456|A|Persistent|5|4.0352|1.0746|87.9265|
|sm_90|T4096_concentrated|456|A|Static|5|2.2558|0.8600|109.8764|
|sm_90|T4096_concentrated|456|A|Tight|5|1.8676|0.8411|112.3466|
|sm_90|T4096_concentrated|456|A|cuda_v2_persistent|5|8.8835|0.7862|120.1916|
|sm_90|T4096_concentrated|456|A|cuda_v2_static|5|4.4699|0.7052|133.9819|
|sm_90|T4096_concentrated|456|A|cuda_v2_tight|5|0.9797|0.6638|142.3561|
|sm_90|T4096_concentrated|456|A|triton_matched|5|4.8480|0.4993|189.2424|
|sm_90|T4096_concentrated|456|A|triton_tuned|5|1.7496|0.3032|311.5999|
|sm_90|T4096_concentrated|456|B|Persistent|5|3.5384|1.1228|84.1534|
|sm_90|T4096_concentrated|456|B|Static|5|3.2652|0.8733|108.2008|
|sm_90|T4096_concentrated|456|B|Tight|5|1.9730|0.8785|107.5598|
|sm_90|T4096_concentrated|456|B|cuda_v2_persistent|5|3.6752|0.8144|116.0302|
|sm_90|T4096_concentrated|456|B|cuda_v2_static|5|1.1417|0.6674|141.5737|
|sm_90|T4096_concentrated|456|B|cuda_v2_tight|5|2.0102|0.6960|135.7611|
|sm_90|T4096_concentrated|456|B|torch_grouped_mm|5|3.2807|0.2358|400.6336|
|sm_90|T4096_concentrated|456|B|triton_matched|5|3.7810|0.4762|198.4064|
|sm_90|T4096_concentrated|456|B|triton_tuned|5|0.8991|0.3015|313.3599|
|sm_90|T4096_concentrated|456|C|Persistent|5|5.0096|1.3513|69.9273|
|sm_90|T4096_concentrated|456|C|Static|5|1.0417|1.1461|82.4429|
|sm_90|T4096_concentrated|456|C|Tight|5|0.9403|1.1534|81.9195|
|sm_90|T4096_concentrated|456|C|cuda_v2_persistent|5|8.0616|1.0471|90.2367|
|sm_90|T4096_concentrated|456|C|cuda_v2_static|5|5.5601|0.9480|99.6769|
|sm_90|T4096_concentrated|456|C|cuda_v2_tight|5|3.5907|0.9576|98.6754|
|sm_90|T4096_concentrated|456|C|torch.bmm|5|4.8852|0.7652|123.4902|
|sm_90|T4096_concentrated|456|C|torch.mm|5|3.8735|0.5932|159.2867|
|sm_90|T4096_concentrated|456|C|torch_grouped_mm|5|4.9335|0.5549|170.2716|
|sm_90|T4096_concentrated|456|C|triton_matched|5|2.7393|0.7666|123.2546|
|sm_90|T4096_concentrated|456|C|triton_tuned|5|6.1867|0.5990|157.7361|
|sm_90|T4096_concentrated|789|A|Persistent|5|2.2795|1.0822|87.3131|
|sm_90|T4096_concentrated|789|A|Static|5|0.5615|0.8599|109.8790|
|sm_90|T4096_concentrated|789|A|Tight|5|2.2785|0.8547|110.5535|
|sm_90|T4096_concentrated|789|A|cuda_v2_persistent|5|7.2163|0.7152|132.1079|
|sm_90|T4096_concentrated|789|A|cuda_v2_static|5|3.2942|0.6697|141.0842|
|sm_90|T4096_concentrated|789|A|cuda_v2_tight|5|0.6562|0.6552|144.2194|
|sm_90|T4096_concentrated|789|A|triton_matched|5|2.7284|0.4894|193.0825|
|sm_90|T4096_concentrated|789|A|triton_tuned|5|1.3842|0.3001|314.8483|
|sm_90|T4096_concentrated|789|B|Persistent|5|6.0661|1.0581|89.3006|
|sm_90|T4096_concentrated|789|B|Static|5|1.6114|0.8513|110.9953|
|sm_90|T4096_concentrated|789|B|Tight|5|1.6219|0.8419|112.2273|
|sm_90|T4096_concentrated|789|B|cuda_v2_persistent|5|8.5861|0.8034|117.6045|
|sm_90|T4096_concentrated|789|B|cuda_v2_static|5|3.2044|0.7017|134.6667|
|sm_90|T4096_concentrated|789|B|cuda_v2_tight|5|3.4383|0.6774|139.4856|
|sm_90|T4096_concentrated|789|B|torch_grouped_mm|5|2.3063|0.2242|421.4284|
|sm_90|T4096_concentrated|789|B|triton_matched|5|2.7728|0.4821|195.9852|
|sm_90|T4096_concentrated|789|B|triton_tuned|5|0.5889|0.3027|312.1927|
|sm_90|T4096_concentrated|789|C|Persistent|5|4.6113|1.3258|71.2693|
|sm_90|T4096_concentrated|789|C|Static|5|1.9518|1.1302|83.6063|
|sm_90|T4096_concentrated|789|C|Tight|5|2.5001|1.1643|81.1530|
|sm_90|T4096_concentrated|789|C|cuda_v2_persistent|5|4.2619|1.0727|88.0829|
|sm_90|T4096_concentrated|789|C|cuda_v2_static|5|1.0669|0.9363|100.9161|
|sm_90|T4096_concentrated|789|C|cuda_v2_tight|5|4.6221|0.9745|96.9600|
|sm_90|T4096_concentrated|789|C|torch.bmm|5|3.2200|0.7750|121.9266|
|sm_90|T4096_concentrated|789|C|torch.mm|5|3.9634|0.5945|158.9495|
|sm_90|T4096_concentrated|789|C|torch_grouped_mm|5|5.9879|0.5610|168.4243|
|sm_90|T4096_concentrated|789|C|triton_matched|5|1.0921|0.7642|123.6391|
|sm_90|T4096_concentrated|789|C|triton_tuned|5|4.0726|0.5950|158.7943|
|sm_90|T4096_hotspot|123|A|Persistent|5|12.6686|1.1519|82.0295|
|sm_90|T4096_hotspot|123|A|Static|5|3.1614|0.9727|97.1445|
|sm_90|T4096_hotspot|123|A|Tight|5|3.2926|0.9841|96.0191|
|sm_90|T4096_hotspot|123|A|cuda_v2_persistent|5|7.2718|0.7810|120.9798|
|sm_90|T4096_hotspot|123|A|cuda_v2_static|5|7.7538|0.7402|127.6523|
|sm_90|T4096_hotspot|123|A|cuda_v2_tight|5|8.7859|0.7496|126.0519|
|sm_90|T4096_hotspot|123|A|triton_matched|5|6.3673|0.6068|155.7239|
|sm_90|T4096_hotspot|123|A|triton_tuned|5|2.7183|0.3774|250.3395|
|sm_90|T4096_hotspot|123|B|Persistent|5|4.7755|1.1934|79.1793|
|sm_90|T4096_hotspot|123|B|Static|5|2.3882|0.9660|97.8161|
|sm_90|T4096_hotspot|123|B|Tight|5|3.8859|0.9828|96.1414|
|sm_90|T4096_hotspot|123|B|cuda_v2_persistent|5|6.1147|0.9255|102.0981|
|sm_90|T4096_hotspot|123|B|cuda_v2_static|5|0.6942|0.7421|127.3276|
|sm_90|T4096_hotspot|123|B|cuda_v2_tight|5|4.0584|0.7495|126.0677|
|sm_90|T4096_hotspot|123|B|torch_grouped_mm|5|11.8632|0.7606|124.2302|
|sm_90|T4096_hotspot|123|B|triton_matched|5|6.1941|0.5803|162.8175|
|sm_90|T4096_hotspot|123|B|triton_tuned|5|2.5373|0.3801|248.6153|
|sm_90|T4096_hotspot|123|C|Persistent|5|8.1355|1.3039|72.4685|
|sm_90|T4096_hotspot|123|C|Static|5|1.8251|1.2711|74.3383|
|sm_90|T4096_hotspot|123|C|Tight|5|1.9222|1.2613|74.9155|
|sm_90|T4096_hotspot|123|C|cuda_v2_persistent|5|6.9370|1.0584|89.2754|
|sm_90|T4096_hotspot|123|C|cuda_v2_static|5|0.5414|1.0377|91.0603|
|sm_90|T4096_hotspot|123|C|cuda_v2_tight|5|4.8426|1.0355|91.2529|
|sm_90|T4096_hotspot|123|C|torch.bmm|5|2.0912|2.0450|46.2057|
|sm_90|T4096_hotspot|123|C|torch.mm|5|1.7308|1.1444|82.5652|
|sm_90|T4096_hotspot|123|C|torch_grouped_mm|5|6.9807|0.9954|94.9232|
|sm_90|T4096_hotspot|123|C|triton_matched|5|2.3404|0.8607|109.7842|
|sm_90|T4096_hotspot|123|C|triton_tuned|5|4.2232|0.6729|140.4230|
|sm_90|T4096_hotspot|456|A|Persistent|5|7.8781|1.1466|82.4072|
|sm_90|T4096_hotspot|456|A|Static|5|2.7414|0.9720|97.2115|
|sm_90|T4096_hotspot|456|A|Tight|5|0.4085|0.9971|94.7668|
|sm_90|T4096_hotspot|456|A|cuda_v2_persistent|5|11.2404|0.9253|102.1204|
|sm_90|T4096_hotspot|456|A|cuda_v2_static|5|4.9520|0.7490|126.1555|
|sm_90|T4096_hotspot|456|A|cuda_v2_tight|5|0.8335|0.7416|127.4111|
|sm_90|T4096_hotspot|456|A|triton_matched|5|6.5092|0.5838|161.8581|
|sm_90|T4096_hotspot|456|A|triton_tuned|5|3.8997|0.3641|259.5343|
|sm_90|T4096_hotspot|456|B|Persistent|5|3.2224|1.2004|78.7123|
|sm_90|T4096_hotspot|456|B|Static|5|3.4752|0.9719|97.2213|
|sm_90|T4096_hotspot|456|B|Tight|5|2.7820|0.9951|94.9554|
|sm_90|T4096_hotspot|456|B|cuda_v2_persistent|5|9.3040|0.9021|104.7389|
|sm_90|T4096_hotspot|456|B|cuda_v2_static|5|1.0381|0.7502|125.9449|
|sm_90|T4096_hotspot|456|B|cuda_v2_tight|5|4.0140|0.7455|126.7392|
|sm_90|T4096_hotspot|456|B|torch_grouped_mm|5|8.6802|0.7525|125.5670|
|sm_90|T4096_hotspot|456|B|triton_matched|5|5.5211|0.5579|169.3717|
|sm_90|T4096_hotspot|456|B|triton_tuned|5|2.8266|0.3624|260.6994|
|sm_90|T4096_hotspot|456|C|Persistent|5|4.6268|1.4954|63.1853|
|sm_90|T4096_hotspot|456|C|Static|5|0.7728|1.2574|75.1481|
|sm_90|T4096_hotspot|456|C|Tight|5|1.4396|1.2551|75.2831|
|sm_90|T4096_hotspot|456|C|cuda_v2_persistent|5|10.2697|1.0602|89.1221|
|sm_90|T4096_hotspot|456|C|cuda_v2_static|5|5.1836|1.0130|93.2752|
|sm_90|T4096_hotspot|456|C|cuda_v2_tight|5|5.6209|1.0476|90.1975|
|sm_90|T4096_hotspot|456|C|torch.bmm|5|4.9391|1.8671|50.6088|
|sm_90|T4096_hotspot|456|C|torch.mm|5|1.5337|1.1496|82.1897|
|sm_90|T4096_hotspot|456|C|torch_grouped_mm|5|7.1855|0.9439|100.1017|
|sm_90|T4096_hotspot|456|C|triton_matched|5|2.0439|0.8684|108.8126|
|sm_90|T4096_hotspot|456|C|triton_tuned|5|4.5123|0.6834|138.2611|
|sm_90|T4096_hotspot|789|A|Persistent|5|4.7421|1.1707|80.7123|
|sm_90|T4096_hotspot|789|A|Static|5|1.8293|0.9900|95.4426|
|sm_90|T4096_hotspot|789|A|Tight|5|2.8937|0.9368|100.8644|
|sm_90|T4096_hotspot|789|A|cuda_v2_persistent|5|8.1882|0.7995|118.1818|
|sm_90|T4096_hotspot|789|A|cuda_v2_static|5|2.1552|0.7398|127.7247|
|sm_90|T4096_hotspot|789|A|cuda_v2_tight|5|0.6076|0.7392|127.8278|
|sm_90|T4096_hotspot|789|A|triton_matched|5|8.0059|0.5886|160.5433|
|sm_90|T4096_hotspot|789|A|triton_tuned|5|3.9907|0.3778|250.0904|
|sm_90|T4096_hotspot|789|B|Persistent|5|5.8322|1.1711|80.6818|
|sm_90|T4096_hotspot|789|B|Static|5|1.5785|0.9737|97.0390|
|sm_90|T4096_hotspot|789|B|Tight|5|2.2079|0.9762|96.7944|
|sm_90|T4096_hotspot|789|B|cuda_v2_persistent|5|10.7191|0.8038|117.5593|
|sm_90|T4096_hotspot|789|B|cuda_v2_static|5|3.4713|0.7804|121.0810|
|sm_90|T4096_hotspot|789|B|cuda_v2_tight|5|3.3121|0.7477|126.3785|
|sm_90|T4096_hotspot|789|B|torch_grouped_mm|5|7.9332|0.7105|132.9948|
|sm_90|T4096_hotspot|789|B|triton_matched|5|6.0755|0.5525|171.0234|
|sm_90|T4096_hotspot|789|B|triton_tuned|5|2.3951|0.3766|250.9163|
|sm_90|T4096_hotspot|789|C|Persistent|5|4.6508|1.4166|66.7006|
|sm_90|T4096_hotspot|789|C|Static|5|0.9209|1.2488|75.6620|
|sm_90|T4096_hotspot|789|C|Tight|5|3.3939|1.3032|72.5078|
|sm_90|T4096_hotspot|789|C|cuda_v2_persistent|5|3.4605|1.1909|79.3421|
|sm_90|T4096_hotspot|789|C|cuda_v2_static|5|1.6455|1.0343|91.3546|
|sm_90|T4096_hotspot|789|C|cuda_v2_tight|5|6.0613|1.0261|92.0820|
|sm_90|T4096_hotspot|789|C|torch.bmm|5|5.0461|1.8986|49.7667|
|sm_90|T4096_hotspot|789|C|torch.mm|5|1.8383|1.1617|81.3369|
|sm_90|T4096_hotspot|789|C|torch_grouped_mm|5|8.2203|1.0000|94.4881|
|sm_90|T4096_hotspot|789|C|triton_matched|5|2.4594|0.8774|107.6869|
|sm_90|T4096_hotspot|789|C|triton_tuned|5|2.9915|0.6722|140.5774|
